"""
MatformerMoE T5 Model: Complete Matformer-MoE T5 implementation

google/mt5-small をベースにした完全な Matformer-MoE モデル
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple, Union, Any
import logging
from transformers import (
    T5ForConditionalGeneration, 
    T5Config, 
    T5Tokenizer,
    PreTrainedModel
)
from transformers.modeling_outputs import Seq2SeqLMOutput
from .matformer_t5_block import MatformerMoE_T5Block

logger = logging.getLogger(__name__)

class MatformerMoET5ForConditionalGeneration(T5ForConditionalGeneration):
    """
    Matformer-MoE 機能を統合した T5 条件付き生成モデル。
    
    特徴:
    - 全ての FFN 層を MatformerMoE に置換
    - 複合損失関数（翻訳 + 負荷分散 + Matformer）
    - 弾力的推論のサポート
    - 詳細な統計情報とモニタリング
    """
    
    def __init__(self, config: T5Config, moe_config: Optional[Dict] = None):
        """
        Args:
            config: T5の設定
            moe_config: MoE特有の設定
        """
        super().__init__(config)
        
        # MoE設定のデフォルト値
        default_moe_config = {
            'num_experts': 8,
            'top_k': 2,
            'load_balance_loss_coef': 0.01,
            'router_type': 'linear',
            'd_ff_list': [config.d_ff, config.d_ff // 2, config.d_ff // 4],
            'granularity_names': ['full', 'medium', 'small']
        }
        
        if moe_config:
            default_moe_config.update(moe_config)
        self.moe_config = default_moe_config
        
        # 統計追跡
        self.register_buffer('total_forward_count', torch.tensor(0))
        self.register_buffer('total_load_balance_loss', torch.tensor(0.0))
        
        # エンコーダとデコーダのブロックをMatformerMoE_T5Blockに置き換え
        self._replace_blocks_with_moe()
        
        # 初期化後の処理
        self.post_init()
    
    def _replace_blocks_with_moe(self):
        """標準のT5BlockをMatformerMoE_T5Blockに置き換え"""
        logger.info("Replacing T5 blocks with MatformerMoE blocks...")
        
        # エンコーダのブロックを置き換え
        encoder_config = self.config
        encoder_config.is_decoder = False
        
        new_encoder_blocks = nn.ModuleList()
        for i in range(len(self.encoder.block)):
            has_relative_attention_bias = (i == 0)
            new_block = MatformerMoE_T5Block(
                encoder_config,
                has_relative_attention_bias=has_relative_attention_bias,
                moe_config=self.moe_config
            )
            new_encoder_blocks.append(new_block)
        
        self.encoder.block = new_encoder_blocks
        
        # デコーダのブロックを置き換え
        decoder_config = self.config
        decoder_config.is_decoder = True
        
        new_decoder_blocks = nn.ModuleList()
        for i in range(len(self.decoder.block)):
            has_relative_attention_bias = (i == 0)
            new_block = MatformerMoE_T5Block(
                decoder_config,
                has_relative_attention_bias=has_relative_attention_bias,
                moe_config=self.moe_config
            )
            new_decoder_blocks.append(new_block)
        
        self.decoder.block = new_decoder_blocks
        
        logger.info(f"Successfully replaced {len(self.encoder.block)} encoder blocks and {len(self.decoder.block)} decoder blocks")
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        decoder_input_ids: Optional[torch.LongTensor] = None,
        decoder_attention_mask: Optional[torch.BoolTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        decoder_head_mask: Optional[torch.FloatTensor] = None,
        cross_attn_head_mask: Optional[torch.Tensor] = None,
        encoder_outputs: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        decoder_inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_router_probs: Optional[bool] = False,
        granularity_idx: Optional[int] = 0,
        return_dict: Optional[bool] = None,
        **kwargs
    ) -> Union[Tuple, Seq2SeqLMOutput]:
        """
        フォワードパス（MatformerMoE特有の機能を追加）
        
        Args:
            granularity_idx: 使用する粒度のインデックス
            output_router_probs: ルーター確率を出力するかどうか
            その他のパラメータは標準のT5と同じ
        """
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        # 統計更新
        if self.training:
            self.total_forward_count += 1
        
        # エンコーダの実行
        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                head_mask=head_mask,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                output_router_probs=output_router_probs,
                granularity_idx=granularity_idx,
                return_dict=return_dict,
            )
        
        hidden_states = encoder_outputs[0]
        
        # 負荷分散損失の収集（エンコーダ）
        encoder_load_balance_loss = torch.tensor(0.0, device=hidden_states.device)
        if hasattr(encoder_outputs, 'load_balancing_losses'):
            encoder_load_balance_loss = sum(encoder_outputs.load_balancing_losses)
        elif isinstance(encoder_outputs, tuple) and len(encoder_outputs) > 2:
            # load balancing lossesが含まれている場合を処理
            for output in encoder_outputs[2:]:
                if isinstance(output, torch.Tensor) and output.dim() == 0:
                    encoder_load_balance_loss += output
        
        # デコーダの実行
        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = self._shift_right(labels)
        
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            inputs_embeds=decoder_inputs_embeds,
            past_key_values=past_key_values,
            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_probs=output_router_probs,
            granularity_idx=granularity_idx,
            return_dict=return_dict,
        )
        
        sequence_output = decoder_outputs[0]
        
        # 負荷分散損失の収集（デコーダ）
        decoder_load_balance_loss = torch.tensor(0.0, device=sequence_output.device)
        if hasattr(decoder_outputs, 'load_balancing_losses'):
            decoder_load_balance_loss = sum(decoder_outputs.load_balancing_losses)
        elif isinstance(decoder_outputs, tuple) and len(decoder_outputs) > 2:
            for output in decoder_outputs[2:]:
                if isinstance(output, torch.Tensor) and output.dim() == 0:
                    decoder_load_balance_loss += output
        
        # 言語モデリングヘッドの適用
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.shared.weight
        
        lm_logits = self.lm_head(sequence_output)
        
        # 損失計算
        loss = None
        if labels is not None:
            # 標準の言語モデリング損失
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            lm_loss = loss_fct(lm_logits.view(-1, lm_logits.size(-1)), labels.view(-1))
            
            # 総負荷分散損失
            total_load_balance_loss = encoder_load_balance_loss + decoder_load_balance_loss
            
            # 複合損失
            loss = lm_loss + total_load_balance_loss
            
            # 統計更新
            if self.training:
                self.total_load_balance_loss += total_load_balance_loss.detach()
        
        if not return_dict:
            output = (lm_logits,) + decoder_outputs[1:] + encoder_outputs
            return ((loss,) + output) if loss is not None else output
        
        return Seq2SeqLMOutput(
            loss=loss,
            logits=lm_logits,
            past_key_values=decoder_outputs.past_key_values,
            decoder_hidden_states=decoder_outputs.hidden_states,
            decoder_attentions=decoder_outputs.attentions,
            cross_attentions=decoder_outputs.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state,
            encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
    
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        granularity_idx: int = 0,
        **kwargs
    ) -> torch.Tensor:
        """
        弾力的推論を伴う生成
        
        Args:
            input_ids: 入力トークンID
            granularity_idx: 使用する粒度
            **kwargs: その他の生成パラメータ
        """
        # 粒度を設定するためのラッパー関数を作成
        original_forward = self.forward
        
        def forward_with_granularity(*args, **forward_kwargs):
            forward_kwargs['granularity_idx'] = granularity_idx
            return original_forward(*args, **forward_kwargs)
        
        # 一時的にforwardメソッドを置き換え
        self.forward = forward_with_granularity
        
        try:
            # 標準の生成を実行
            outputs = super().generate(input_ids=input_ids, **kwargs)
        finally:
            # forwardメソッドを元に戻す
            self.forward = original_forward
        
        return outputs
    
    def get_model_statistics(self) -> Dict:
        """モデル全体の統計情報を取得"""
        stats = {
            'total_forward_count': self.total_forward_count.item(),
            'avg_load_balance_loss': (
                self.total_load_balance_loss / max(self.total_forward_count, 1)
            ).item(),
            'moe_config': self.moe_config,
            'total_parameters': sum(p.numel() for p in self.parameters()),
        }
        
        # 各粒度でのアクティブパラメータ数を計算
        for i, name in enumerate(self.moe_config['granularity_names']):
            active_params = self.get_active_parameters(i)
            stats[f'active_parameters_{name}'] = active_params
            stats[f'compression_ratio_{name}'] = active_params / stats['total_parameters']
        
        # エンコーダとデコーダの統計を収集
        encoder_stats = self._collect_block_statistics(self.encoder.block, 'encoder')
        decoder_stats = self._collect_block_statistics(self.decoder.block, 'decoder')
        
        stats['encoder_stats'] = encoder_stats
        stats['decoder_stats'] = decoder_stats
        
        return stats
    
    def _collect_block_statistics(self, blocks: nn.ModuleList, prefix: str) -> Dict:
        """ブロック群の統計情報を収集"""
        total_stats = {
            'expert_usage_variance': [],
            'balance_scores': [],
            'load_balance_losses': []
        }
        
        for i, block in enumerate(blocks):
            if hasattr(block, 'get_moe_statistics'):
                block_stats = block.get_moe_statistics()
                total_stats['expert_usage_variance'].append(block_stats.get('usage_variance', 0))
                total_stats['balance_scores'].append(block_stats.get('balance_score', 0))
                total_stats['load_balance_losses'].append(block_stats.get('avg_load_balance_loss', 0))
        
        # 平均値を計算
        if total_stats['expert_usage_variance']:
            total_stats['avg_usage_variance'] = sum(total_stats['expert_usage_variance']) / len(total_stats['expert_usage_variance'])
            total_stats['avg_balance_score'] = sum(total_stats['balance_scores']) / len(total_stats['balance_scores'])
            total_stats['avg_load_balance_loss'] = sum(total_stats['load_balance_losses']) / len(total_stats['load_balance_losses'])
        
        return total_stats
    
    def get_active_parameters(self, granularity_idx: int = 0) -> int:
        """指定された粒度でのアクティブパラメータ数を計算"""
        # 共有部分（embeddings, lm_head等）
        shared_params = sum(p.numel() for p in self.shared.parameters())
        lm_head_params = sum(p.numel() for p in self.lm_head.parameters())
        
        # エンコーダのアクティブパラメータ
        encoder_active_params = sum(
            block.get_active_parameters(granularity_idx)
            for block in self.encoder.block
        )
        
        # デコーダのアクティブパラメータ
        decoder_active_params = sum(
            block.get_active_parameters(granularity_idx)
            for block in self.decoder.block
        )
        
        return shared_params + lm_head_params + encoder_active_params + decoder_active_params
    
    def reset_statistics(self):
        """全ての統計情報をリセット"""
        self.total_forward_count.zero_()
        self.total_load_balance_loss.zero_()
        
        # 各ブロックの統計もリセット
        for block in self.encoder.block:
            if hasattr(block, 'reset_statistics'):
                block.reset_statistics()
        
        for block in self.decoder.block:
            if hasattr(block, 'reset_statistics'):
                block.reset_statistics()
    
    @classmethod
    def from_pretrained_t5(
        cls,
        model_name_or_path: str = "google/mt5-small",
        moe_config: Optional[Dict] = None,
        **kwargs
    ) -> 'MatformerMoET5ForConditionalGeneration':
        """
        事前訓練済みT5モデルからMatformerMoEモデルを構築
        
        Args:
            model_name_or_path: ベースモデルのパス
            moe_config: MoE設定
            **kwargs: その他のロード設定
        """
        # 標準のT5モデルをロード
        config = T5Config.from_pretrained(model_name_or_path)
        base_model = T5ForConditionalGeneration.from_pretrained(model_name_or_path, **kwargs)
        
        # MatformerMoEモデルを作成
        model = cls(config, moe_config)
        
        # 事前訓練済み重みをコピー（MoE層以外）
        model._copy_pretrained_weights(base_model)
        
        logger.info(f"Successfully created MatformerMoE model from {model_name_or_path}")
        return model
    
    def _copy_pretrained_weights(self, base_model: T5ForConditionalGeneration):
        """事前訓練済み重みをコピー"""
        logger.info("Copying pretrained weights...")
        
        # 共有重み
        self.shared.load_state_dict(base_model.shared.state_dict())
        self.lm_head.load_state_dict(base_model.lm_head.state_dict())
        
        # エンコーダ・デコーダの注意層をコピー
        self._copy_attention_weights(
            self.encoder.block, 
            base_model.encoder.block, 
            "encoder"
        )
        self._copy_attention_weights(
            self.decoder.block, 
            base_model.decoder.block, 
            "decoder"
        )
        
        logger.info("Pretrained weights copied successfully")
    
    def _copy_attention_weights(self, target_blocks, source_blocks, block_type):
        """注意層の重みをコピー"""
        for target_block, source_block in zip(target_blocks, source_blocks):
            # 自己注意層
            target_block.layer[0].load_state_dict(source_block.layer[0].state_dict())
            
            # クロス注意層（デコーダのみ）
            if block_type == "decoder" and len(target_block.layer) > 1:
                target_block.layer[1].load_state_dict(source_block.layer[1].state_dict())
            
            # Layer normalization
            target_block.layer_norm_ffn.load_state_dict(source_block.layer[-1].layer_norm.state_dict())
            
            # FFN層は初期化戦略に従って処理（MoE層なので直接コピーはしない）
            # 必要に応じてexpert初期化ロジックを実装
