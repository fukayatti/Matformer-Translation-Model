"""
MatformerMoE T5 Block: Custom T5 Block with Matformer-MoE integration

標準の T5Block の FFN 層を MatformerMoE 層に置き換えたカスタムブロック
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import logging
from transformers.models.t5.modeling_t5 import (
    T5LayerSelfAttention, 
    T5LayerCrossAttention,
    T5LayerNorm
)
from .moe import MatformerMoE

logger = logging.getLogger(__name__)

class MatformerMoE_T5Block(nn.Module):
    """
    標準の T5Block の FFN 層を MatformerMoE 層に置き換えたカスタムブロック。
    
    主な変更点:
    - T5LayerFF を MatformerMoE に置換
    - 負荷分散損失の処理を追加
    - 粒度制御の統合
    - 詳細な統計情報の記録
    """
    
    def __init__(
        self,
        config,
        has_relative_attention_bias: bool = False,
        moe_config: Optional[Dict] = None
    ):
        """
        Args:
            config: T5の設定オブジェクト
            has_relative_attention_bias: 相対位置注意バイアスを使用するかどうか
            moe_config: MoE特有の設定
        """
        super().__init__()
        
        self.config = config
        self.is_decoder = config.is_decoder
        
        # デフォルトのMoE設定
        default_moe_config = {
            'num_experts': 8,
            'top_k': 2,
            'load_balance_loss_coef': 0.01,
            'router_type': 'linear',
            'expert_capacity_factor': 1.0,
            'd_ff_list': [config.d_ff, config.d_ff // 2, config.d_ff // 4]
        }
        
        if moe_config:
            default_moe_config.update(moe_config)
        self.moe_config = default_moe_config
        
        # 層の構築
        self.layer = nn.ModuleList()
        
        # 1. 自己注意層
        self.layer.append(
            T5LayerSelfAttention(
                config, 
                has_relative_attention_bias=has_relative_attention_bias
            )
        )
        
        # 2. デコーダの場合、クロス注意層を追加
        if self.is_decoder:
            self.layer.append(T5LayerCrossAttention(config))
        
        # 3. FFN層の代わりにMatformerMoE層をインスタンス化
        self.ffn_with_moe = MatformerMoE(
            d_model=config.d_model,
            d_ff_list=self.moe_config['d_ff_list'],
            num_experts=self.moe_config['num_experts'],
            top_k=self.moe_config['top_k'],
            load_balance_loss_coef=self.moe_config['load_balance_loss_coef'],
            router_type=self.moe_config['router_type'],
            expert_capacity_factor=self.moe_config['expert_capacity_factor'],
            dropout_rate=config.dropout_rate,
            activation="gelu"
        )
        
        # 4. Layer normalization とドロップアウト
        self.layer_norm_ffn = T5LayerNorm(
            config.d_model, 
            eps=config.layer_norm_epsilon
        )
        self.dropout_ffn = nn.Dropout(config.dropout_rate)
        
        # 統計追跡
        self.register_buffer('forward_count', torch.tensor(0))
        self.register_buffer('total_load_balance_loss', torch.tensor(0.0))
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_bias: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        encoder_decoder_position_bias: Optional[torch.Tensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        cross_attn_layer_head_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_router_probs: bool = False,
        granularity_idx: int = 0,
        return_dict: bool = True,
    ) -> Tuple:
        """
        Args:
            hidden_states: 入力の隠れ状態 (batch_size, seq_len, d_model)
            attention_mask: 注意マスク
            position_bias: 位置バイアス
            encoder_hidden_states: エンコーダの隠れ状態（デコーダの場合）
            encoder_attention_mask: エンコーダの注意マスク
            encoder_decoder_position_bias: エンコーダ-デコーダ位置バイアス
            layer_head_mask: 層ヘッドマスク
            cross_attn_layer_head_mask: クロス注意層ヘッドマスク
            past_key_value: 過去のキー・バリュー（生成時）
            use_cache: キャッシュを使用するかどうか
            output_attentions: 注意重みを出力するかどうか
            output_router_probs: ルーター確率を出力するかどうか
            granularity_idx: MoEで使用する粒度インデックス
            return_dict: 辞書形式で結果を返すかどうか
            
        Returns:
            Tuple: (hidden_states, present_key_value, attention_weights, load_balancing_loss, router_info)
        """
        
        # 統計更新
        if self.training:
            self.forward_count += 1
        
        # === 1. 自己注意ブロック ===
        self_attention_layer = self.layer[0]
        
        # Layer normalization (pre-norm)
        normed_hidden_states = self_attention_layer.layer_norm(hidden_states)
        
        # 自己注意の実行
        attention_output = self_attention_layer(
            normed_hidden_states,
            attention_mask=attention_mask,
            position_bias=position_bias,
            layer_head_mask=layer_head_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
        
        # 残差接続
        if use_cache:
            attention_output, present_key_value = attention_output
        else:
            attention_output, present_key_value = attention_output, None
            
        hidden_states = hidden_states + self_attention_layer.dropout(attention_output[0])
        attention_weights = attention_output[1] if output_attentions else None
        
        # === 2. クロス注意ブロック（デコーダのみ） ===
        cross_attention_weights = None
        cross_present_key_value = None
        
        if self.is_decoder and encoder_hidden_states is not None:
            cross_attention_layer = self.layer[1]
            
            # Layer normalization
            normed_hidden_states = cross_attention_layer.layer_norm(hidden_states)
            
            # クロス注意の実行
            cross_attention_output = cross_attention_layer(
                normed_hidden_states,
                key_value_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                position_bias=encoder_decoder_position_bias,
                layer_head_mask=cross_attn_layer_head_mask,
                past_key_value=past_key_value,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
            
            # 残差接続
            if use_cache:
                cross_attention_output, cross_present_key_value = cross_attention_output
            else:
                cross_attention_output, cross_present_key_value = cross_attention_output, None
                
            hidden_states = hidden_states + cross_attention_layer.dropout(cross_attention_output[0])
            cross_attention_weights = cross_attention_output[1] if output_attentions else None
            
            # present_key_value の結合
            if present_key_value is not None:
                present_key_value = present_key_value + cross_present_key_value
        
        # === 3. FFNブロック（MatformerMoE） ===
        # Layer normalization
        ffn_input = self.layer_norm_ffn(hidden_states)
        
        # MatformerMoE層の実行
        ffn_output, load_balancing_loss, router_info = self.ffn_with_moe(
            ffn_input, 
            granularity_idx=granularity_idx,
            output_router_probs=output_router_probs
        )
        
        # 残差接続
        hidden_states = hidden_states + self.dropout_ffn(ffn_output)
        
        # 統計更新
        if self.training:
            self.total_load_balance_loss += load_balancing_loss.detach()
        
        # === 4. 出力の整理 ===
        outputs = (hidden_states,)
        
        if use_cache:
            outputs += (present_key_value,)
        
        if output_attentions:
            outputs += (attention_weights,)
            if cross_attention_weights is not None:
                outputs += (cross_attention_weights,)
        
        # 負荷分散損失を常に含める
        outputs += (load_balancing_loss,)
        
        # ルーター情報（オプション）
        if output_router_probs and router_info is not None:
            outputs += (router_info,)
        
        return outputs
    
    def get_moe_statistics(self) -> Dict:
        """MoE層の統計情報を取得"""
        stats = {
            'forward_count': self.forward_count.item(),
            'avg_load_balance_loss': (
                self.total_load_balance_loss / max(self.forward_count, 1)
            ).item(),
            'moe_config': self.moe_config
        }
        
        # エキスパート使用統計を追加
        expert_stats = self.ffn_with_moe.get_expert_usage_stats()
        stats.update(expert_stats)
        
        return stats
    
    def reset_statistics(self):
        """統計情報をリセット"""
        self.forward_count.zero_()
        self.total_load_balance_loss.zero_()
        self.ffn_with_moe.reset_usage_stats()
    
    def get_active_parameters(self, granularity_idx: int = 0) -> int:
        """指定された粒度でのアクティブパラメータ数を計算"""
        # 自己注意層のパラメータ
        self_attn_params = sum(p.numel() for p in self.layer[0].parameters())
        
        # クロス注意層のパラメータ（デコーダの場合）
        cross_attn_params = 0
        if self.is_decoder and len(self.layer) > 1:
            cross_attn_params = sum(p.numel() for p in self.layer[1].parameters())
        
        # Layer normalization のパラメータ
        layer_norm_params = sum(p.numel() for p in self.layer_norm_ffn.parameters())
        
        # MoE層のアクティブパラメータ
        moe_active_params = self.ffn_with_moe.get_active_parameters(granularity_idx)
        
        return self_attn_params + cross_attn_params + layer_norm_params + moe_active_params
    
    def get_granularity_info(self) -> Dict:
        """各粒度の詳細情報を取得"""
        info = {}
        for i, d_ff in enumerate(self.moe_config['d_ff_list']):
            info[f"granularity_{i}"] = {
                "d_ff": d_ff,
                "active_parameters": self.get_active_parameters(i),
                "compression_ratio": d_ff / self.moe_config['d_ff_list'][0]
            }
        return info
