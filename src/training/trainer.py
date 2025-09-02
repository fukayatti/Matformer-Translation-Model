"""
Trainer: Advanced training system for Matformer-MoE

Matformer-MoE モデル専用の高度な訓練システム
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Union, Any, Tuple
import logging
import time
import math
from pathlib import Path
import json
from dataclasses import dataclass, field
from transformers import (
    TrainingArguments,
    Trainer as HFTrainer,
    EvalPrediction
)
from accelerate import Accelerator
import wandb
from ..models import MatformerMoET5ForConditionalGeneration
from ..utils.metrics import compute_metrics
from ..utils.logging import get_logger

logger = get_logger(__name__)

@dataclass
class MatformerMoETrainingArguments(TrainingArguments):
    """Matformer-MoE専用の訓練引数"""
    
    # MoE特有設定
    load_balance_loss_weight: float = field(default=0.01, metadata={"help": "負荷分散損失の重み"})
    granularity_sampling_strategy: str = field(default="uniform", metadata={"help": "粒度サンプリング戦略"})
    granularity_weights: List[float] = field(default_factory=lambda: [0.5, 0.3, 0.2], metadata={"help": "粒度の重み"})
    
    # Matformer特有設定
    use_curriculum_learning: bool = field(default=False, metadata={"help": "カリキュラム学習を使用するか"})
    curriculum_steps: List[int] = field(default_factory=lambda: [1000, 3000, 5000], metadata={"help": "カリキュラム学習のステップ"})
    
    # 統計・ログ設定
    log_expert_usage: bool = field(default=True, metadata={"help": "エキスパート使用統計をログするか"})
    expert_usage_log_steps: int = field(default=100, metadata={"help": "エキスパート使用統計のログ間隔"})
    
    # 最適化設定
    router_lr: Optional[float] = field(default=None, metadata={"help": "ルーター専用学習率"})
    expert_lr: Optional[float] = field(default=None, metadata={"help": "エキスパート専用学習率"})

class MatformerMoETrainer(HFTrainer):
    """
    Matformer-MoE専用トレーナー
    
    追加機能:
    - 複合損失関数の処理
    - 粒度別訓練とサンプリング
    - エキスパート使用統計の追跡
    - カリキュラム学習
    - 詳細なログとモニタリング
    """
    
    def __init__(
        self,
        model: MatformerMoET5ForConditionalGeneration,
        args: MatformerMoETrainingArguments,
        train_dataset: Optional[torch.utils.data.Dataset] = None,
        eval_dataset: Optional[torch.utils.data.Dataset] = None,
        tokenizer: Optional[Any] = None,
        data_collator: Optional[Any] = None,
        compute_metrics: Optional[Any] = None,
        **kwargs
    ):
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            **kwargs
        )
        
        self.matformer_args = args
        self.current_step = 0
        self.granularity_history = []
        self.loss_components_history = []
        
        # 粒度数
        self.num_granularities = len(model.moe_config['d_ff_list'])
        
        # カリキュラム学習の設定
        if self.matformer_args.use_curriculum_learning:
            self.curriculum_schedule = self._setup_curriculum_schedule()
        
        # ルーター・エキスパート別オプティマイザーの設定
        if self.matformer_args.router_lr or self.matformer_args.expert_lr:
            self.optimizer = self._create_custom_optimizer()
    
    def _setup_curriculum_schedule(self) -> Dict[int, List[int]]:
        """カリキュラム学習のスケジュールを設定"""
        schedule = {}
        steps = self.matformer_args.curriculum_steps
        
        # 段階的に粒度を追加
        schedule[0] = [0]  # 最初はfull粒度のみ
        if len(steps) > 0 and len(steps) >= 1:
            schedule[steps[0]] = [0, 1]  # medium粒度を追加
        if len(steps) > 1:
            schedule[steps[1]] = [0, 1, 2]  # small粒度を追加
        
        logger.info(f"Curriculum schedule: {schedule}")
        return schedule
    
    def _create_custom_optimizer(self):
        """ルーター・エキスパート別の学習率を設定したオプティマイザーを作成"""
        param_groups = []
        
        # ルーターパラメータ
        router_params = []
        expert_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if 'router' in name:
                router_params.append(param)
            elif 'experts' in name:
                expert_params.append(param)
            else:
                other_params.append(param)
        
        # パラメータグループの作成
        if self.matformer_args.router_lr:
            param_groups.append({
                'params': router_params,
                'lr': self.matformer_args.router_lr,
                'name': 'router'
            })
        else:
            other_params.extend(router_params)
        
        if self.matformer_args.expert_lr:
            param_groups.append({
                'params': expert_params,
                'lr': self.matformer_args.expert_lr,
                'name': 'expert'
            })
        else:
            other_params.extend(expert_params)
        
        # その他のパラメータ
        param_groups.append({
            'params': other_params,
            'lr': self.args.learning_rate,
            'name': 'other'
        })
        
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        
        logger.info(f"Created custom optimizer with {len(param_groups)} parameter groups")
        return optimizer
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """
        複合損失関数の計算
        
        損失の構成:
        1. 翻訳損失（クロスエントロピー）
        2. MoE負荷分散損失
        3. Matformer損失（複数粒度での損失）
        """
        # 粒度の決定
        granularity_idx = self._sample_granularity()
        
        # 入力に粒度を追加
        inputs['granularity_idx'] = granularity_idx
        
        # フォワードパス
        outputs = model(**inputs)
        
        # 基本の翻訳損失
        if "labels" in inputs:
            translation_loss = outputs.loss
        else:
            translation_loss = torch.tensor(0.0, device=model.device)
        
        # Matformer損失の計算（複数粒度）
        matformer_loss = torch.tensor(0.0, device=model.device)
        if self.matformer_args.granularity_sampling_strategy == "all_granularities":
            # 全粒度で損失を計算
            for g_idx in range(self.num_granularities):
                inputs_copy = inputs.copy()
                inputs_copy['granularity_idx'] = g_idx
                g_outputs = model(**inputs_copy)
                if hasattr(g_outputs, 'loss') and g_outputs.loss is not None:
                    weight = self.matformer_args.granularity_weights[g_idx] if g_idx < len(self.matformer_args.granularity_weights) else 1.0
                    matformer_loss += weight * g_outputs.loss
        
        # 総損失の計算
        total_loss = translation_loss + matformer_loss
        
        # 損失成分の記録
        loss_components = {
            'translation_loss': translation_loss.item() if translation_loss.requires_grad else 0.0,
            'matformer_loss': matformer_loss.item() if matformer_loss.requires_grad else 0.0,
            'total_loss': total_loss.item(),
            'granularity_idx': granularity_idx
        }
        
        self.loss_components_history.append(loss_components)
        self.granularity_history.append(granularity_idx)
        
        # ログ記録
        if self.current_step % self.args.logging_steps == 0:
            self._log_loss_components(loss_components)
        
        if return_outputs:
            return total_loss, outputs
        return total_loss
    
    def _sample_granularity(self) -> int:
        """粒度のサンプリング"""
        if self.matformer_args.use_curriculum_learning:
            available_granularities = self._get_curriculum_granularities()
        else:
            available_granularities = list(range(self.num_granularities))
        
        if self.matformer_args.granularity_sampling_strategy == "uniform":
            return torch.randint(0, len(available_granularities), (1,)).item()
        elif self.matformer_args.granularity_sampling_strategy == "weighted":
            weights = torch.tensor(self.matformer_args.granularity_weights[:len(available_granularities)])
            weights = weights / weights.sum()
            return torch.multinomial(weights, 1).item()
        else:
            return 0  # デフォルトはfull粒度
    
    def _get_curriculum_granularities(self) -> List[int]:
        """現在のステップで利用可能な粒度を取得"""
        if not hasattr(self, 'curriculum_schedule'):
            return [0]
        
        available = [0]  # デフォルトはfull粒度
        for step, granularities in sorted(self.curriculum_schedule.items()):
            if self.current_step >= step:
                available = granularities
        
        return available
    
    def _log_loss_components(self, loss_components: Dict[str, float]):
        """損失成分のログ記録"""
        if self.args.local_rank <= 0:  # メインプロセスのみ
            # コンソールログ
            logger.info(
                f"Step {self.current_step}: "
                f"Total: {loss_components['total_loss']:.4f}, "
                f"Translation: {loss_components['translation_loss']:.4f}, "
                f"Matformer: {loss_components['matformer_loss']:.4f}, "
                f"Granularity: {loss_components['granularity_idx']}"
            )
            
            # WandBログ
            if wandb.run is not None:
                wandb.log({
                    'train/loss_total': loss_components['total_loss'],
                    'train/loss_translation': loss_components['translation_loss'],
                    'train/loss_matformer': loss_components['matformer_loss'],
                    'train/granularity_used': loss_components['granularity_idx'],
                    'step': self.current_step
                })
    
    def training_step(self, model, inputs):
        """訓練ステップ（統計更新を含む）"""
        self.current_step += 1
        
        # 標準の訓練ステップ
        loss = super().training_step(model, inputs)
        
        # エキスパート使用統計のログ
        if (self.matformer_args.log_expert_usage and 
            self.current_step % self.matformer_args.expert_usage_log_steps == 0):
            self._log_expert_usage()
        
        return loss
    
    def _log_expert_usage(self):
        """エキスパート使用統計のログ記録"""
        if self.args.local_rank <= 0:
            try:
                stats = self.model.get_model_statistics()
                
                # コンソールログ
                encoder_stats = stats.get('encoder_stats', {})
                decoder_stats = stats.get('decoder_stats', {})
                
                logger.info(f"Expert Usage Stats at step {self.current_step}:")
                logger.info(f"  Encoder balance score: {encoder_stats.get('avg_balance_score', 0):.3f}")
                logger.info(f"  Decoder balance score: {decoder_stats.get('avg_balance_score', 0):.3f}")
                
                # WandBログ
                if wandb.run is not None:
                    log_dict = {
                        'expert_usage/encoder_balance_score': encoder_stats.get('avg_balance_score', 0),
                        'expert_usage/decoder_balance_score': decoder_stats.get('avg_balance_score', 0),
                        'expert_usage/encoder_usage_variance': encoder_stats.get('avg_usage_variance', 0),
                        'expert_usage/decoder_usage_variance': decoder_stats.get('avg_usage_variance', 0),
                        'step': self.current_step
                    }
                    
                    # 各粒度のアクティブパラメータ数
                    for i in range(self.num_granularities):
                        key = f'active_parameters_granularity_{i}'
                        if key in stats:
                            log_dict[f'model/{key}'] = stats[key]
                    
                    wandb.log(log_dict)
                    
            except Exception as e:
                logger.warning(f"Failed to log expert usage: {e}")
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        """評価（全粒度での評価を含む）"""
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        
        # 各粒度で評価
        all_results = {}
        
        for granularity_idx in range(self.num_granularities):
            granularity_name = self.model.moe_config['granularity_names'][granularity_idx]
            
            # 一時的に粒度を固定
            original_sample_granularity = self._sample_granularity
            self._sample_granularity = lambda: granularity_idx
            
            try:
                results = super().evaluate(
                    eval_dataset=eval_dataset,
                    ignore_keys=ignore_keys,
                    metric_key_prefix=f"{metric_key_prefix}_{granularity_name}"
                )
                all_results.update(results)
                
                # パフォーマンス測定
                if self.args.local_rank <= 0:
                    active_params = self.model.get_active_parameters(granularity_idx)
                    total_params = sum(p.numel() for p in self.model.parameters())
                    compression_ratio = active_params / total_params
                    
                    logger.info(
                        f"Granularity {granularity_name}: "
                        f"Active params: {active_params/1e6:.1f}M "
                        f"({compression_ratio:.1%})"
                    )
                    
                    if wandb.run is not None:
                        wandb.log({
                            f'eval_{granularity_name}/active_parameters_M': active_params/1e6,
                            f'eval_{granularity_name}/compression_ratio': compression_ratio,
                            'step': self.current_step
                        })
                        
            finally:
                # 粒度サンプリング関数を復元
                self._sample_granularity = original_sample_granularity
        
        return all_results
    
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """モデル保存（統計情報も含む）"""
        super().save_model(output_dir, _internal_call)
        
        if output_dir is None:
            output_dir = self.args.output_dir
        
        # 統計情報の保存
        stats = self.model.get_model_statistics()
        stats_path = Path(output_dir) / "model_statistics.json"
        
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2, default=lambda x: float(x) if isinstance(x, torch.Tensor) else x)
        
        # 訓練履歴の保存
        history = {
            'loss_components_history': self.loss_components_history,
            'granularity_history': self.granularity_history,
            'training_args': self.matformer_args.to_dict()
        }
        
        history_path = Path(output_dir) / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2, default=lambda x: float(x) if isinstance(x, torch.Tensor) else x)
        
        logger.info(f"Model and statistics saved to {output_dir}")
    
    def load_best_model(self):
        """最良モデルの読み込み（統計情報も復元）"""
        super().load_best_model()
        
        # 統計情報の復元
        stats_path = Path(self.args.output_dir) / "model_statistics.json"
        if stats_path.exists():
            try:
                with open(stats_path, 'r') as f:
                    stats = json.load(f)
                logger.info("Model statistics loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load model statistics: {e}")
    
    def get_train_dataloader(self):
        """訓練データローダー（カスタム設定適用）"""
        dataloader = super().get_train_dataloader()
        
        # データローダーの設定をログ
        logger.info(f"Train dataloader: batch_size={dataloader.batch_size}, "
                   f"num_workers={dataloader.num_workers}")
        
        return dataloader
