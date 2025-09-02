"""
MatformerMoE: Sparse Mixture of Experts layer with Matryoshka experts

MatFFN をエキスパートとして使用するスパース MoE 層の実装
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Dict
import math
import logging
from .matffn import MatFFN

logger = logging.getLogger(__name__)

class MatformerMoE(nn.Module):
    """
    MatFFN をエキスパートとして使用するスパース Mixture of Experts (MoE) 層。
    
    トップ k ゲーティング、エキスパートへのトークンのディスパッチ、
    および負荷分散損失の計算を実装する。
    
    特徴:
    - 各エキスパートが MatFFN（計算弾力性を持つ）
    - 効率的なトークンディスパッチ
    - 負荷分散による安定した訓練
    - 詳細な統計情報の記録
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff_list: List[int],
        num_experts: int,
        top_k: int = 2,
        load_balance_loss_coef: float = 0.01,
        router_type: str = "linear",
        expert_capacity_factor: float = 1.0,
        dropout_rate: float = 0.1,
        use_bias: bool = False,
        activation: str = "gelu",
        expert_init_strategy: str = "xavier"
    ):
        """
        Args:
            d_model (int): モデルの隠れ層の次元
            d_ff_list (List[int]): 各 MatFFN エキスパートの中間層次元のリスト
            num_experts (int): エキスパートの総数
            top_k (int): 各トークンに対して選択するエキスパートの数
            load_balance_loss_coef (float): 負荷分散損失の係数
            router_type (str): ルーターのタイプ ("linear", "learned")
            expert_capacity_factor (float): エキスパートの容量係数
            dropout_rate (float): ドロップアウト率
            use_bias (bool): 線形層でバイアスを使用するかどうか
            activation (str): 活性化関数
            expert_init_strategy (str): エキスパートの初期化戦略
        """
        super().__init__()
        
        # 設定の検証
        if top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})")
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
        
        self.d_model = d_model
        self.d_ff_list = d_ff_list
        self.num_experts = num_experts
        self.top_k = top_k
        self.load_balance_loss_coef = load_balance_loss_coef
        self.expert_capacity_factor = expert_capacity_factor
        self.router_type = router_type
        
        # ルーターの実装
        if router_type == "linear":
            self.router = nn.Linear(d_model, num_experts, bias=False)
        elif router_type == "learned":
            # より複雑なルーターを実装可能
            self.router = nn.Sequential(
                nn.Linear(d_model, d_model // 2, bias=use_bias),
                nn.ReLU(),
                nn.Linear(d_model // 2, num_experts, bias=False)
            )
        else:
            raise ValueError(f"Unsupported router_type: {router_type}")
        
        # エキスパート: num_experts個のMatFFNをModuleListで保持
        self.experts = nn.ModuleList([
            MatFFN(
                d_model=d_model,
                d_ff_list=d_ff_list,
                dropout_rate=dropout_rate,
                activation=activation,
                use_bias=use_bias
            ) for _ in range(num_experts)
        ])
        
        # 統計追跡用
        self.register_buffer('expert_usage_count', torch.zeros(num_experts))
        self.register_buffer('total_tokens_processed', torch.tensor(0))
        
        # 初期化
        self._init_weights(expert_init_strategy)
    
    def _init_weights(self, strategy: str):
        """重みの初期化"""
        # ルーターの初期化
        if isinstance(self.router, nn.Linear):
            nn.init.xavier_uniform_(self.router.weight)
            # ルーターの重みを小さく初期化して、初期状態での分散を促進
            self.router.weight.data *= 0.1
        
        # エキスパートの初期化は MatFFN 内で実行される
        
        if strategy == "orthogonal":
            # エキスパート間の多様性を促進する直交初期化
            for i, expert in enumerate(self.experts):
                # 各エキスパートに異なるシードを設定
                torch.manual_seed(42 + i)
                for param in expert.parameters():
                    if param.dim() >= 2:
                        nn.init.orthogonal_(param)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        granularity_idx: int = 0,
        output_router_probs: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict]]:
        """
        Args:
            hidden_states (torch.Tensor): 入力テンソル (batch_size, seq_len, d_model)
            granularity_idx (int): エキスパート内で使用する粒度のインデックス
            output_router_probs (bool): ルーター確率を出力に含めるかどうか
            
        Returns:
            tuple:
                - final_hidden_states (torch.Tensor): MoE層の出力 (batch_size, seq_len, d_model)
                - load_balancing_loss (torch.Tensor): 負荷分散損失 (スカラー)
                - router_info (Optional[Dict]): ルーター情報（output_router_probs=Trueの場合）
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # 1. トークンごとに独立して処理するため、テンソルをリシェイプ
        # (batch_size, seq_len, d_model) -> (batch_size * seq_len, d_model)
        flat_hidden_states = hidden_states.view(-1, self.d_model)
        num_tokens = flat_hidden_states.shape[0]
        
        # 2. ルーターで各トークンのエキスパートへのゲート値（ロジット）を計算
        router_logits = self.router(flat_hidden_states)
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        
        # 3. トップkゲーティング
        # 各トークンについて、確率上位k個のエキスパートの重みとインデックスを取得
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        
        # ゲート値を正規化
        top_k_probs = top_k_probs / torch.sum(top_k_probs, dim=-1, keepdim=True)
        
        # 4. 負荷分散損失の計算
        # Switch Transformer論文で説明されている補助損失
        # 各エキスパートが処理するトークンの割合と、そのエキスパートへのゲート値の積を計算
        tokens_per_expert = F.one_hot(
            top_k_indices.view(-1), 
            num_classes=self.num_experts
        ).float().sum(0)
        router_prob_per_expert = router_probs.sum(0)
        
        # 負荷分散損失: エキスパート間の負荷の不均衡にペナルティ
        load_balancing_loss = self.num_experts * torch.mean(
            (tokens_per_expert / num_tokens) * router_prob_per_expert
        )
        load_balancing_loss *= self.load_balance_loss_coef
        
        # 5. エキスパートへのディスパッチと計算
        final_hidden_states = torch.zeros_like(flat_hidden_states)
        
        # 各トークンを対応するエキスパートに割り当てるためのインデックスを作成
        flat_top_k_indices = top_k_indices.view(-1)
        token_indices = torch.arange(
            num_tokens, 
            device=hidden_states.device
        ).repeat_interleave(self.top_k)
        
        # 結果を格納するためのインデックス
        batch_indices = torch.arange(
            num_tokens, 
            device=hidden_states.device
        ).repeat_interleave(self.top_k)
        
        # 統計情報の追跡
        expert_usage = torch.zeros(self.num_experts, device=hidden_states.device)
        
        # 各エキスパートをループ処理
        for expert_idx in range(self.num_experts):
            # エキスパートexpert_idxに割り当てられたトークンのマスクを作成
            expert_mask = (flat_top_k_indices == expert_idx)
            
            if expert_mask.any():
                # 該当するトークンのインデックスを取得
                selected_token_indices = token_indices[expert_mask]
                selected_batch_indices = batch_indices[expert_mask]
                
                # 該当するトークンをエキスパートで処理
                expert_input = flat_hidden_states[selected_token_indices]
                expert_output = self.experts[expert_idx](expert_input, granularity_idx)
                
                # ゲート値で重み付け
                gating_scores = top_k_probs.view(-1)[expert_mask]
                weighted_output = expert_output * gating_scores.unsqueeze(-1)
                
                # 結果を元の位置に加算して格納
                final_hidden_states.index_add_(
                    0, 
                    selected_batch_indices, 
                    weighted_output.to(hidden_states.dtype)
                )
                
                # 統計更新
                expert_usage[expert_idx] = expert_mask.sum().float()
        
        # 統計情報の更新（訓練時のみ）
        if self.training:
            self.expert_usage_count += expert_usage.cpu()
            self.total_tokens_processed += num_tokens
        
        # 6. 出力の形状を元に戻す
        # (batch_size * seq_len, d_model) -> (batch_size, seq_len, d_model)
        final_hidden_states = final_hidden_states.view(batch_size, seq_len, self.d_model)
        
        # 7. オプション: ルーター情報の返却
        router_info = None
        if output_router_probs:
            router_info = {
                'router_probs': router_probs.view(batch_size, seq_len, self.num_experts),
                'top_k_indices': top_k_indices.view(batch_size, seq_len, self.top_k),
                'top_k_probs': top_k_probs.view(batch_size, seq_len, self.top_k),
                'expert_usage': expert_usage,
                'tokens_per_expert': tokens_per_expert
            }
        
        return final_hidden_states, load_balancing_loss, router_info
    
    def get_expert_usage_stats(self) -> Dict:
        """エキスパート使用統計を取得"""
        if self.total_tokens_processed == 0:
            return {"error": "No tokens processed yet"}
        
        usage_percentages = (self.expert_usage_count / self.total_tokens_processed * 100).tolist()
        
        return {
            "expert_usage_percentages": usage_percentages,
            "total_tokens_processed": self.total_tokens_processed.item(),
            "most_used_expert": int(torch.argmax(self.expert_usage_count)),
            "least_used_expert": int(torch.argmin(self.expert_usage_count)),
            "usage_variance": float(torch.var(self.expert_usage_count)),
            "balance_score": 1.0 - (torch.var(self.expert_usage_count) / torch.mean(self.expert_usage_count)).item()
        }
    
    def reset_usage_stats(self):
        """使用統計をリセット"""
        self.expert_usage_count.zero_()
        self.total_tokens_processed.zero_()
    
    def get_active_parameters(self, granularity_idx: int = 0) -> int:
        """
        指定された粒度でのアクティブパラメータ数を計算
        
        Args:
            granularity_idx (int): 粒度インデックス
            
        Returns:
            int: アクティブパラメータ数
        """
        # ルーターのパラメータ数
        router_params = sum(p.numel() for p in self.router.parameters())
        
        # top_k個のエキスパートのアクティブパラメータ数
        expert_active_params = self.experts[0].get_active_parameters(granularity_idx)
        total_expert_params = expert_active_params * self.top_k
        
        return router_params + total_expert_params
    
    def get_total_parameters(self) -> int:
        """総パラメータ数を取得"""
        return sum(p.numel() for p in self.parameters())
    
    def get_compute_flops(self, seq_len: int, granularity_idx: int = 0) -> int:
        """計算量（FLOPs）を推定"""
        # ルーターの計算量
        router_flops = seq_len * self.d_model * self.num_experts
        
        # エキスパートの計算量（top_k個のエキスパートを使用）
        expert_flops = self.experts[0].get_compute_flops(seq_len, granularity_idx)
        total_expert_flops = expert_flops * self.top_k
        
        return router_flops + total_expert_flops
