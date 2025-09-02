"""
MatFFN: Matryoshka Feed-Forward Network

入れ子構造による計算弾力性を実現するフィードフォワードネットワーク
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import math

class MatFFN(nn.Module):
    """
    Matformer (Nested Transformer) の概念を実装したフィードフォワードネットワーク。
    
    単一の大きな線形層を内部に持ち、推論時や訓練時に指定された粒度（granularity）に
    応じてその一部をスライスして使用することで、計算の弾力性を実現する。
    
    このアプローチにより、複数の小さなモデルを個別に訓練する必要なく、
    単一のモデルから異なる計算量・性能のサブモデルを動的に抽出できる。
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff_list: List[int],
        dropout_rate: float = 0.1,
        activation: str = "gelu",
        use_bias: bool = False,
        use_gated: bool = True
    ):
        """
        Args:
            d_model (int): モデルの隠れ層の次元
            d_ff_list (List[int]): FFN の中間層の次元のリスト（入れ子構造）
                                  大きい次元から小さい次元へソートされている必要がある
                                  例: [2048, 1024, 512]
            dropout_rate (float): ドロップアウト率
            activation (str): 活性化関数 ("gelu", "relu", "swish")
            use_bias (bool): 線形層でバイアスを使用するかどうか
            use_gated (bool): Gated Linear Unit を使用するかどうか (T5 style)
        """
        super().__init__()
        
        # 設定の検証
        if not d_ff_list:
            raise ValueError("d_ff_list cannot be empty")
        
        # 降順にソート（最大から最小へ）
        self.d_ff_list = sorted(d_ff_list, reverse=True)
        self.max_d_ff = self.d_ff_list[0]
        self.d_model = d_model
        self.use_gated = use_gated
        
        # 活性化関数の設定
        if activation == "gelu":
            self.activation_fn = F.gelu
        elif activation == "relu":
            self.activation_fn = F.relu
        elif activation == "swish":
            self.activation_fn = F.silu
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        
        # T5のFFN (Gated GLU) に倣った実装
        if self.use_gated:
            # ゲート層とアッププロジェクション層を単一の大きな層として効率的に実装
            self.wi_0 = nn.Linear(d_model, self.max_d_ff, bias=use_bias)  # Gate
            self.wi_1 = nn.Linear(d_model, self.max_d_ff, bias=use_bias)  # Up projection
        else:
            # 標準的なFFN
            self.wi = nn.Linear(d_model, self.max_d_ff, bias=use_bias)
        
        # ダウンプロジェクション層
        self.wo = nn.Linear(self.max_d_ff, d_model, bias=use_bias)
        
        # ドロップアウト
        self.dropout = nn.Dropout(dropout_rate)
        
        # 重み初期化
        self._init_weights()
    
    def _init_weights(self):
        """重みの初期化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier Uniform 初期化
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        granularity_idx: int = 0
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (torch.Tensor): 入力テンソル (batch_size, seq_len, d_model)
            granularity_idx (int): 使用する粒度のインデックス。0が最大、-1が最小
            
        Returns:
            torch.Tensor: FFNの出力テンソル (batch_size, seq_len, d_model)
        """
        # 粒度インデックスの検証
        if granularity_idx >= len(self.d_ff_list) or granularity_idx < -len(self.d_ff_list):
            raise ValueError(f"granularity_idx {granularity_idx} is out of range for d_ff_list of length {len(self.d_ff_list)}")
        
        # 指定された粒度に基づいて、使用する中間層の次元を決定
        d_ff = self.d_ff_list[granularity_idx]
        
        if self.use_gated:
            # Gated Linear Unit の実装
            # 重み行列をスライスして、選択された粒度のサブネットワークを形成
            # これにより、複数の小さな層を持つよりもGPU上での計算が効率的になる
            gated_wi_0 = self.wi_0.weight[:d_ff, :]
            gated_wi_1 = self.wi_1.weight[:d_ff, :]
            gated_wo = self.wo.weight[:, :d_ff]
            
            # ゲート付きGLU (Gated Linear Unit) の計算
            gate = F.linear(hidden_states, gated_wi_0, 
                          self.wi_0.bias[:d_ff] if self.wi_0.bias is not None else None)
            up_proj = F.linear(hidden_states, gated_wi_1,
                             self.wi_1.bias[:d_ff] if self.wi_1.bias is not None else None)
            
            # 活性化関数を適用してゲーティング
            hidden_gelu = self.activation_fn(gate) * up_proj
        else:
            # 標準的なFFN
            gated_wi = self.wi.weight[:d_ff, :]
            gated_wo = self.wo.weight[:, :d_ff]
            
            hidden_states = F.linear(hidden_states, gated_wi,
                                   self.wi.bias[:d_ff] if self.wi.bias is not None else None)
            hidden_gelu = self.activation_fn(hidden_states)
        
        # ドロップアウト適用
        hidden_gelu = self.dropout(hidden_gelu)
        
        # ダウンプロジェクション
        outputs = F.linear(hidden_gelu, gated_wo,
                          self.wo.bias if self.wo.bias is not None else None)
        
        return outputs
    
    def get_active_parameters(self, granularity_idx: int = 0) -> int:
        """
        指定された粒度でのアクティブパラメータ数を計算
        
        Args:
            granularity_idx (int): 粒度インデックス
            
        Returns:
            int: アクティブパラメータ数
        """
        d_ff = self.d_ff_list[granularity_idx]
        
        if self.use_gated:
            # wi_0 + wi_1 + wo
            active_params = (self.d_model * d_ff * 2) + (d_ff * self.d_model)
        else:
            # wi + wo
            active_params = (self.d_model * d_ff) + (d_ff * self.d_model)
        
        # バイアス項
        if self.use_gated:
            if self.wi_0.bias is not None:
                active_params += d_ff * 2  # wi_0 + wi_1
            if self.wo.bias is not None:
                active_params += self.d_model
        else:
            if self.wi.bias is not None:
                active_params += d_ff
            if self.wo.bias is not None:
                active_params += self.d_model
        
        return active_params
    
    def get_compute_flops(self, seq_len: int, granularity_idx: int = 0) -> int:
        """
        指定された粒度での計算量（FLOPs）を推定
        
        Args:
            seq_len (int): シーケンス長
            granularity_idx (int): 粒度インデックス
            
        Returns:
            int: 推定FLOP数
        """
        d_ff = self.d_ff_list[granularity_idx]
        
        if self.use_gated:
            # 2つの線形層（gate と up_proj）+ element-wise multiplication + down_proj
            flops = 2 * (seq_len * self.d_model * d_ff) + (seq_len * d_ff) + (seq_len * d_ff * self.d_model)
        else:
            # 標準的なFFN: up_proj + down_proj
            flops = (seq_len * self.d_model * d_ff) + (seq_len * d_ff * self.d_model)
        
        return flops
    
    def get_granularity_info(self) -> dict:
        """
        各粒度の詳細情報を取得
        
        Returns:
            dict: 粒度情報
        """
        info = {}
        for i, d_ff in enumerate(self.d_ff_list):
            info[f"granularity_{i}"] = {
                "d_ff": d_ff,
                "compression_ratio": d_ff / self.max_d_ff,
                "active_parameters": self.get_active_parameters(i),
                "flops_per_token": self.get_compute_flops(1, i)
            }
        return info
