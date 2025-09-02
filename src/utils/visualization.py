"""
Visualization: Visualization utilities for Matformer-MoE model

Matformer-MoEモデルの可視化ユーティリティ
"""

import torch
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
import logging
from pathlib import Path
import json

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    logging.warning("matplotlib/seaborn not available")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logging.warning("plotly not available")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logging.warning("wandb not available")

logger = logging.getLogger(__name__)

class MatformerMoEVisualizer:
    """Matformer-MoE専用可視化クラス"""
    
    def __init__(self, save_dir: Optional[str] = None):
        self.save_dir = Path(save_dir) if save_dir else Path("./visualizations")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # スタイル設定
        if PLOTTING_AVAILABLE:
            plt.style.use('seaborn-v0_8')
            sns.set_palette("husl")
    
    def plot_expert_usage(self, expert_usage: Dict[str, torch.Tensor], 
                         step: Optional[int] = None) -> Optional[str]:
        """
        Expert使用率の可視化
        
        Args:
            expert_usage: Expert使用統計
            step: トレーニングステップ
            
        Returns:
            str: 保存されたファイルパス
        """
        if not PLOTTING_AVAILABLE:
            logger.warning("Plotting not available")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Expert Usage Analysis - Step {step or "N/A"}', fontsize=16)
        
        # Expert使用頻度
        for layer_name, usage in expert_usage.items():
            if isinstance(usage, torch.Tensor):
                usage_np = usage.detach().cpu().numpy()
                
                # 使用頻度ヒストグラム
                ax = axes[0, 0]
                ax.bar(range(len(usage_np)), usage_np, alpha=0.7, label=layer_name)
                ax.set_title('Expert Usage Frequency')
                ax.set_xlabel('Expert Index')
                ax.set_ylabel('Usage Count')
                ax.legend()
                
                # 使用率の分布
                ax = axes[0, 1]
                ax.hist(usage_np, bins=20, alpha=0.7, label=layer_name)
                ax.set_title('Usage Distribution')
                ax.set_xlabel('Usage Count')
                ax.set_ylabel('Frequency')
                ax.legend()
                
                # Expert利用バランス
                ax = axes[1, 0]
                sorted_usage = np.sort(usage_np)[::-1]
                cumsum = np.cumsum(sorted_usage) / np.sum(sorted_usage)
                ax.plot(cumsum, label=layer_name)
                ax.set_title('Expert Load Balance (Cumulative)')
                ax.set_xlabel('Expert Rank')
                ax.set_ylabel('Cumulative Usage Ratio')
                ax.legend()
                
                # 使用率の時系列変化（仮想）
                ax = axes[1, 1]
                variance = np.var(usage_np)
                ax.scatter(range(len(usage_np)), usage_np, alpha=0.6, label=f'{layer_name} (var={variance:.3f})')
                ax.set_title('Expert Usage Variance')
                ax.set_xlabel('Expert Index')
                ax.set_ylabel('Usage Count')
                ax.legend()
        
        plt.tight_layout()
        
        filename = f"expert_usage_step_{step or 'current'}.png"
        filepath = self.save_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Expert usage plot saved to {filepath}")
        return str(filepath)
    
    def plot_granularity_performance(self, performance_data: Dict[str, List[float]], 
                                   granularities: List[int]) -> Optional[str]:
        """
        粒度別性能の可視化
        
        Args:
            performance_data: 性能データ（メトリクス別）
            granularities: 粒度レベル
            
        Returns:
            str: 保存されたファイルパス
        """
        if not PLOTTING_AVAILABLE:
            logger.warning("Plotting not available")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Granularity vs Performance Trade-off', fontsize=16)
        
        # パフォーマンス vs 粒度
        ax = axes[0, 0]
        for metric, values in performance_data.items():
            if metric in ['bleu', 'rouge1', 'rouge2', 'meteor']:
                ax.plot(granularities, values, marker='o', label=metric, linewidth=2)
        ax.set_title('Translation Quality vs Granularity')
        ax.set_xlabel('Granularity Level')
        ax.set_ylabel('Score')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 計算効率
        if 'latency' in performance_data and 'throughput' in performance_data:
            ax = axes[0, 1]
            ax2 = ax.twinx()
            
            line1 = ax.plot(granularities, performance_data['latency'], 'b-o', label='Latency')
            line2 = ax2.plot(granularities, performance_data['throughput'], 'r-s', label='Throughput')
            
            ax.set_xlabel('Granularity Level')
            ax.set_ylabel('Latency (ms)', color='b')
            ax2.set_ylabel('Throughput (samples/s)', color='r')
            
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax.legend(lines, labels, loc='upper left')
            ax.set_title('Efficiency vs Granularity')
        
        # メモリ使用量
        if 'memory_usage' in performance_data and 'flops' in performance_data:
            ax = axes[1, 0]
            ax2 = ax.twinx()
            
            line1 = ax.bar(granularities, performance_data['memory_usage'], alpha=0.7, label='Memory', color='green')
            line2 = ax2.plot(granularities, performance_data['flops'], 'ro-', label='FLOPs')
            
            ax.set_xlabel('Granularity Level')
            ax.set_ylabel('Memory Usage (MB)', color='green')
            ax2.set_ylabel('FLOPs (M)', color='red')
            ax.set_title('Resource Usage vs Granularity')
        
        # 総合効率スコア
        if 'efficiency_score' in performance_data:
            ax = axes[1, 1]
            ax.plot(granularities, performance_data['efficiency_score'], 'ko-', linewidth=3, markersize=8)
            ax.set_title('Overall Efficiency Score')
            ax.set_xlabel('Granularity Level')
            ax.set_ylabel('Efficiency Score')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = "granularity_performance.png"
        filepath = self.save_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Granularity performance plot saved to {filepath}")
        return str(filepath)
    
    def plot_training_curves(self, metrics_history: List[Dict[str, Any]]) -> Optional[str]:
        """
        トレーニング曲線の可視化
        
        Args:
            metrics_history: メトリクス履歴
            
        Returns:
            str: 保存されたファイルパス
        """
        if not PLOTTING_AVAILABLE or not metrics_history:
            logger.warning("Plotting not available or no metrics history")
            return None
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Training Progress', fontsize=16)
        
        steps = [m['step'] for m in metrics_history if 'step' in m]
        
        # 損失曲線
        if any('train_loss' in m for m in metrics_history):
            ax = axes[0, 0]
            train_losses = [m.get('train_loss', np.nan) for m in metrics_history]
            val_losses = [m.get('val_loss', np.nan) for m in metrics_history]
            
            ax.plot(steps, train_losses, label='Train Loss', color='blue')
            ax.plot(steps, val_losses, label='Val Loss', color='red')
            ax.set_title('Loss Curves')
            ax.set_xlabel('Step')
            ax.set_ylabel('Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # BLEU スコア
        if any('bleu' in m for m in metrics_history):
            ax = axes[0, 1]
            bleu_scores = [m.get('bleu', np.nan) for m in metrics_history]
            ax.plot(steps, bleu_scores, 'g-o', label='BLEU', markersize=4)
            ax.set_title('BLEU Score')
            ax.set_xlabel('Step')
            ax.set_ylabel('BLEU')
            ax.grid(True, alpha=0.3)
        
        # ROUGE スコア
        if any('rouge' in m for m in metrics_history):
            ax = axes[0, 2]
            for rouge_type in ['rouge1', 'rouge2', 'rougeL']:
                scores = []
                for m in metrics_history:
                    rouge_dict = m.get('rouge', {})
                    scores.append(rouge_dict.get(rouge_type, np.nan))
                ax.plot(steps, scores, label=rouge_type, marker='o', markersize=3)
            ax.set_title('ROUGE Scores')
            ax.set_xlabel('Step')
            ax.set_ylabel('ROUGE')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Expert Loss
        if any('expert_loss' in m for m in metrics_history):
            ax = axes[1, 0]
            expert_losses = [m.get('expert_loss', np.nan) for m in metrics_history]
            load_losses = [m.get('load_balancing_loss', np.nan) for m in metrics_history]
            
            ax.plot(steps, expert_losses, label='Expert Loss', color='purple')
            ax.plot(steps, load_losses, label='Load Balance Loss', color='orange')
            ax.set_title('MoE Losses')
            ax.set_xlabel('Step')
            ax.set_ylabel('Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Learning Rate
        if any('learning_rate' in m for m in metrics_history):
            ax = axes[1, 1]
            lrs = [m.get('learning_rate', np.nan) for m in metrics_history]
            ax.plot(steps, lrs, 'k-', linewidth=2)
            ax.set_title('Learning Rate')
            ax.set_xlabel('Step')
            ax.set_ylabel('LR')
            ax.grid(True, alpha=0.3)
        
        # メモリ使用量
        if any('memory_usage' in m for m in metrics_history):
            ax = axes[1, 2]
            memory_usage = [m.get('memory_usage', np.nan) for m in metrics_history]
            ax.plot(steps, memory_usage, 'brown', linewidth=2)
            ax.set_title('Memory Usage')
            ax.set_xlabel('Step')
            ax.set_ylabel('Memory (GB)')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        filename = "training_curves.png"
        filepath = self.save_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training curves plot saved to {filepath}")
        return str(filepath)
    
    def plot_attention_heatmap(self, attention_weights: torch.Tensor, 
                              source_tokens: List[str], 
                              target_tokens: List[str],
                              layer_idx: int = 0,
                              head_idx: int = 0) -> Optional[str]:
        """
        注意重みヒートマップの可視化
        
        Args:
            attention_weights: 注意重み [batch, heads, seq_len, seq_len]
            source_tokens: ソーストークン
            target_tokens: ターゲットトークン
            layer_idx: レイヤーインデックス
            head_idx: ヘッドインデックス
            
        Returns:
            str: 保存されたファイルパス
        """
        if not PLOTTING_AVAILABLE:
            logger.warning("Plotting not available")
            return None
        
        # 最初のバッチの指定ヘッドを取得
        if len(attention_weights.shape) == 4:
            attn = attention_weights[0, head_idx].detach().cpu().numpy()
        else:
            attn = attention_weights.detach().cpu().numpy()
        
        # トークン数に合わせてトリミング
        max_src_len = min(len(source_tokens), attn.shape[1])
        max_tgt_len = min(len(target_tokens), attn.shape[0])
        
        attn = attn[:max_tgt_len, :max_src_len]
        source_tokens = source_tokens[:max_src_len]
        target_tokens = target_tokens[:max_tgt_len]
        
        plt.figure(figsize=(max(8, max_src_len * 0.5), max(6, max_tgt_len * 0.3)))
        
        sns.heatmap(attn, 
                   xticklabels=source_tokens,
                   yticklabels=target_tokens,
                   cmap='Blues',
                   cbar=True,
                   square=False)
        
        plt.title(f'Attention Heatmap - Layer {layer_idx}, Head {head_idx}')
        plt.xlabel('Source Tokens')
        plt.ylabel('Target Tokens')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        filename = f"attention_heatmap_L{layer_idx}_H{head_idx}.png"
        filepath = self.save_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Attention heatmap saved to {filepath}")
        return str(filepath)
    
    def create_interactive_dashboard(self, data: Dict[str, Any]) -> Optional[str]:
        """
        インタラクティブダッシュボードの作成
        
        Args:
            data: 可視化データ
            
        Returns:
            str: 保存されたHTMLファイルパス
        """
        if not PLOTLY_AVAILABLE:
            logger.warning("Plotly not available")
            return None
        
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Training Loss', 'BLEU Score', 'Expert Usage', 
                          'Granularity Performance', 'Memory Usage', 'Efficiency Score'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # トレーニング損失
        if 'training_loss' in data:
            fig.add_trace(
                go.Scatter(x=data['steps'], y=data['training_loss'], 
                          name='Training Loss', line=dict(color='blue')),
                row=1, col=1
            )
        
        # BLEU スコア
        if 'bleu_scores' in data:
            fig.add_trace(
                go.Scatter(x=data['steps'], y=data['bleu_scores'], 
                          name='BLEU', line=dict(color='green'), mode='lines+markers'),
                row=1, col=2
            )
        
        # Expert使用率
        if 'expert_usage' in data:
            expert_data = data['expert_usage']
            fig.add_trace(
                go.Bar(x=list(range(len(expert_data))), y=expert_data, 
                      name='Expert Usage'),
                row=2, col=1
            )
        
        # 粒度別性能
        if 'granularity_performance' in data:
            granularity_data = data['granularity_performance']
            for metric, values in granularity_data.items():
                fig.add_trace(
                    go.Scatter(x=data['granularities'], y=values, 
                              name=metric, mode='lines+markers'),
                    row=2, col=2
                )
        
        # メモリ使用量
        if 'memory_usage' in data:
            fig.add_trace(
                go.Scatter(x=data['steps'], y=data['memory_usage'], 
                          name='Memory Usage', line=dict(color='red')),
                row=3, col=1
            )
        
        # 効率スコア
        if 'efficiency_scores' in data:
            fig.add_trace(
                go.Scatter(x=data['granularities'], y=data['efficiency_scores'], 
                          name='Efficiency Score', line=dict(color='purple'), 
                          mode='lines+markers'),
                row=3, col=2
            )
        
        fig.update_layout(
            height=1200,
            title_text="Matformer-MoE Interactive Dashboard",
            showlegend=True
        )
        
        filename = "interactive_dashboard.html"
        filepath = self.save_dir / filename
        fig.write_html(str(filepath))
        
        logger.info(f"Interactive dashboard saved to {filepath}")
        return str(filepath)
    
    def log_to_wandb(self, data: Dict[str, Any], step: int):
        """
        Weights & Biasesへのログ送信
        
        Args:
            data: ログデータ
            step: ステップ数
        """
        if not WANDB_AVAILABLE:
            logger.warning("WandB not available")
            return
        
        try:
            wandb.log(data, step=step)
            logger.info(f"Logged to WandB at step {step}")
        except Exception as e:
            logger.error(f"Failed to log to WandB: {e}")
    
    def save_visualization_data(self, data: Dict[str, Any], filename: str = "visualization_data.json"):
        """
        可視化データの保存
        
        Args:
            data: 保存するデータ
            filename: ファイル名
        """
        filepath = self.save_dir / filename
        
        # Tensorをリストに変換
        serializable_data = {}
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                serializable_data[key] = value.detach().cpu().tolist()
            elif isinstance(value, np.ndarray):
                serializable_data[key] = value.tolist()
            else:
                serializable_data[key] = value
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Visualization data saved to {filepath}")

def create_model_architecture_diagram(model_config: Dict[str, Any]) -> Optional[str]:
    """
    モデルアーキテクチャ図の作成
    
    Args:
        model_config: モデル設定
        
    Returns:
        str: 保存されたファイルパス
    """
    if not PLOTTING_AVAILABLE:
        logger.warning("Plotting not available")
        return None
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 簡易的なアーキテクチャ図
    layers = ['Input', 'Embedding', 'Encoder Layers', 'MatformerMoE', 'Decoder Layers', 'Output']
    
    # ボックスの描画
    box_height = 0.8
    y_positions = np.arange(len(layers))
    
    for i, (layer, y) in enumerate(zip(layers, y_positions)):
        if 'MatformerMoE' in layer:
            color = 'lightcoral'
        elif 'Encoder' in layer or 'Decoder' in layer:
            color = 'lightblue'
        else:
            color = 'lightgray'
        
        rect = plt.Rectangle((0, y - box_height/2), 4, box_height, 
                           facecolor=color, edgecolor='black')
        ax.add_patch(rect)
        ax.text(2, y, layer, ha='center', va='center', fontsize=12, fontweight='bold')
        
        # 矢印の描画
        if i < len(layers) - 1:
            ax.arrow(2, y + box_height/2, 0, 1 - box_height, 
                    head_width=0.1, head_length=0.1, fc='black', ec='black')
    
    # 設定情報の追加
    config_text = f"""
    Model Configuration:
    - Model Type: MatformerMoE-T5
    - Num Experts: {model_config.get('num_experts', 'N/A')}
    - Hidden Size: {model_config.get('d_model', 'N/A')}
    - Num Layers: {model_config.get('num_layers', 'N/A')}
    - Max Granularity: {model_config.get('max_granularity_level', 'N/A')}
    """
    
    ax.text(5, len(layers)/2, config_text, fontsize=10, 
           verticalalignment='center', bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))
    
    ax.set_xlim(-0.5, 8)
    ax.set_ylim(-0.5, len(layers) - 0.5)
    ax.set_title('Matformer-MoE Architecture', fontsize=16, fontweight='bold')
    ax.axis('off')
    
    filename = "model_architecture.png"
    filepath = Path("./visualizations") / filename
    filepath.parent.mkdir(exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Model architecture diagram saved to {filepath}")
    return str(filepath)
