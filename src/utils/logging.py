"""
Logging: Comprehensive logging utilities for Matformer-MoE

Matformer-MoEモデルのための包括的ログユーティリティ
"""

import logging
import sys
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional, List, Union
from pathlib import Path
import traceback
from contextlib import contextmanager

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

class ColoredFormatter(logging.Formatter):
    """カラー付きログフォーマッター"""
    
    # ANSIカラーコード
    COLORS = {
        'DEBUG': '\033[36m',      # シアン
        'INFO': '\033[32m',       # グリーン
        'WARNING': '\033[33m',    # イエロー
        'ERROR': '\033[31m',      # レッド
        'CRITICAL': '\033[35m',   # マゼンタ
        'RESET': '\033[0m'        # リセット
    }
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset_color = self.COLORS['RESET']
        
        # オリジナルのフォーマット
        formatted = super().format(record)
        
        # カラーを適用
        return f"{log_color}{formatted}{reset_color}"

class MatformerLogger:
    """Matformer-MoE専用ロガー"""
    
    def __init__(self, 
                 name: str = "MatformerMoE",
                 log_dir: Optional[str] = None,
                 level: str = "INFO",
                 use_colors: bool = True,
                 log_to_file: bool = True,
                 log_to_wandb: bool = False,
                 log_to_tensorboard: bool = False):
        
        self.name = name
        self.log_dir = Path(log_dir) if log_dir else Path("./logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # ロガーの設定
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # 既存のハンドラーをクリア
        self.logger.handlers.clear()
        
        # コンソールハンドラー
        console_handler = logging.StreamHandler(sys.stdout)
        
        if use_colors:
            console_formatter = ColoredFormatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        else:
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # ファイルハンドラー
        if log_to_file:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = self.log_dir / f"{name}_{timestamp}.log"
            
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
            
            self.log_file = log_file
        
        # WandB設定
        self.use_wandb = log_to_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            self.logger.info("WandB logging enabled")
        
        # TensorBoard設定
        self.use_tensorboard = log_to_tensorboard and TENSORBOARD_AVAILABLE
        if self.use_tensorboard:
            tb_dir = self.log_dir / "tensorboard"
            tb_dir.mkdir(exist_ok=True)
            self.tb_writer = SummaryWriter(str(tb_dir))
            self.logger.info(f"TensorBoard logging enabled: {tb_dir}")
        
        # メトリクス履歴
        self.metrics_history = []
        self.start_time = time.time()
        
        self.logger.info(f"MatformerLogger initialized: {name}")
    
    def info(self, message: str, **kwargs):
        """情報ログ"""
        self.logger.info(message)
        self._log_extra(**kwargs)
    
    def debug(self, message: str, **kwargs):
        """デバッグログ"""
        self.logger.debug(message)
        self._log_extra(**kwargs)
    
    def warning(self, message: str, **kwargs):
        """警告ログ"""
        self.logger.warning(message)
        self._log_extra(**kwargs)
    
    def error(self, message: str, **kwargs):
        """エラーログ"""
        self.logger.error(message)
        self._log_extra(**kwargs)
    
    def critical(self, message: str, **kwargs):
        """重要ログ"""
        self.logger.critical(message)
        self._log_extra(**kwargs)
    
    def _log_extra(self, **kwargs):
        """追加情報のログ"""
        if kwargs:
            extra_info = json.dumps(kwargs, indent=2, ensure_ascii=False, default=str)
            self.logger.debug(f"Extra info: {extra_info}")
    
    def log_metrics(self, metrics: Dict[str, Union[float, int]], step: Optional[int] = None):
        """メトリクスのログ"""
        timestamp = time.time()
        
        # メトリクス履歴に追加
        metrics_entry = {
            'step': step,
            'timestamp': timestamp,
            'elapsed_time': timestamp - self.start_time,
            **metrics
        }
        self.metrics_history.append(metrics_entry)
        
        # ログ出力
        metrics_str = ', '.join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" 
                                for k, v in metrics.items()])
        self.logger.info(f"Step {step}: {metrics_str}")
        
        # WandBにログ
        if self.use_wandb:
            try:
                wandb.log(metrics, step=step)
            except Exception as e:
                self.logger.error(f"Failed to log to WandB: {e}")
        
        # TensorBoardにログ
        if self.use_tensorboard and step is not None:
            try:
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        self.tb_writer.add_scalar(key, value, step)
                self.tb_writer.flush()
            except Exception as e:
                self.logger.error(f"Failed to log to TensorBoard: {e}")
    
    def log_model_info(self, model, config: Dict[str, Any]):
        """モデル情報のログ"""
        self.logger.info("=== Model Information ===")
        
        if TORCH_AVAILABLE and hasattr(model, 'parameters'):
            # パラメータ数の計算
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            self.logger.info(f"Total parameters: {total_params:,}")
            self.logger.info(f"Trainable parameters: {trainable_params:,}")
            self.logger.info(f"Non-trainable parameters: {total_params - trainable_params:,}")
            
            # モデルサイズ（概算）
            model_size_mb = total_params * 4 / (1024 * 1024)  # float32想定
            self.logger.info(f"Estimated model size: {model_size_mb:.2f} MB")
        
        # 設定情報
        self.logger.info("Model configuration:")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")
    
    def log_training_start(self, config: Dict[str, Any]):
        """トレーニング開始ログ"""
        self.logger.info("=" * 50)
        self.logger.info("🚀 TRAINING STARTED 🚀")
        self.logger.info("=" * 50)
        
        # 設定情報
        self.logger.info("Training configuration:")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")
        
        # システム情報
        if TORCH_AVAILABLE:
            self.logger.info(f"PyTorch version: {torch.__version__}")
            self.logger.info(f"CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                self.logger.info(f"CUDA version: {torch.version.cuda}")
                self.logger.info(f"GPU count: {torch.cuda.device_count()}")
                for i in range(torch.cuda.device_count()):
                    gpu_name = torch.cuda.get_device_name(i)
                    gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                    self.logger.info(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    
    def log_training_end(self, final_metrics: Dict[str, Any]):
        """トレーニング終了ログ"""
        total_time = time.time() - self.start_time
        
        self.logger.info("=" * 50)
        self.logger.info("🎉 TRAINING COMPLETED 🎉")
        self.logger.info("=" * 50)
        
        self.logger.info(f"Total training time: {total_time:.2f} seconds ({total_time/3600:.2f} hours)")
        
        # 最終メトリクス
        self.logger.info("Final metrics:")
        for key, value in final_metrics.items():
            if isinstance(value, float):
                self.logger.info(f"  {key}: {value:.4f}")
            else:
                self.logger.info(f"  {key}: {value}")
    
    def log_expert_usage(self, expert_usage: Dict[str, Any], step: int):
        """Expert使用状況のログ"""
        self.logger.info(f"=== Expert Usage Analysis (Step {step}) ===")
        
        for layer_name, usage_data in expert_usage.items():
            if TORCH_AVAILABLE and isinstance(usage_data, torch.Tensor):
                usage_np = usage_data.detach().cpu().numpy()
                
                # 統計情報
                total_usage = usage_np.sum()
                max_usage = usage_np.max()
                min_usage = usage_np.min()
                std_usage = usage_np.std()
                
                # バランス指標（Gini係数の簡易版）
                sorted_usage = sorted(usage_np, reverse=True)
                n = len(sorted_usage)
                gini = 2 * sum((i + 1) * usage for i, usage in enumerate(sorted_usage)) / (n * sum(sorted_usage)) - (n + 1) / n
                
                self.logger.info(f"{layer_name}:")
                self.logger.info(f"  Total usage: {total_usage}")
                self.logger.info(f"  Max usage: {max_usage}")
                self.logger.info(f"  Min usage: {min_usage}")
                self.logger.info(f"  Std usage: {std_usage:.4f}")
                self.logger.info(f"  Balance score (1-Gini): {1-gini:.4f}")
                
                # 使用率の分布
                zero_experts = (usage_np == 0).sum()
                self.logger.info(f"  Unused experts: {zero_experts}/{len(usage_np)}")
    
    def log_memory_usage(self):
        """メモリ使用量のログ"""
        if TORCH_AVAILABLE and torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1e9
                cached = torch.cuda.memory_reserved(i) / 1e9
                total = torch.cuda.get_device_properties(i).total_memory / 1e9
                
                self.logger.info(f"GPU {i} Memory - Allocated: {allocated:.2f}GB, "
                               f"Cached: {cached:.2f}GB, Total: {total:.2f}GB")
    
    def log_exception(self, exception: Exception, context: str = ""):
        """例外のログ"""
        self.logger.error(f"Exception in {context}:")
        self.logger.error(f"Exception type: {type(exception).__name__}")
        self.logger.error(f"Exception message: {str(exception)}")
        self.logger.error(f"Traceback:\n{traceback.format_exc()}")
    
    @contextmanager
    def log_time(self, operation_name: str):
        """時間測定コンテキストマネージャー"""
        start_time = time.time()
        self.logger.info(f"Starting {operation_name}...")
        
        try:
            yield
        except Exception as e:
            self.logger.error(f"Failed during {operation_name}: {e}")
            raise
        finally:
            elapsed_time = time.time() - start_time
            self.logger.info(f"Completed {operation_name} in {elapsed_time:.2f} seconds")
    
    def save_metrics_history(self, filename: Optional[str] = None):
        """メトリクス履歴の保存"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_history_{timestamp}.json"
        
        filepath = self.log_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.metrics_history, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"Metrics history saved to {filepath}")
        return str(filepath)
    
    def close(self):
        """リソースのクリーンアップ"""
        if hasattr(self, 'tb_writer'):
            self.tb_writer.close()
        
        self.logger.info(f"MatformerLogger closed: {self.name}")

class ExperimentLogger:
    """実験管理専用ロガー"""
    
    def __init__(self, experiment_name: str, log_dir: str = "./experiments"):
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.experiment_dir = self.log_dir / experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # 実験情報
        self.experiment_info = {
            'name': experiment_name,
            'start_time': datetime.now().isoformat(),
            'status': 'running',
            'config': {},
            'results': {},
            'artifacts': []
        }
        
        self.logger = MatformerLogger(
            name=f"Experiment_{experiment_name}",
            log_dir=str(self.experiment_dir),
            log_to_file=True
        )
    
    def log_config(self, config: Dict[str, Any]):
        """設定の記録"""
        self.experiment_info['config'] = config
        self.logger.info("Experiment configuration logged")
        self._save_experiment_info()
    
    def log_result(self, key: str, value: Any):
        """結果の記録"""
        self.experiment_info['results'][key] = value
        self.logger.info(f"Result logged: {key} = {value}")
        self._save_experiment_info()
    
    def log_artifact(self, artifact_path: str, description: str = ""):
        """アーティファクトの記録"""
        artifact_info = {
            'path': artifact_path,
            'description': description,
            'timestamp': datetime.now().isoformat()
        }
        self.experiment_info['artifacts'].append(artifact_info)
        self.logger.info(f"Artifact logged: {artifact_path}")
        self._save_experiment_info()
    
    def finish_experiment(self, status: str = "completed"):
        """実験の終了"""
        self.experiment_info['status'] = status
        self.experiment_info['end_time'] = datetime.now().isoformat()
        
        # 実行時間の計算
        start_time = datetime.fromisoformat(self.experiment_info['start_time'])
        end_time = datetime.fromisoformat(self.experiment_info['end_time'])
        duration = (end_time - start_time).total_seconds()
        self.experiment_info['duration_seconds'] = duration
        
        self._save_experiment_info()
        self.logger.log_training_end(self.experiment_info['results'])
    
    def _save_experiment_info(self):
        """実験情報の保存"""
        info_file = self.experiment_dir / "experiment_info.json"
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(self.experiment_info, f, indent=2, ensure_ascii=False, default=str)

def setup_logging(name: str = "MatformerMoE", 
                 level: str = "INFO",
                 log_dir: Optional[str] = None,
                 **kwargs) -> MatformerLogger:
    """
    ログ設定のセットアップ
    
    Args:
        name: ロガー名
        level: ログレベル
        log_dir: ログディレクトリ
        **kwargs: その他の設定
        
    Returns:
        MatformerLogger: 設定されたロガー
    """
    return MatformerLogger(
        name=name,
        level=level,
        log_dir=log_dir,
        **kwargs
    )

# デフォルトロガーの作成
default_logger = setup_logging()

# 互換API: 外部から標準ロガーを取得するための関数
def get_logger(name: Optional[str] = None) -> logging.Logger:
    """標準ロガーを返す（Trainerの既存コード互換用）"""
    return logging.getLogger(name or default_logger.name)

# 便利な関数
def log_info(message: str, **kwargs):
    """情報ログ（デフォルトロガー使用）"""
    default_logger.info(message, **kwargs)

def log_error(message: str, **kwargs):
    """エラーログ（デフォルトロガー使用）"""
    default_logger.error(message, **kwargs)

def log_metrics(metrics: Dict[str, Union[float, int]], step: Optional[int] = None):
    """メトリクスログ（デフォルトロガー使用）"""
    default_logger.log_metrics(metrics, step)
