"""
Evaluation and Analysis: Comprehensive evaluation system for Matformer-MoE

Matformer-MoE モデルの包括的評価・分析システム
"""

import torch
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import time
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from transformers import T5Tokenizer
from ..models import MatformerMoET5ForConditionalGeneration
from ..utils.metrics import compute_bleu, compute_rouge, compute_meteor
from ..utils.visualization import create_heatmap, save_plot

logger = logging.getLogger(__name__)

class ElasticInferenceEvaluator:
    """
    弾力的推論の評価クラス
    
    機能:
    - 各粒度での性能測定
    - レイテンシ・品質のトレードオフ分析
    - 動的推論のベンチマーク
    """
    
    def __init__(
        self,
        model: MatformerMoET5ForConditionalGeneration,
        tokenizer: T5Tokenizer,
        device: str = "cuda"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()
        
        self.granularity_names = model.moe_config.get('granularity_names', ['full', 'medium', 'small'])
        self.num_granularities = len(model.moe_config['d_ff_list'])
        
        # 結果格納
        self.evaluation_results = {}
        self.performance_metrics = {}
    
    @torch.no_grad()
    def evaluate_granularities(
        self,
        test_data: List[Dict[str, str]],
        generation_config: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        全粒度での評価実行
        
        Args:
            test_data: テストデータ [{'source': str, 'target': str, 'source_lang': str, 'target_lang': str}]
            generation_config: 生成設定
            
        Returns:
            Dict: 評価結果
        """
        logger.info(f"Evaluating {len(test_data)} examples across {self.num_granularities} granularities")
        
        default_generation_config = {
            'max_length': 256,
            'min_length': 10,
            'num_beams': 4,
            'length_penalty': 0.6,
            'no_repeat_ngram_size': 3,
            'early_stopping': True
        }
        
        if generation_config:
            default_generation_config.update(generation_config)
        
        results = {}
        
        for granularity_idx in range(self.num_granularities):
            granularity_name = self.granularity_names[granularity_idx]
            logger.info(f"Evaluating granularity: {granularity_name}")
            
            # 性能測定
            latency_results = []
            quality_results = []
            generated_texts = []
            reference_texts = []
            
            for i, example in enumerate(test_data):
                if i % 100 == 0:
                    logger.info(f"  Progress: {i}/{len(test_data)}")
                
                # 入力準備
                source_text = f"translate {example['source_lang']} to {example['target_lang']}: {example['source']}"
                inputs = self.tokenizer(source_text, return_tensors="pt", max_length=256, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # レイテンシ測定
                start_time = time.time()
                
                outputs = self.model.generate(
                    **inputs,
                    granularity_idx=granularity_idx,
                    **default_generation_config
                )
                
                end_time = time.time()
                latency = (end_time - start_time) * 1000  # ms
                
                # 生成テキストのデコード
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # 結果の格納
                latency_results.append(latency)
                generated_texts.append(generated_text)
                reference_texts.append(example['target'])
            
            # 品質メトリクスの計算
            bleu_score = compute_bleu(generated_texts, reference_texts)
            rouge_scores = compute_rouge(generated_texts, reference_texts)
            meteor_score = compute_meteor(generated_texts, reference_texts)
            
            # 統計計算
            avg_latency = np.mean(latency_results)
            std_latency = np.std(latency_results)
            tokens_per_sec = len(test_data) / (sum(latency_results) / 1000)
            
            # アクティブパラメータ数
            active_params = self.model.get_active_parameters(granularity_idx)
            total_params = sum(p.numel() for p in self.model.parameters())
            compression_ratio = active_params / total_params
            
            # 結果の格納
            granularity_results = {
                'granularity_idx': granularity_idx,
                'granularity_name': granularity_name,
                'active_parameters': active_params,
                'compression_ratio': compression_ratio,
                'avg_latency_ms': avg_latency,
                'std_latency_ms': std_latency,
                'tokens_per_second': tokens_per_sec,
                'bleu_score': bleu_score,
                'rouge_scores': rouge_scores,
                'meteor_score': meteor_score,
                'generated_texts': generated_texts[:10],  # サンプル保存
                'reference_texts': reference_texts[:10]
            }
            
            results[granularity_name] = granularity_results
            
            logger.info(f"  {granularity_name}: BLEU={bleu_score:.3f}, Latency={avg_latency:.1f}ms, Compression={compression_ratio:.1%}")
        
        self.evaluation_results = results
        return results
    
    def analyze_trade_offs(self) -> Dict[str, Any]:
        """速度・品質のトレードオフ分析"""
        if not self.evaluation_results:
            raise ValueError("No evaluation results available. Run evaluate_granularities first.")
        
        trade_off_data = []
        
        for granularity_name, results in self.evaluation_results.items():
            trade_off_data.append({
                'granularity': granularity_name,
                'latency': results['avg_latency_ms'],
                'bleu': results['bleu_score'],
                'compression_ratio': results['compression_ratio'],
                'active_parameters_M': results['active_parameters'] / 1e6
            })
        
        # データフレーム作成
        df = pd.DataFrame(trade_off_data)
        
        # トレードオフ曲線の作成
        plt.figure(figsize=(12, 8))
        
        # サブプロット1: レイテンシ vs BLEU
        plt.subplot(2, 2, 1)
        plt.scatter(df['latency'], df['bleu'], s=100, alpha=0.7)
        for i, row in df.iterrows():
            plt.annotate(row['granularity'], (row['latency'], row['bleu']), 
                        xytext=(5, 5), textcoords='offset points')
        plt.xlabel('Latency (ms)')
        plt.ylabel('BLEU Score')
        plt.title('Latency vs BLEU Score')
        plt.grid(True, alpha=0.3)
        
        # サブプロット2: 圧縮率 vs BLEU
        plt.subplot(2, 2, 2)
        plt.scatter(df['compression_ratio'], df['bleu'], s=100, alpha=0.7, color='orange')
        for i, row in df.iterrows():
            plt.annotate(row['granularity'], (row['compression_ratio'], row['bleu']), 
                        xytext=(5, 5), textcoords='offset points')
        plt.xlabel('Compression Ratio')
        plt.ylabel('BLEU Score')
        plt.title('Compression vs BLEU Score')
        plt.grid(True, alpha=0.3)
        
        # サブプロット3: アクティブパラメータ数 vs レイテンシ
        plt.subplot(2, 2, 3)
        plt.scatter(df['active_parameters_M'], df['latency'], s=100, alpha=0.7, color='green')
        for i, row in df.iterrows():
            plt.annotate(row['granularity'], (row['active_parameters_M'], row['latency']), 
                        xytext=(5, 5), textcoords='offset points')
        plt.xlabel('Active Parameters (M)')
        plt.ylabel('Latency (ms)')
        plt.title('Parameters vs Latency')
        plt.grid(True, alpha=0.3)
        
        # サブプロット4: 効率スコア (BLEU / Latency)
        df['efficiency'] = df['bleu'] / df['latency']
        plt.subplot(2, 2, 4)
        bars = plt.bar(df['granularity'], df['efficiency'], alpha=0.7, color='purple')
        plt.xlabel('Granularity')
        plt.ylabel('Efficiency (BLEU/ms)')
        plt.title('Inference Efficiency')
        plt.xticks(rotation=45)
        
        # 値をバーの上に表示
        for bar, eff in zip(bars, df['efficiency']):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{eff:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        save_plot('trade_off_analysis.png')
        
        # 効率分析
        best_efficiency_idx = df['efficiency'].idxmax()
        best_quality_idx = df['bleu'].idxmax()
        best_speed_idx = df['latency'].idxmin()
        
        analysis = {
            'trade_off_data': trade_off_data,
            'best_efficiency': {
                'granularity': df.iloc[best_efficiency_idx]['granularity'],
                'efficiency': df.iloc[best_efficiency_idx]['efficiency'],
                'bleu': df.iloc[best_efficiency_idx]['bleu'],
                'latency': df.iloc[best_efficiency_idx]['latency']
            },
            'best_quality': {
                'granularity': df.iloc[best_quality_idx]['granularity'],
                'bleu': df.iloc[best_quality_idx]['bleu'],
                'latency': df.iloc[best_quality_idx]['latency']
            },
            'best_speed': {
                'granularity': df.iloc[best_speed_idx]['granularity'],
                'latency': df.iloc[best_speed_idx]['latency'],
                'bleu': df.iloc[best_speed_idx]['bleu']
            }
        }
        
        return analysis
    
    def save_results(self, output_dir: str):
        """評価結果の保存"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 評価結果の保存
        results_path = output_path / "elastic_inference_results.json"
        with open(results_path, 'w') as f:
            json.dump(self.evaluation_results, f, indent=2, default=str)
        
        logger.info(f"Evaluation results saved to {results_path}")

class ExpertSpecializationAnalyzer:
    """
    エキスパート専門化の分析クラス
    
    機能:
    - 言語別エキスパート使用パターンの分析
    - 専門化度の定量評価
    - 視覚化
    """
    
    def __init__(
        self,
        model: MatformerMoET5ForConditionalGeneration,
        tokenizer: T5Tokenizer,
        device: str = "cuda"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()
        
        self.num_experts = model.moe_config['num_experts']
        self.expert_usage_data = defaultdict(lambda: defaultdict(int))
        self.language_expert_matrix = None
    
    @torch.no_grad()
    def analyze_expert_usage(
        self,
        test_data: List[Dict[str, str]],
        granularity_idx: int = 0
    ) -> Dict[str, Any]:
        """
        エキスパート使用パターンの分析
        
        Args:
            test_data: テストデータ
            granularity_idx: 分析対象の粒度
            
        Returns:
            Dict: 分析結果
        """
        logger.info(f"Analyzing expert usage patterns for {len(test_data)} examples")
        
        # 使用統計の初期化
        language_expert_usage = defaultdict(lambda: defaultdict(int))
        language_token_counts = defaultdict(int)
        
        for i, example in enumerate(test_data):
            if i % 50 == 0:
                logger.info(f"  Progress: {i}/{len(test_data)}")
            
            source_lang = example['source_lang']
            source_text = f"translate {source_lang} to {example['target_lang']}: {example['source']}"
            
            # 入力の準備
            inputs = self.tokenizer(source_text, return_tensors="pt", max_length=256, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # ルーター確率の取得
            with torch.no_grad():
                outputs = self.model(
                    **inputs,
                    granularity_idx=granularity_idx,
                    output_router_probs=True
                )
            
            # ルーター情報の抽出（実装依存）
            if hasattr(outputs, 'router_info') and outputs.router_info:
                router_info = outputs.router_info
                top_k_indices = router_info.get('top_k_indices')
                
                if top_k_indices is not None:
                    # エンコーダーとデコーダーの両方から情報を収集
                    batch_size, seq_len, top_k = top_k_indices.shape
                    
                    # トークンごとのエキスパート使用をカウント
                    for expert_idx in top_k_indices.view(-1):
                        expert_idx = expert_idx.item()
                        language_expert_usage[source_lang][expert_idx] += 1
                        language_token_counts[source_lang] += 1
        
        # 正規化された使用率の計算
        normalized_usage = {}
        for lang in language_expert_usage:
            total_tokens = language_token_counts[lang]
            normalized_usage[lang] = {}
            for expert_idx in range(self.num_experts):
                usage_count = language_expert_usage[lang][expert_idx]
                normalized_usage[lang][expert_idx] = usage_count / total_tokens if total_tokens > 0 else 0
        
        # マトリックス形式での表現
        languages = list(normalized_usage.keys())
        expert_matrix = np.zeros((len(languages), self.num_experts))
        
        for i, lang in enumerate(languages):
            for j in range(self.num_experts):
                expert_matrix[i, j] = normalized_usage[lang][j]
        
        self.language_expert_matrix = expert_matrix
        
        # 専門化度の計算
        specialization_scores = self._compute_specialization_scores(expert_matrix)
        
        # 結果の整理
        analysis_results = {
            'languages': languages,
            'expert_usage_matrix': expert_matrix.tolist(),
            'normalized_usage': normalized_usage,
            'specialization_scores': specialization_scores,
            'total_tokens_per_language': dict(language_token_counts)
        }
        
        return analysis_results
    
    def _compute_specialization_scores(self, expert_matrix: np.ndarray) -> Dict[str, float]:
        """専門化度の計算"""
        # エントロピーベースの専門化度
        def entropy(p):
            p = p + 1e-10  # ゼロ除算防止
            return -np.sum(p * np.log(p))
        
        # 言語ごとの専門化度（エントロピーの逆数）
        language_specialization = []
        for i in range(expert_matrix.shape[0]):
            lang_distribution = expert_matrix[i, :]
            lang_entropy = entropy(lang_distribution)
            specialization = 1 / (1 + lang_entropy)  # 正規化
            language_specialization.append(specialization)
        
        # エキスパートごとの専門化度
        expert_specialization = []
        for j in range(expert_matrix.shape[1]):
            expert_distribution = expert_matrix[:, j]
            expert_entropy = entropy(expert_distribution)
            specialization = 1 / (1 + expert_entropy)
            expert_specialization.append(specialization)
        
        # 全体の専門化度（ジニ係数的なメトリック）
        flattened = expert_matrix.flatten()
        overall_specialization = np.std(flattened) / (np.mean(flattened) + 1e-10)
        
        return {
            'language_specialization': language_specialization,
            'expert_specialization': expert_specialization,
            'overall_specialization': overall_specialization,
            'avg_language_specialization': np.mean(language_specialization),
            'avg_expert_specialization': np.mean(expert_specialization)
        }
    
    def visualize_expert_specialization(self, analysis_results: Dict, output_dir: str):
        """エキスパート専門化の可視化"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        languages = analysis_results['languages']
        expert_matrix = np.array(analysis_results['expert_usage_matrix'])
        
        # ヒートマップの作成
        plt.figure(figsize=(12, 8))
        
        # メインヒートマップ
        sns.heatmap(
            expert_matrix,
            xticklabels=[f'Expert {i}' for i in range(self.num_experts)],
            yticklabels=languages,
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            cbar_kws={'label': 'Usage Probability'}
        )
        
        plt.title('Expert Usage by Language\n(Higher values indicate stronger specialization)')
        plt.xlabel('Expert Index')
        plt.ylabel('Source Language')
        plt.tight_layout()
        
        heatmap_path = output_path / 'expert_specialization_heatmap.png'
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 専門化度の可視化
        specialization_scores = analysis_results['specialization_scores']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 言語別専門化度
        ax1.bar(range(len(languages)), specialization_scores['language_specialization'])
        ax1.set_xlabel('Language')
        ax1.set_ylabel('Specialization Score')
        ax1.set_title('Language Specialization Scores')
        ax1.set_xticks(range(len(languages)))
        ax1.set_xticklabels(languages, rotation=45)
        
        # エキスパート別専門化度
        expert_indices = list(range(self.num_experts))
        ax2.bar(expert_indices, specialization_scores['expert_specialization'])
        ax2.set_xlabel('Expert Index')
        ax2.set_ylabel('Specialization Score')
        ax2.set_title('Expert Specialization Scores')
        
        plt.tight_layout()
        specialization_path = output_path / 'specialization_scores.png'
        plt.savefig(specialization_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualization saved to {output_path}")
    
    def save_analysis(self, analysis_results: Dict, output_dir: str):
        """分析結果の保存"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 分析結果の保存
        results_path = output_path / "expert_specialization_analysis.json"
        with open(results_path, 'w') as f:
            json.dump(analysis_results, f, indent=2, default=str)
        
        logger.info(f"Expert specialization analysis saved to {results_path}")

def run_comprehensive_evaluation(
    model: MatformerMoET5ForConditionalGeneration,
    tokenizer: T5Tokenizer,
    test_data: List[Dict[str, str]],
    output_dir: str,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    包括的評価の実行
    
    Args:
        model: 評価対象モデル
        tokenizer: トークナイザー
        test_data: テストデータ
        output_dir: 出力ディレクトリ
        device: デバイス
        
    Returns:
        Dict: 包括的評価結果
    """
    logger.info("Starting comprehensive evaluation...")
    
    # 弾力的推論の評価
    elastic_evaluator = ElasticInferenceEvaluator(model, tokenizer, device)
    elastic_results = elastic_evaluator.evaluate_granularities(test_data)
    trade_off_analysis = elastic_evaluator.analyze_trade_offs()
    elastic_evaluator.save_results(output_dir)
    
    # エキスパート専門化の分析
    expert_analyzer = ExpertSpecializationAnalyzer(model, tokenizer, device)
    expert_analysis = expert_analyzer.analyze_expert_usage(test_data)
    expert_analyzer.visualize_expert_specialization(expert_analysis, output_dir)
    expert_analyzer.save_analysis(expert_analysis, output_dir)
    
    # 包括的レポートの作成
    comprehensive_results = {
        'elastic_inference': {
            'granularity_results': elastic_results,
            'trade_off_analysis': trade_off_analysis
        },
        'expert_specialization': expert_analysis,
        'model_info': {
            'num_experts': model.moe_config['num_experts'],
            'top_k': model.moe_config['top_k'],
            'granularities': model.moe_config['granularity_names'],
            'total_parameters': sum(p.numel() for p in model.parameters())
        }
    }
    
    # 総合レポートの保存
    report_path = Path(output_dir) / "comprehensive_evaluation_report.json"
    with open(report_path, 'w') as f:
        json.dump(comprehensive_results, f, indent=2, default=str)
    
    logger.info(f"Comprehensive evaluation completed. Results saved to {output_dir}")
    
    return comprehensive_results
