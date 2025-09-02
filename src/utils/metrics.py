"""
Metrics: Evaluation metrics for translation quality

翻訳品質評価のためのメトリクス計算
"""

import torch
from typing import List, Dict, Union, Any
import logging
from collections import defaultdict
import re
import string
from pathlib import Path

try:
    import sacrebleu
    SACREBLEU_AVAILABLE = True
except ImportError:
    SACREBLEU_AVAILABLE = False
    logging.warning("sacrebleu not available, using simplified BLEU")

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    logging.warning("rouge_score not available, using simplified ROUGE")

try:
    import evaluate
    EVALUATE_AVAILABLE = True
except ImportError:
    EVALUATE_AVAILABLE = False
    logging.warning("evaluate library not available")

logger = logging.getLogger(__name__)

def compute_bleu(predictions: List[str], references: List[str]) -> float:
    """
    BLEU スコアの計算
    
    Args:
        predictions: 予測テキストのリスト
        references: 参照テキストのリスト
        
    Returns:
        float: BLEU スコア
    """
    if len(predictions) != len(references):
        raise ValueError("Number of predictions and references must match")
    
    if SACREBLEU_AVAILABLE:
        # SacreBLEU を使用（推奨）
        try:
            # 参照を適切な形式に変換
            refs = [[ref] for ref in references]
            bleu = sacrebleu.corpus_bleu(predictions, list(zip(*refs)))
            return bleu.score
        except Exception as e:
            logger.warning(f"SacreBLEU failed: {e}, falling back to simple BLEU")
    
    # 簡易BLEU実装
    return _compute_simple_bleu(predictions, references)

def _compute_simple_bleu(predictions: List[str], references: List[str], max_n: int = 4) -> float:
    """簡易BLEU実装"""
    if not predictions or not references:
        return 0.0
    
    def get_ngrams(text: str, n: int) -> List[str]:
        tokens = text.lower().split()
        return [' '.join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    
    def compute_precision(pred_ngrams: List[str], ref_ngrams: List[str]) -> float:
        if not pred_ngrams:
            return 0.0
        
        pred_count = defaultdict(int)
        ref_count = defaultdict(int)
        
        for ngram in pred_ngrams:
            pred_count[ngram] += 1
        for ngram in ref_ngrams:
            ref_count[ngram] += 1
        
        matches = sum(min(pred_count[ngram], ref_count[ngram]) for ngram in pred_count)
        return matches / len(pred_ngrams)
    
    # 各n-gramでの精度計算
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = []
        ref_ngrams = []
        
        for pred, ref in zip(predictions, references):
            pred_ngrams.extend(get_ngrams(pred, n))
            ref_ngrams.extend(get_ngrams(ref, n))
        
        precision = compute_precision(pred_ngrams, ref_ngrams)
        precisions.append(precision)
    
    # 幾何平均
    if all(p > 0 for p in precisions):
        geo_mean = torch.tensor(precisions).log().mean().exp().item()
    else:
        geo_mean = 0.0
    
    # 簡易化されたbrevity penalty
    pred_len = sum(len(pred.split()) for pred in predictions)
    ref_len = sum(len(ref.split()) for ref in references)
    
    if pred_len == 0:
        return 0.0
    
    bp = min(1.0, ref_len / pred_len) if pred_len > ref_len else 1.0
    
    return geo_mean * bp * 100

def compute_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """
    ROUGE スコアの計算
    
    Args:
        predictions: 予測テキストのリスト
        references: 参照テキストのリスト
        
    Returns:
        Dict[str, float]: ROUGE スコア辞書
    """
    if len(predictions) != len(references):
        raise ValueError("Number of predictions and references must match")
    
    if ROUGE_AVAILABLE:
        try:
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            
            rouge1_scores = []
            rouge2_scores = []
            rougeL_scores = []
            
            for pred, ref in zip(predictions, references):
                scores = scorer.score(ref, pred)
                rouge1_scores.append(scores['rouge1'].fmeasure)
                rouge2_scores.append(scores['rouge2'].fmeasure)
                rougeL_scores.append(scores['rougeL'].fmeasure)
            
            return {
                'rouge1': sum(rouge1_scores) / len(rouge1_scores) * 100,
                'rouge2': sum(rouge2_scores) / len(rouge2_scores) * 100,
                'rougeL': sum(rougeL_scores) / len(rougeL_scores) * 100
            }
        except Exception as e:
            logger.warning(f"ROUGE computation failed: {e}, using simplified version")
    
    # 簡易ROUGE実装
    return _compute_simple_rouge(predictions, references)

def _compute_simple_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """簡易ROUGE実装"""
    def get_tokens(text: str) -> set:
        return set(text.lower().split())
    
    def get_bigrams(text: str) -> set:
        tokens = text.lower().split()
        return set(f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1))
    
    def compute_f1(pred_set: set, ref_set: set) -> float:
        if not pred_set and not ref_set:
            return 1.0
        if not pred_set or not ref_set:
            return 0.0
        
        intersection = pred_set & ref_set
        precision = len(intersection) / len(pred_set)
        recall = len(intersection) / len(ref_set)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * precision * recall / (precision + recall)
    
    rouge1_scores = []
    rouge2_scores = []
    
    for pred, ref in zip(predictions, references):
        # ROUGE-1 (unigrams)
        pred_tokens = get_tokens(pred)
        ref_tokens = get_tokens(ref)
        rouge1_scores.append(compute_f1(pred_tokens, ref_tokens))
        
        # ROUGE-2 (bigrams)
        pred_bigrams = get_bigrams(pred)
        ref_bigrams = get_bigrams(ref)
        rouge2_scores.append(compute_f1(pred_bigrams, ref_bigrams))
    
    return {
        'rouge1': sum(rouge1_scores) / len(rouge1_scores) * 100,
        'rouge2': sum(rouge2_scores) / len(rouge2_scores) * 100,
        'rougeL': sum(rouge1_scores) / len(rouge1_scores) * 100  # 簡易化
    }

def compute_meteor(predictions: List[str], references: List[str]) -> float:
    """
    METEOR スコアの計算
    
    Args:
        predictions: 予測テキストのリスト
        references: 参照テキストのリスト
        
    Returns:
        float: METEOR スコア
    """
    if EVALUATE_AVAILABLE:
        try:
            meteor = evaluate.load("meteor")
            result = meteor.compute(predictions=predictions, references=references)
            return result['meteor'] * 100
        except Exception as e:
            logger.warning(f"METEOR computation failed: {e}, using simplified version")
    
    # 簡易METEOR実装
    return _compute_simple_meteor(predictions, references)

def _compute_simple_meteor(predictions: List[str], references: List[str]) -> float:
    """簡易METEOR実装（Exact matchのみ）"""
    def normalize_text(text: str) -> str:
        # 小文字化と句読点除去
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return ' '.join(text.split())
    
    scores = []
    
    for pred, ref in zip(predictions, references):
        pred_norm = normalize_text(pred)
        ref_norm = normalize_text(ref)
        
        pred_tokens = pred_norm.split()
        ref_tokens = ref_norm.split()
        
        if not pred_tokens and not ref_tokens:
            scores.append(1.0)
            continue
        
        if not pred_tokens or not ref_tokens:
            scores.append(0.0)
            continue
        
        # Exact matches
        matches = 0
        pred_matched = [False] * len(pred_tokens)
        ref_matched = [False] * len(ref_tokens)
        
        for i, pred_token in enumerate(pred_tokens):
            for j, ref_token in enumerate(ref_tokens):
                if not ref_matched[j] and pred_token == ref_token:
                    matches += 1
                    pred_matched[i] = True
                    ref_matched[j] = True
                    break
        
        if matches == 0:
            scores.append(0.0)
            continue
        
        precision = matches / len(pred_tokens)
        recall = matches / len(ref_tokens)
        
        if precision + recall == 0:
            scores.append(0.0)
        else:
            f1 = 2 * precision * recall / (precision + recall)
            scores.append(f1)
    
    return sum(scores) / len(scores) * 100

def compute_length_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """
    長さ関連メトリクスの計算
    
    Args:
        predictions: 予測テキストのリスト
        references: 参照テキストのリスト
        
    Returns:
        Dict[str, float]: 長さメトリクス
    """
    pred_lengths = [len(pred.split()) for pred in predictions]
    ref_lengths = [len(ref.split()) for ref in references]
    
    length_ratios = [p / r if r > 0 else 0 for p, r in zip(pred_lengths, ref_lengths)]
    
    return {
        'avg_pred_length': sum(pred_lengths) / len(pred_lengths),
        'avg_ref_length': sum(ref_lengths) / len(ref_lengths),
        'avg_length_ratio': sum(length_ratios) / len(length_ratios),
        'length_ratio_std': torch.tensor(length_ratios).std().item()
    }

def compute_repetition_metrics(predictions: List[str]) -> Dict[str, float]:
    """
    反復メトリクスの計算
    
    Args:
        predictions: 予測テキストのリスト
        
    Returns:
        Dict[str, float]: 反復メトリクス
    """
    def compute_repetition_ratio(text: str, n: int) -> float:
        tokens = text.split()
        if len(tokens) < n:
            return 0.0
        
        ngrams = [' '.join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
        unique_ngrams = set(ngrams)
        
        return 1 - len(unique_ngrams) / len(ngrams) if ngrams else 0.0
    
    repetition_2 = []
    repetition_3 = []
    repetition_4 = []
    
    for pred in predictions:
        repetition_2.append(compute_repetition_ratio(pred, 2))
        repetition_3.append(compute_repetition_ratio(pred, 3))
        repetition_4.append(compute_repetition_ratio(pred, 4))
    
    return {
        'repetition_2gram': sum(repetition_2) / len(repetition_2) * 100,
        'repetition_3gram': sum(repetition_3) / len(repetition_3) * 100,
        'repetition_4gram': sum(repetition_4) / len(repetition_4) * 100
    }

def compute_all_metrics(predictions: List[str], references: List[str]) -> Dict[str, Union[float, Dict]]:
    """
    全メトリクスの計算
    
    Args:
        predictions: 予測テキストのリスト
        references: 参照テキストのリスト
        
    Returns:
        Dict: 全メトリクス結果
    """
    logger.info(f"Computing metrics for {len(predictions)} predictions")
    
    results = {}
    
    try:
        results['bleu'] = compute_bleu(predictions, references)
    except Exception as e:
        logger.error(f"BLEU computation failed: {e}")
        results['bleu'] = 0.0
    
    try:
        results['rouge'] = compute_rouge(predictions, references)
    except Exception as e:
        logger.error(f"ROUGE computation failed: {e}")
        results['rouge'] = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    
    try:
        results['meteor'] = compute_meteor(predictions, references)
    except Exception as e:
        logger.error(f"METEOR computation failed: {e}")
        results['meteor'] = 0.0
    
    try:
        results['length_metrics'] = compute_length_metrics(predictions, references)
    except Exception as e:
        logger.error(f"Length metrics computation failed: {e}")
        results['length_metrics'] = {}
    
    try:
        results['repetition_metrics'] = compute_repetition_metrics(predictions)
    except Exception as e:
        logger.error(f"Repetition metrics computation failed: {e}")
        results['repetition_metrics'] = {}
    
    return results

class MetricsTracker:
    """メトリクス追跡クラス"""
    
    def __init__(self):
        self.metrics_history = []
        self.best_scores = {}
    
    def update(self, metrics: Dict[str, Any], step: int):
        """メトリクス更新"""
        metrics_with_step = {'step': step, **metrics}
        self.metrics_history.append(metrics_with_step)
        
        # ベストスコアの更新
        if 'bleu' in metrics:
            if 'bleu' not in self.best_scores or metrics['bleu'] > self.best_scores['bleu']['score']:
                self.best_scores['bleu'] = {'score': metrics['bleu'], 'step': step}
        
        if 'rouge' in metrics and isinstance(metrics['rouge'], dict):
            for rouge_type, score in metrics['rouge'].items():
                key = f'rouge_{rouge_type}'
                if key not in self.best_scores or score > self.best_scores[key]['score']:
                    self.best_scores[key] = {'score': score, 'step': step}
    
    def get_best_scores(self) -> Dict[str, Dict]:
        """ベストスコアの取得"""
        return self.best_scores
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """メトリクスサマリーの取得"""
        if not self.metrics_history:
            return {}
        
        latest = self.metrics_history[-1]
        
        return {
            'latest_metrics': latest,
            'best_scores': self.best_scores,
            'total_steps': len(self.metrics_history)
        }

# HF Trainer 互換の compute_metrics シム
def compute_metrics(eval_preds) -> Dict[str, float]:
    """
    Hugging Face Trainer 用の compute_metrics 互換関数。
    eval_preds は通常 (predictions, labels) もしくは EvalPrediction を受け取る。
    本実装ではテキスト復元は呼び出し元で行う想定のため、ここでは安全な no-op を返す。
    Notebook では生成テキストに対して compute_all_metrics を直接呼び出す。
    """
    try:
        # 形だけのメトリクス
        return {}
    except Exception:
        return {}
