"""
Data Processing: Advanced data handling for multilingual translation

多言語翻訳データの高度な処理システム
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
from pathlib import Path
import json
from datasets import load_dataset, Dataset as HFDataset, concatenate_datasets
from transformers import T5Tokenizer, DataCollatorForSeq2Seq
import numpy as np
from collections import defaultdict
import random

logger = logging.getLogger(__name__)

class MultilingualTranslationDataset(Dataset):
    """
    多言語翻訳データセットクラス
    
    特徴:
    - 複数言語ペアの統合
    - 動的データサンプリング
    - 低リソース言語のブースト
    - カスタムフィルタリング
    """
    
    def __init__(
        self,
        datasets_config: List[Dict],
        tokenizer: T5Tokenizer,
        max_source_length: int = 256,
        max_target_length: int = 256,
        preprocessing_config: Optional[Dict] = None,
        split: str = "train"
    ):
        """
        Args:
            datasets_config: データセット設定のリスト
            tokenizer: トークナイザー
            max_source_length: ソーステキストの最大長
            max_target_length: ターゲットテキストの最大長
            preprocessing_config: 前処理設定
            split: データセットの分割（train/validation/test）
        """
        self.datasets_config = datasets_config
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.split = split
        
        # デフォルトの前処理設定
        default_preprocessing = {
            'min_length': 5,
            'max_length': 512,
            'min_ratio': 0.3,
            'max_ratio': 3.0,
            'remove_duplicates': True,
            'normalize_whitespace': True,
            'low_resource_boost': True,
            'low_resource_threshold': 10000,
            'low_resource_weight': 2.0
        }
        
        if preprocessing_config:
            default_preprocessing.update(preprocessing_config)
        self.preprocessing_config = default_preprocessing
        
        # データセットの読み込みと前処理
        self.examples = []
        self.language_pairs = []
        self.language_stats = defaultdict(int)
        
        self._load_and_preprocess_datasets()
        self._compute_sampling_weights()
        
        logger.info(f"Loaded {len(self.examples)} examples for {split} split")
        logger.info(f"Language distribution: {dict(self.language_stats)}")
    
    def _load_and_preprocess_datasets(self):
        """データセットの読み込みと前処理"""
        all_datasets = []
        
        for config in self.datasets_config:
            try:
                # データセットの読み込み
                dataset = load_dataset(
                    config['name'], 
                    config.get('config_name'), 
                    split=self.split
                )
                
                # サイズ制限
                if 'max_samples' in config:
                    max_samples = config['max_samples']
                    if len(dataset) > max_samples:
                        # ランダムサンプリング
                        indices = random.sample(range(len(dataset)), max_samples)
                        dataset = dataset.select(indices)
                
                # 前処理
                processed_dataset = self._preprocess_dataset(dataset, config)
                
                if len(processed_dataset) > 0:
                    all_datasets.append(processed_dataset)
                    
                    # 統計更新
                    lang_pair = self._get_language_pair(config)
                    self.language_pairs.append(lang_pair)
                    self.language_stats[lang_pair] += len(processed_dataset)
                    
                    logger.info(f"Loaded {len(processed_dataset)} examples from {config['name']} ({config.get('config_name', 'default')})")
                
            except Exception as e:
                logger.error(f"Failed to load dataset {config['name']}: {e}")
                continue
        
        # データセットの統合
        if all_datasets:
            combined_dataset = concatenate_datasets(all_datasets)
            self.examples = list(combined_dataset)
        else:
            logger.warning("No datasets loaded successfully")
            self.examples = []
    
    def _preprocess_dataset(self, dataset: HFDataset, config: Dict) -> HFDataset:
        """個別データセットの前処理"""
        # データ形式の正規化
        def normalize_example(example):
            # 翻訳ペアの抽出
            if 'translation' in example:
                translation = example['translation']
                # 言語コードの取得
                source_lang = config.get('source_lang')
                target_lang = config.get('target_lang')
                
                if source_lang and target_lang:
                    source_text = translation.get(source_lang, '')
                    target_text = translation.get(target_lang, '')
                else:
                    # 最初の2つの言語を使用
                    langs = list(translation.keys())
                    if len(langs) >= 2:
                        source_text = translation[langs[0]]
                        target_text = translation[langs[1]]
                        source_lang = langs[0]
                        target_lang = langs[1]
                    else:
                        return None
            else:
                # 直接的なソース・ターゲット形式
                source_text = example.get('source', example.get('src', ''))
                target_text = example.get('target', example.get('tgt', ''))
                source_lang = config.get('source_lang', 'unknown')
                target_lang = config.get('target_lang', 'unknown')
            
            if not source_text or not target_text:
                return None
            
            # テキストの正規化
            if self.preprocessing_config['normalize_whitespace']:
                source_text = ' '.join(source_text.split())
                target_text = ' '.join(target_text.split())
            
            return {
                'source': source_text,
                'target': target_text,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'dataset_name': config['name']
            }
        
        # 正規化の適用
        processed = dataset.map(normalize_example, remove_columns=dataset.column_names)
        processed = processed.filter(lambda x: x is not None)
        
        # フィルタリング
        if self.preprocessing_config['min_length'] > 0:
            processed = processed.filter(
                lambda x: len(x['source'].split()) >= self.preprocessing_config['min_length'] and 
                         len(x['target'].split()) >= self.preprocessing_config['min_length']
            )
        
        if self.preprocessing_config['max_length'] < float('inf'):
            processed = processed.filter(
                lambda x: len(x['source'].split()) <= self.preprocessing_config['max_length'] and 
                         len(x['target'].split()) <= self.preprocessing_config['max_length']
            )
        
        # 長さ比率フィルタリング
        def length_ratio_filter(example):
            source_len = len(example['source'].split())
            target_len = len(example['target'].split())
            if target_len == 0:
                return False
            ratio = source_len / target_len
            return (self.preprocessing_config['min_ratio'] <= ratio <= self.preprocessing_config['max_ratio'])
        
        processed = processed.filter(length_ratio_filter)
        
        # 重複除去
        if self.preprocessing_config['remove_duplicates']:
            # 簡易重複除去（ソーステキストベース）
            seen_sources = set()
            unique_examples = []
            for example in processed:
                if example['source'] not in seen_sources:
                    seen_sources.add(example['source'])
                    unique_examples.append(example)
            
            processed = HFDataset.from_list(unique_examples)
        
        return processed
    
    def _get_language_pair(self, config: Dict) -> str:
        """言語ペアの文字列表現を取得"""
        source_lang = config.get('source_lang', 'unknown')
        target_lang = config.get('target_lang', 'unknown')
        return f"{source_lang}-{target_lang}"
    
    def _compute_sampling_weights(self):
        """サンプリング重みの計算（低リソース言語のブースト）"""
        if not self.preprocessing_config['low_resource_boost']:
            self.sampling_weights = [1.0] * len(self.examples)
            return
        
        self.sampling_weights = []
        threshold = self.preprocessing_config['low_resource_threshold']
        boost_weight = self.preprocessing_config['low_resource_weight']
        
        for example in self.examples:
            lang_pair = f"{example['source_lang']}-{example['target_lang']}"
            count = self.language_stats[lang_pair]
            
            if count < threshold:
                weight = boost_weight
            else:
                weight = 1.0
            
            self.sampling_weights.append(weight)
        
        logger.info(f"Computed sampling weights. Low-resource boost applied to {sum(1 for w in self.sampling_weights if w > 1.0)} examples")
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """単一サンプルの取得"""
        example = self.examples[idx]
        
        # T5形式のプレフィックス追加
        source_text = f"translate {example['source_lang']} to {example['target_lang']}: {example['source']}"
        target_text = example['target']
        
        # トークナイゼーション
        source_encoding = self.tokenizer(
            source_text,
            max_length=self.max_source_length,
            padding=False,
            truncation=True,
            return_tensors=None
        )
        
        target_encoding = self.tokenizer(
            target_text,
            max_length=self.max_target_length,
            padding=False,
            truncation=True,
            return_tensors=None
        )
        
        return {
            'input_ids': source_encoding['input_ids'],
            'attention_mask': source_encoding['attention_mask'],
            'labels': target_encoding['input_ids'],
            'source_lang': example['source_lang'],
            'target_lang': example['target_lang'],
            'dataset_name': example['dataset_name'],
            'sampling_weight': self.sampling_weights[idx]
        }
    
    def get_language_statistics(self) -> Dict[str, Any]:
        """言語統計の取得"""
        return {
            'language_pairs': dict(self.language_stats),
            'total_examples': len(self.examples),
            'unique_language_pairs': len(self.language_stats),
            'low_resource_pairs': [
                pair for pair, count in self.language_stats.items() 
                if count < self.preprocessing_config['low_resource_threshold']
            ]
        }

class WeightedRandomSampler:
    """重み付きランダムサンプリング（低リソース言語のブースト用）"""
    
    def __init__(self, dataset: MultilingualTranslationDataset, replacement: bool = True):
        self.dataset = dataset
        self.replacement = replacement
        self.weights = torch.tensor(dataset.sampling_weights, dtype=torch.float)
    
    def __iter__(self):
        if self.replacement:
            # 復元抽出
            for _ in range(len(self.dataset)):
                yield torch.multinomial(self.weights, 1).item()
        else:
            # 非復元抽出
            indices = torch.multinomial(self.weights, len(self.dataset), replacement=False)
            for idx in indices:
                yield idx.item()
    
    def __len__(self):
        return len(self.dataset)

class MatformerMoEDataCollator(DataCollatorForSeq2Seq):
    """
    Matformer-MoE専用データコレクター
    
    追加機能:
    - 動的パディング
    - バッチ内統計の追加
    - メタデータの保持
    """
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 標準的なコレーションを実行
        batch = super().__call__(features)
        
        # メタデータの追加
        batch['source_langs'] = [f['source_lang'] for f in features]
        batch['target_langs'] = [f['target_lang'] for f in features]
        batch['dataset_names'] = [f['dataset_name'] for f in features]
        batch['sampling_weights'] = torch.tensor([f['sampling_weight'] for f in features])
        
        # バッチ統計
        batch['batch_stats'] = {
            'avg_source_length': torch.tensor([len(f['input_ids']) for f in features]).float().mean().item(),
            'avg_target_length': torch.tensor([len(f['labels']) for f in features]).float().mean().item(),
            'unique_source_langs': len(set(batch['source_langs'])),
            'unique_target_langs': len(set(batch['target_langs']))
        }
        
        return batch

def create_dataloaders(
    datasets_config: List[Dict],
    tokenizer: T5Tokenizer,
    batch_size: int = 8,
    max_source_length: int = 256,
    max_target_length: int = 256,
    preprocessing_config: Optional[Dict] = None,
    num_workers: int = 4,
    use_weighted_sampling: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    訓練・検証・テスト用データローダーの作成
    
    Args:
        datasets_config: データセット設定
        tokenizer: トークナイザー
        batch_size: バッチサイズ
        max_source_length: ソーステキスト最大長
        max_target_length: ターゲットテキスト最大長
        preprocessing_config: 前処理設定
        num_workers: ワーカー数
        use_weighted_sampling: 重み付きサンプリングを使用するか
        
    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: 訓練、検証、テストデータローダー
    """
    
    # データセットの作成
    train_dataset = MultilingualTranslationDataset(
        datasets_config=datasets_config,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        preprocessing_config=preprocessing_config,
        split="train"
    )
    
    eval_dataset = MultilingualTranslationDataset(
        datasets_config=datasets_config,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        preprocessing_config=preprocessing_config,
        split="validation"
    )
    
    test_dataset = MultilingualTranslationDataset(
        datasets_config=datasets_config,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        preprocessing_config=preprocessing_config,
        split="test"
    )
    
    # データコレクターの作成
    data_collator = MatformerMoEDataCollator(
        tokenizer=tokenizer,
        model=None,  # 推論時は不要
        padding=True,
        max_length=max_target_length,
        pad_to_multiple_of=8,  # T4 GPU最適化
        return_tensors="pt"
    )
    
    # サンプラーの設定
    train_sampler = None
    if use_weighted_sampling and len(train_dataset) > 0:
        train_sampler = WeightedRandomSampler(train_dataset, replacement=True)
    
    # データローダーの作成
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=data_collator,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=data_collator,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=data_collator,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # 統計情報のログ
    logger.info("Dataloader statistics:")
    logger.info(f"  Train: {len(train_dataset)} examples, {len(train_dataloader)} batches")
    logger.info(f"  Eval: {len(eval_dataset)} examples, {len(eval_dataloader)} batches")
    logger.info(f"  Test: {len(test_dataset)} examples, {len(test_dataloader)} batches")
    
    # 言語統計
    train_stats = train_dataset.get_language_statistics()
    logger.info(f"  Language pairs: {train_stats['unique_language_pairs']}")
    logger.info(f"  Low-resource pairs: {len(train_stats['low_resource_pairs'])}")
    
    return train_dataloader, eval_dataloader, test_dataloader
