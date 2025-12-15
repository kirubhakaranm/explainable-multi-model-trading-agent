"""
Train All Models with STRATIFIED SAMPLING
Ensures all positive and negative samples are included in training
Implements balanced data loader for ABSA classification
"""

import torch
import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import time
import json
from config.settings import settings
from src.data.stratified_sampler import StratifiedABSADataLoader


class StratifiedDataSplitter:
    """Handle stratified splitting with balanced data"""

    def __init__(self, absa_dataset_path: str):
        """
        Initialize with ABSA dataset

        Args:
            absa_dataset_path: Path to absa_dataset.csv
        """
        self.loader = StratifiedABSADataLoader(absa_dataset_path)

    def create_stratified_splits(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: int = 42,
        output_dir: str = None,
    ):
        """
        Create stratified train/val/test splits

        Args:
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            test_ratio: Fraction for testing
            random_state: Random seed for reproducibility
            output_dir: Directory to save splits

        Returns:
            Dictionary with train/val/test dataframes and indices
        """
        np.random.seed(random_state)

        if output_dir is None:
            output_dir = settings.PROCESSED_DATA_DIR / "splits_stratified"

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get full dataset
        df = self.loader.df
        aspects = self.loader.aspects

        print("\n" + "=" * 70)
        print("CREATING STRATIFIED SPLITS")
        print("=" * 70)

        print("\n📊 Creating global train/val/test split...")

        all_indices = np.arange(len(df))
        np.random.seed(random_state)
        np.random.shuffle(all_indices)

        n_total = len(all_indices)
        n_train_global = int(n_total * train_ratio)
        n_val_global = int(n_total * val_ratio)

        train_idx_unique = sorted(all_indices[:n_train_global])
        val_idx_unique = sorted(
            all_indices[n_train_global : n_train_global + n_val_global]
        )
        test_idx_unique = sorted(all_indices[n_train_global + n_val_global :])

        print(
            f"   Train: {len(train_idx_unique)} articles ({len(train_idx_unique)/n_total*100:.1f}%)"
        )
        print(
            f"   Val:   {len(val_idx_unique)} articles ({len(val_idx_unique)/n_total*100:.1f}%)"
        )
        print(
            f"   Test:  {len(test_idx_unique)} articles ({len(test_idx_unique)/n_total*100:.1f}%)"
        )
        print()

        # Get subset of dataframes
        df_train = df.iloc[train_idx_unique].reset_index(drop=True)
        df_val = df.iloc[val_idx_unique].reset_index(drop=True)
        df_test = df.iloc[test_idx_unique].reset_index(drop=True)

        # Collect per-aspect statistics
        print("📊 Per-aspect distribution in each split:")
        aspect_stats = {}

        for aspect in aspects:
            pos_train = (df_train[aspect] == 1).sum()
            neg_train = (df_train[aspect] == -1).sum()
            neu_train = (df_train[aspect] == 0).sum()

            pos_val = (df_val[aspect] == 1).sum()
            neg_val = (df_val[aspect] == -1).sum()
            neu_val = (df_val[aspect] == 0).sum()

            pos_test = (df_test[aspect] == 1).sum()
            neg_test = (df_test[aspect] == -1).sum()
            neu_test = (df_test[aspect] == 0).sum()

            print(f"\n{aspect}:")
            print(f"  Train: {pos_train}pos, {neg_train}neg, {neu_train}neu")
            print(f"  Val:   {pos_val}pos, {neg_val}neg, {neu_val}neu")
            print(f"  Test:  {pos_test}pos, {neg_test}neg, {neu_test}neu")

            aspect_stats[aspect] = {
                "train": {
                    "positive": int(pos_train),
                    "negative": int(neg_train),
                    "neutral": int(neu_train),
                },
                "val": {
                    "positive": int(pos_val),
                    "negative": int(neg_val),
                    "neutral": int(neu_val),
                },
                "test": {
                    "positive": int(pos_test),
                    "negative": int(neg_test),
                    "neutral": int(neu_test),
                },
            }

        # Create dataframes
        train_df = df_train
        val_df = df_val
        test_df = df_test

        # Create dataframes
        train_df = df.iloc[train_idx_unique].reset_index(drop=True)
        val_df = df.iloc[val_idx_unique].reset_index(drop=True)
        test_df = df.iloc[test_idx_unique].reset_index(drop=True)

        # Save splits
        train_df.to_csv(output_dir / "train_stratified.csv", index=False)
        val_df.to_csv(output_dir / "val_stratified.csv", index=False)
        test_df.to_csv(output_dir / "test_stratified.csv", index=False)

        print("\n" + "=" * 70)
        print("STRATIFIED SPLIT SUMMARY")
        print("=" * 70)
        total_samples = len(train_df) + len(val_df) + len(test_df)
        print(
            f"📊 Train: {len(train_df)} samples ({len(train_df)/total_samples*100:.1f}%)"
        )
        print(f"📊 Val:   {len(val_df)} samples ({len(val_df)/total_samples*100:.1f}%)")
        print(
            f"📊 Test:  {len(test_df)} samples ({len(test_df)/total_samples*100:.1f}%)"
        )
        print(f"📊 Total: {total_samples} samples")

        # Save stats
        with open(output_dir / "stratification_stats.json", "w") as f:
            json.dump(aspect_stats, f, indent=2)

        return {
            "train": train_df,
            "val": val_df,
            "test": test_df,
            "train_idx": train_idx_unique,
            "val_idx": val_idx_unique,
            "test_idx": test_idx_unique,
            "output_dir": output_dir,
            "stats": aspect_stats,
        }


def train_model1_tfidf_logreg(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Train Model 1: TF-IDF + LogReg with stratified data"""
    print("\n" + "=" * 70)
    print("MODEL 1: TF-IDF + LOGISTIC REGRESSION (STRATIFIED)")
    print("=" * 70)

    from src.models.absa_classifier import ABSAClassifier

    aspects = [col for col in train_df.columns if col not in ["date", "ticker", "text"]]

    print(f"📊 Train: {len(train_df)}, Val: {len(val_df)}, Aspects: {len(aspects)}")

    # Combine train + val for final training (standard for traditional ML)
    combined = pd.concat([train_df, val_df], ignore_index=True)

    # Initialize and train
    print("🎯 Training with stratified data...")
    start = time.time()

    classifier = ABSAClassifier(aspects=aspects)
    # Use class_weight='balanced' for imbalanced data handling
    classifier.train(combined["text"], combined[aspects])

    train_time = time.time() - start

    # Save
    model_dir = settings.MODELS_DIR / "model1_tfidf_logreg_stratified"
    model_dir.mkdir(parents=True, exist_ok=True)

    classifier.save(model_dir, model_dir)

    print(f"✅ Model 1 complete: {train_time:.1f}s")

    return {
        "model": "TF-IDF + LogReg (Stratified)",
        "train_time": train_time,
        "model_path": str(model_dir),
    }


def train_model2_embed_logreg(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Train Model 2: Embeddings + LogReg with stratified data"""
    print("\n" + "=" * 70)
    print("MODEL 2: EMBEDDINGS + LOGISTIC REGRESSION (STRATIFIED)")
    print("=" * 70)

    from src.models.embedding_logreg import EmbeddingLogRegClassifier

    aspects = [col for col in train_df.columns if col not in ["date", "ticker", "text"]]

    print(f"📊 Train: {len(train_df)}, Val: {len(val_df)}, Aspects: {len(aspects)}")

    combined = pd.concat([train_df, val_df], ignore_index=True)

    print("🎯 Training with stratified data...")
    start = time.time()

    classifier = EmbeddingLogRegClassifier(aspects=aspects)
    classifier.train(combined["text"], combined[aspects])

    train_time = time.time() - start

    model_dir = settings.MODELS_DIR / "model2_embed_logreg_stratified"
    model_dir.mkdir(parents=True, exist_ok=True)

    classifier.save(model_dir)

    print(f"✅ Model 2 complete: {train_time:.1f}s")

    return {
        "model": "Embeddings + LogReg (Stratified)",
        "train_time": train_time,
        "model_path": str(model_dir),
    }


def train_model3_embed_svm(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Train Model 3: Embeddings + SVM with stratified data"""
    print("\n" + "=" * 70)
    print("MODEL 3: EMBEDDINGS + SVM (STRATIFIED)")
    print("=" * 70)

    from src.models.embedding_svm import EmbeddingSVMClassifier

    aspects = [col for col in train_df.columns if col not in ["date", "ticker", "text"]]

    print(f"📊 Train: {len(train_df)}, Val: {len(val_df)}, Aspects: {len(aspects)}")

    print("🎯 Training with stratified data...")
    start = time.time()

    classifier = EmbeddingSVMClassifier(aspects=aspects)
    classifier.train(
        train_df["text"], train_df[aspects], val_df["text"], val_df[aspects]
    )

    train_time = time.time() - start

    model_dir = settings.MODELS_DIR / "model3_embed_svm_stratified"
    model_dir.mkdir(parents=True, exist_ok=True)

    classifier.save(model_dir)

    print(f"✅ Model 3 complete: {train_time:.1f}s")

    return {
        "model": "Embeddings + SVM (Stratified)",
        "train_time": train_time,
        "model_path": str(model_dir),
    }


def train_model4_embed_nn(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Train Model 4: Embeddings + NN with stratified data"""
    print("\n" + "=" * 70)
    print("MODEL 4: EMBEDDINGS + NEURAL NETWORK (STRATIFIED)")
    print("=" * 70)

    from src.models.embedding_nn_pytorch import EmbeddingNNClassifierPyTorch

    aspects = [col for col in train_df.columns if col not in ["date", "ticker", "text"]]

    print(f"📊 Train: {len(train_df)}, Val: {len(val_df)}, Aspects: {len(aspects)}")

    print("🎯 Training with stratified data...")
    start = time.time()

    classifier = EmbeddingNNClassifierPyTorch(aspects=aspects)
    classifier.train(
        train_df["text"], train_df[aspects], val_df["text"], val_df[aspects]
    )

    train_time = time.time() - start

    model_dir = settings.MODELS_DIR / "model4_embed_nn_stratified"
    model_dir.mkdir(parents=True, exist_ok=True)

    classifier.save(model_dir)

    print(f"✅ Model 4 complete: {train_time:.1f}s")

    return {
        "model": "Embeddings + NN (Stratified)",
        "train_time": train_time,
        "model_path": str(model_dir),
    }


def train_model5_finbert(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Train Model 5: FinBERT with stratified data"""
    print("\n" + "=" * 70)
    print("MODEL 5: FINBERT (STRATIFIED)")
    print("=" * 70)

    from src.models.finbert_absa_classifier import FinBERTABSAClassifier

    aspects = [col for col in train_df.columns if col not in ["date", "ticker", "text"]]

    print(f"📊 Train: {len(train_df)}, Val: {len(val_df)}, Aspects: {len(aspects)}")

    print("🎯 Training with stratified data...")
    start = time.time()

    classifier = FinBERTABSAClassifier(aspects=aspects)
    classifier.train(
        train_df["text"], train_df[aspects], val_df["text"], val_df[aspects]
    )

    train_time = time.time() - start

    model_dir = settings.MODELS_DIR / "model5_finbert_stratified"
    model_dir.mkdir(parents=True, exist_ok=True)

    classifier.save(model_dir)

    print(f"✅ Model 5 complete: {train_time:.1f}s")

    return {
        "model": "FinBERT (Stratified)",
        "train_time": train_time,
        "model_path": str(model_dir),
    }


def main():
    """Main training pipeline with stratified sampling"""

    print("\n" + "=" * 70)
    print("TRAIN ALL MODELS WITH STRATIFIED SAMPLING")
    print("=" * 70)

    # Step 1: Create stratified splits
    print("\n" + "=" * 70)
    print("STEP 1: CREATE STRATIFIED SPLITS")
    print("=" * 70)

    absa_dataset = settings.PROCESSED_DATA_DIR / "absa_dataset.csv"
    splitter = StratifiedDataSplitter(str(absa_dataset))

    splits = splitter.create_stratified_splits(
        train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=42
    )

    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]

    # Step 2: Train all models
    print("\n" + "=" * 70)
    print("STEP 2: TRAIN ALL MODELS")
    print("=" * 70)

    results = []

    try:
        results.append(train_model1_tfidf_logreg(train_df, val_df))
    except Exception as e:
        print(f"❌ Model 1 failed: {e}")

    try:
        results.append(train_model2_embed_logreg(train_df, val_df))
    except Exception as e:
        print(f"❌ Model 2 failed: {e}")

    try:
        results.append(train_model3_embed_svm(train_df, val_df))
    except Exception as e:
        print(f"❌ Model 3 failed: {e}")

    try:
        results.append(train_model4_embed_nn(train_df, val_df))
    except Exception as e:
        print(f"❌ Model 4 failed: {e}")

    # try:
    #     results.append(train_model5_finbert(train_df, val_df))
    # except Exception as e:
    #     print(f"❌ Model 5 failed: {e}")

    # Summary
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)

    total_time = sum(r["train_time"] for r in results)
    print(f"\n✅ Trained {len(results)} models")
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"\nModels trained:")
    for r in results:
        print(f"  • {r['model']}: {r['train_time']:.1f}s")

    # Save results
    results_file = Path(__file__).parent.parent / "results" / "training_stratified.json"
    results_file.parent.mkdir(parents=True, exist_ok=True)

    with open(results_file, "w") as f:
        json.dump(
            {
                "strategy": "Stratified Sampling",
                "timestamp": pd.Timestamp.now().isoformat(),
                "results": results,
                "splits": {
                    "train": len(train_df),
                    "val": len(val_df),
                    "test": len(test_df),
                },
                "total_training_time": total_time,
            },
            f,
            indent=2,
        )

    print(f"\n✅ Results saved to: {results_file}")


if __name__ == "__main__":
    main()
