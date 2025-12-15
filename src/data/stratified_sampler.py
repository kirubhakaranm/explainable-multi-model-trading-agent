"""
Stratified Data Sampler for Imbalanced ABSA Data
Ensures all positive and negative samples are included in training
with balanced neutral samples
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class StratifiedABSADataLoader:
    """
    Load ABSA data with stratified sampling to handle class imbalance

    Strategy:
    - Include ALL positive (1) and negative (-1) samples (100%)
    """

    def __init__(self, data_path: str = None):
        """
        Initialize data loader

        Args:
            data_path: Path to absa_dataset.csv
        """
        if data_path is None:
            data_path = (
                Path(__file__).parent.parent / "data" / "processed" / "absa_dataset.csv"
            )

        self.data_path = Path(data_path)
        self.df = pd.read_csv(self.data_path)

        # Aspect columns (all ABSA sentiment labels)
        self.aspects = [
            "Earnings",
            "Revenue",
            "Market_Position",
            "Regulatory_Risk",
            "Management",
            "Acquisitions",
            "Product_Innovation",
            "Operational_Issues",
            "Market_Sentiment",
            "Future_Guidance",
        ]

        logger.info(f"Loaded {len(self.df)} samples with {len(self.aspects)} aspects")

    def get_stratified_indices(self, aspect: str, random_state: int = 42) -> np.ndarray:
        """
        Get stratified indices for a specific aspect

        Strategy:
        1. Get all positive samples (index where label == 1)
        2. Get all negative samples (index where label == -1)
        3. Get all neutral samples (index where label == 0)
        4. Sample neutral to match positive+negative count
        5. Return combined indices

        Args:
            aspect: Aspect name (e.g., 'Earnings')
            random_state: Random seed for reproducibility

        Returns:
            Array of indices for training (stratified)
        """
        np.random.seed(random_state)

        positive_idx = self.df[self.df[aspect] == 1].index.tolist()
        negative_idx = self.df[self.df[aspect] == -1].index.tolist()
        neutral_idx = self.df[self.df[aspect] == 0].index.tolist()

        # Number of signal samples (always include all)
        n_signal = len(positive_idx) + len(negative_idx)

        # Sample neutral to match signal count (balanced)
        n_neutral_samples = min(n_signal, len(neutral_idx))
        neutral_sampled = np.random.choice(
            neutral_idx, size=n_neutral_samples, replace=False
        )

        # Combine all indices
        all_indices = np.concatenate([positive_idx, negative_idx, neutral_sampled])

        # Shuffle
        np.random.shuffle(all_indices)

        stats = {
            "positive": len(positive_idx),
            "negative": len(negative_idx),
            "neutral_available": len(neutral_idx),
            "neutral_sampled": n_neutral_samples,
            "total": len(all_indices),
            "ratio_before": f"1:{len(neutral_idx)/(len(positive_idx)+len(negative_idx)):.1f}",
            "ratio_after": f"1:{n_neutral_samples/n_signal:.1f}",
        }

        logger.info(f"\n{aspect}:")
        logger.info(f"  ✅ Positive: {stats['positive']}")
        logger.info(f"  ❌ Negative: {stats['negative']}")
        logger.info(f"  😐 Neutral available: {stats['neutral_available']}")
        logger.info(f"  😐 Neutral sampled: {stats['neutral_sampled']}")
        logger.info(f"  📊 Total samples: {stats['total']}")
        logger.info(f"  📈 Before: {stats['ratio_before']} (imbalanced)")
        logger.info(f"  📈 After: {stats['ratio_after']} (balanced)")

        return all_indices, stats

    def get_stratified_splits(
        self,
        aspect: str,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get stratified train/val/test split

        Each split maintains the stratified (balanced) distribution

        Args:
            aspect: Aspect name
            test_size: Fraction for test set
            val_size: Fraction for validation set
            random_state: Random seed

        Returns:
            (train_indices, val_indices, test_indices)
        """
        np.random.seed(random_state)

        # Get stratified indices
        all_indices, stats = self.get_stratified_indices(aspect, random_state)

        n_total = len(all_indices)
        n_test = int(n_total * test_size)
        n_val = int(n_total * val_size)
        n_train = n_total - n_test - n_val

        # Split while maintaining stratification
        # (simple split - maintains ratio because all_indices is stratified)
        test_idx = all_indices[:n_test]
        val_idx = all_indices[n_test : n_test + n_val]
        train_idx = all_indices[n_test + n_val :]

        logger.info(f"\n  Split:")
        logger.info(f"    Train: {len(train_idx)} ({len(train_idx)/n_total*100:.1f}%)")
        logger.info(f"    Val:   {len(val_idx)} ({len(val_idx)/n_total*100:.1f}%)")
        logger.info(f"    Test:  {len(test_idx)} ({len(test_idx)/n_total*100:.1f}%)")

        return train_idx, val_idx, test_idx

    def get_balanced_dataframe(
        self, aspect: str, random_state: int = 42
    ) -> pd.DataFrame:
        """
        Get balanced dataframe for an aspect

        Args:
            aspect: Aspect name
            random_state: Random seed

        Returns:
            Balanced dataframe
        """
        indices, _ = self.get_stratified_indices(aspect, random_state)
        return self.df.iloc[indices].reset_index(drop=True)

    def create_balanced_dataset_file(
        self, output_dir: str = None, random_state: int = 42
    ) -> Dict[str, Path]:
        """
        Create balanced dataset files for each aspect

        Args:
            output_dir: Directory to save balanced datasets
            random_state: Random seed

        Returns:
            Dictionary mapping aspect to file path
        """
        if output_dir is None:
            output_dir = self.data_path.parent / "balanced"

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        file_paths = {}

        print("\n" + "=" * 70)
        print("CREATING BALANCED DATASETS FOR EACH ASPECT")
        print("=" * 70)

        for aspect in self.aspects:
            balanced_df = self.get_balanced_dataframe(aspect, random_state)

            file_path = output_dir / f"{aspect}_balanced.csv"
            balanced_df.to_csv(file_path, index=False)
            file_paths[aspect] = file_path

            logger.info(f"\n✅ Saved: {file_path}")

        return file_paths


def main():
    """Demonstrate stratified sampling"""

    print("\n" + "=" * 70)
    print("STRATIFIED ABSA DATA LOADER - DEMO")
    print("=" * 70)

    loader = StratifiedABSADataLoader()

    # Show stratification for first aspect
    print("\n" + "=" * 70)
    print("EXAMPLE: Stratification for 'Earnings' aspect")
    print("=" * 70)

    train_idx, val_idx, test_idx = loader.get_stratified_splits(
        "Earnings", test_size=0.15, val_size=0.15, random_state=42
    )

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
