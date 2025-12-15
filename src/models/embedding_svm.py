"""
Model 3: Word Embeddings + SVM
Dense word embeddings with SVM classifier (RBF kernel)
"""

import sys
from pathlib import Path

# Add project root
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd
from typing import List, Dict
import pickle
import logging
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, f1_score

from src.models.embedding_utils import WordEmbeddings, EmbeddingCache

logger = logging.getLogger(__name__)


class EmbeddingSVMClassifier:
    """
    ABSA classifier using word embeddings + SVM

    Features: Dense word embeddings (100d)
    Algorithm: SVM with RBF kernel
    """

    def __init__(
        self,
        aspects: List[str],
        embedding_model: str = "glove-wiki-gigaword-100",
        aggregation: str = "mean",
    ):
        """
        Initialize classifier

        Args:
            aspects: List of aspect names
            embedding_model: Pre-trained embedding model name
            aggregation: How to aggregate word vectors ('mean', 'max', 'sum')
        """
        self.aspects = aspects
        self.embedding_model = embedding_model
        self.aggregation = aggregation

        # Initialize embeddings
        logger.info(f"Loading embeddings: {embedding_model}")
        self.embeddings = WordEmbeddings(embedding_model)
        self.cache = EmbeddingCache(self.embeddings)

        # One classifier per aspect
        self.models: Dict[str, SVC] = {}
        self.best_params: Dict[str, Dict] = {}

        logger.info(f"Initialized EmbeddingSVMClassifier for {len(aspects)} aspects")

    def extract_features(self, texts: List[str]) -> np.ndarray:
        """
        Extract embedding features from texts

        Args:
            texts: List of text strings

        Returns:
            Array of shape (n_samples, embedding_dim)
        """
        return self.cache.get_batch_vectors(texts, method=self.aggregation)

    def train(
        self,
        X_train: pd.Series,
        y_train: pd.DataFrame,
        X_val: pd.Series,
        y_val: pd.DataFrame,
        tune_hyperparams: bool = True,
    ):
        """
        Train SVM classifiers for all aspects with hyperparameter tuning

        Args:
            X_train: Training texts
            y_train: Training labels
            X_val: Validation texts (for hyperparameter tuning)
            y_val: Validation labels
            tune_hyperparams: Whether to tune hyperparameters (slow)
        """
        logger.info("Training Model 3: Embeddings + SVM")

        # Extract features
        logger.info("Extracting embedding features...")
        X_train_features = self.extract_features(X_train.tolist())
        X_val_features = self.extract_features(X_val.tolist())
        logger.info(f"Train feature shape: {X_train_features.shape}")
        logger.info(f"Val feature shape: {X_val_features.shape}")

        # Combine train + val for grid search
        X_combined = np.vstack([X_train_features, X_val_features])

        # Train one model per aspect
        for aspect in self.aspects:
            logger.info(f"Training {aspect}...")

            y_train_aspect = y_train[aspect].values
            y_val_aspect = y_val[aspect].values
            y_combined = np.concatenate([y_train_aspect, y_val_aspect])

            # Convert -1/0/1 to 0/1/2
            y_combined_conv = y_combined + 1

            if tune_hyperparams:
                # Grid search for best hyperparameters
                param_grid = {
                    "C": [0.1, 1.0, 10.0],
                    "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
                }

                svm = SVC(kernel="rbf", class_weight="balanced", random_state=42)

                grid = GridSearchCV(
                    svm, param_grid, cv=3, scoring="f1_weighted", n_jobs=1, verbose=0
                )

                logger.info(
                    f"  Running grid search ({len(param_grid['C']) * len(param_grid['gamma'])} combinations)..."
                )
                grid.fit(X_combined, y_combined_conv)

                self.models[aspect] = grid.best_estimator_
                self.best_params[aspect] = grid.best_params_

                logger.info(
                    f"  Best params: C={grid.best_params_['C']}, gamma={grid.best_params_['gamma']}"
                )
                logger.info(f"  Best CV F1: {grid.best_score_:.3f}")

            else:
                # Use default parameters
                svm = SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=42,
                )

                svm.fit(X_combined, y_combined_conv)
                self.models[aspect] = svm

                logger.info(f"  Trained with default params")

            # Report training accuracy
            train_pred = self.models[aspect].predict(X_train_features)
            train_acc = (train_pred == (y_train_aspect + 1)).mean()
            logger.info(f"  Train accuracy: {train_acc:.3f}")

        logger.info("Training complete!")

    def predict_single(self, text: str) -> Dict[str, int]:
        """
        Predict sentiment for single text

        Args:
            text: Input text

        Returns:
            Dict mapping aspect to sentiment (-1, 0, 1)
        """
        # Extract features
        features = self.cache.get_vector(text, method=self.aggregation).reshape(1, -1)

        results = {}
        for aspect, model in self.models.items():
            pred = model.predict(features)[0]
            # Convert back: 0→-1, 1→0, 2→1
            results[aspect] = int(pred - 1)

        return results

    def predict(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """
        Predict sentiments for multiple texts

        Args:
            texts: List of texts

        Returns:
            Dict mapping aspect to predictions array
        """
        # Extract features
        X_features = self.extract_features(texts)

        results = {}
        for aspect, model in self.models.items():
            preds = model.predict(X_features)
            # Convert back: 0→-1, 1→0, 2→1
            results[aspect] = preds - 1

        return results

    def evaluate(self, X_test: pd.Series, y_test: pd.DataFrame) -> Dict[str, Dict]:
        """
        Evaluate on test set

        Args:
            X_test: Test texts
            y_test: Test labels

        Returns:
            Dict with metrics per aspect
        """
        logger.info("Evaluating Model 3...")

        predictions = self.predict(X_test.tolist())

        results = {}
        for aspect in self.aspects:
            y_true = y_test[aspect].values
            y_pred = predictions[aspect]

            # Calculate metrics
            f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

            results[aspect] = {
                "f1": f1,
                "report": classification_report(y_true, y_pred, zero_division=0),
            }

            logger.info(f"  {aspect}: F1 = {f1:.3f}")

        # Overall F1
        all_f1 = [results[aspect]["f1"] for aspect in self.aspects]
        results["overall"] = {"macro_f1": np.mean(all_f1)}

        logger.info(f"  Overall Macro F1: {results['overall']['macro_f1']:.3f}")

        return results

    def save(self, path: Path):
        """Save model"""
        path.mkdir(parents=True, exist_ok=True)

        # Save models
        for aspect, model in self.models.items():
            model_path = path / f"{aspect}_model.pkl"
            with open(model_path, "wb") as f:
                pickle.dump(model, f)

        # Save metadata
        metadata = {
            "aspects": self.aspects,
            "embedding_model": self.embedding_model,
            "aggregation": self.aggregation,
            "embedding_dim": self.embeddings.embedding_dim,
            "best_params": self.best_params,
        }

        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump(metadata, f)

        logger.info(f"Model saved to {path}")

    def load(self, path: Path):
        """Load model"""
        # Load metadata
        with open(path / "metadata.pkl", "rb") as f:
            metadata = pickle.load(f)

        self.aspects = metadata["aspects"]
        self.embedding_model = metadata["embedding_model"]
        self.aggregation = metadata["aggregation"]
        self.best_params = metadata.get("best_params", {})

        # Load models
        self.models = {}
        for aspect in self.aspects:
            model_path = path / f"{aspect}_model.pkl"
            with open(model_path, "rb") as f:
                self.models[aspect] = pickle.load(f)

        logger.info(f"Model loaded from {path}")


def main():
    """Test Model 3"""

    print("\n" + "=" * 70)
    print("MODEL 3: EMBEDDINGS + SVM")
    print("=" * 70)

    from config.settings import settings

    # Load stratified splits
    splits_dir = settings.PROCESSED_DATA_DIR / "splits_stratified"

    if not splits_dir.exists():
        print(f"\n❌ Stratified splits not found: {splits_dir}")
        print("   Run: python scripts/train_all_models_stratified.py")
        return

    print(f"\n📊 Loading stratified data from {splits_dir}")

    train = pd.read_csv(splits_dir / "train.csv")
    val = pd.read_csv(splits_dir / "val.csv")
    test = pd.read_csv(splits_dir / "test.csv")

    # Identify aspects
    aspects = [col for col in train.columns if col not in ["date", "ticker", "text"]]

    print(f"   Train: {len(train)} samples (stratified)")
    print(f"   Val:   {len(val)} samples (stratified)")
    print(f"   Test:  {len(test)} samples (stratified)")
    print(f"   Aspects: {len(aspects)}")

    # Initialize classifier
    print(f"\n🤖 Initializing classifier...")
    classifier = EmbeddingSVMClassifier(
        aspects=aspects, embedding_model="glove-wiki-gigaword-100", aggregation="mean"
    )

    # Ask about hyperparameter tuning
    tune = input("\n🤔 Tune hyperparameters? (slow, ~15 min) [y/N]: ")
    tune_hyperparams = tune.lower() == "y"

    # Train
    print(f"\n🎯 Training...")
    import time

    start = time.time()

    classifier.train(
        train["text"],
        train[aspects],
        val["text"],
        val[aspects],
        tune_hyperparams=tune_hyperparams,
    )

    train_time = time.time() - start
    print(f"\n⏱️  Training time: {train_time:.1f}s ({train_time/60:.1f} min)")

    # Evaluate on validation
    print(f"\n📊 Validation Results:")
    val_results = classifier.evaluate(val["text"], val[aspects])

    # Evaluate on test
    print(f"\n📊 Test Results:")
    test_results = classifier.evaluate(test["text"], test[aspects])

    # Save model to stratified location
    model_dir = settings.MODELS_DIR / "model3_embed_svm_stratified"
    print(f"\n💾 Saving model to {model_dir}")
    classifier.save(model_dir)

    # Test single prediction
    print(f"\n🧪 Testing single prediction:")
    test_text = "Apple reports strong earnings growth with revenue up 15%"
    pred = classifier.predict_single(test_text)

    print(f"   Text: {test_text[:60]}...")
    print(f"   Predictions:")
    for aspect, score in pred.items():
        if score != 0:
            emoji = "📈" if score > 0 else "📉"
            sentiment = "Positive" if score > 0 else "Negative"
            print(f"      {emoji} {aspect}: {sentiment}")

    print("\n" + "=" * 70)
    print("✅ MODEL 3 COMPLETE")
    print("=" * 70)
    print(f"\nResults Summary:")
    print(f"   Validation F1: {val_results['overall']['macro_f1']:.3f}")
    print(f"   Test F1:       {test_results['overall']['macro_f1']:.3f}")
    print(f"   Training time: {train_time:.1f}s")
    print()


if __name__ == "__main__":
    main()
