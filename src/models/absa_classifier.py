"""
ABSA Classifier
Multi-label sentiment classifier for aspect-based sentiment analysis
"""

import logging
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


class ABSAClassifier:
    """Aspect-Based Sentiment Analysis classifier"""

    def __init__(self, aspects: List[str], model_type: str = "logistic"):
        """
        Initialize ABSA classifier

        Args:
            aspects: List of aspect names
            model_type: 'logistic' or 'svm'
        """
        self.aspects = aspects
        self.model_type = model_type
        self.vectorizer = None
        self.models = {}

        logger.info(f"Initialized ABSA classifier for {len(aspects)} aspects")

    def _create_model(self):
        """Create a classifier model"""
        if self.model_type == "logistic":
            return LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            )
        elif self.model_type == "svm":
            return LinearSVC(max_iter=1000, class_weight="balanced", random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(
        self,
        texts: List[str],
        labels: pd.DataFrame,
        test_size: float = 0.2,
        max_features: int = 5000,
        random_state: int = 42,
    ) -> Dict:
        """
        Train ABSA classifiers

        Args:
            texts: List of text documents
            labels: DataFrame with aspect columns (-1, 0, 1)
            test_size: Test split ratio
            max_features: Max TF-IDF features
            random_state: Random seed

        Returns:
            Dictionary of training results per aspect
        """
        logger.info(f"Training ABSA classifier with {len(texts)} samples")

        # Fit vectorizer
        logger.info("Fitting TF-IDF vectorizer...")
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=1,
            stop_words="english",
        )

        X = self.vectorizer.fit_transform(texts)

        results = {}
        aspects = labels.columns

        # Train model for each aspect
        for aspect in aspects:
            logger.info(f"\nTraining model for aspect: {aspect}")

            # Get labels for this aspect
            y = labels[aspect].values

            # Check if we have at least 2 classes in total
            unique_classes = np.unique(y)
            if len(unique_classes) < 2:
                logger.warning(
                    f"⚠️  Skipping {aspect}: only {len(unique_classes)} class present"
                )
                continue

            # Split data with error handling
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )

                # Check if train set has at least 2 classes
                train_classes = np.unique(y_train)
                if len(train_classes) < 2:
                    logger.warning(
                        f"⚠️  Skipping {aspect}: train set has only 1 class ({train_classes[0]}). Try smaller test_size (e.g., 0.1)."
                    )
                    continue

                # Check if test set has at least 1 sample
                if len(y_test) == 0:
                    logger.warning(
                        f"⚠️  Skipping {aspect}: test set is empty. Try larger dataset."
                    )
                    continue

            except ValueError as e:
                logger.warning(f"⚠️  Skipping {aspect}: split failed - {str(e)}")
                continue

            # Train model
            model = self._create_model()
            try:
                model.fit(X_train, y_train)
            except ValueError as e:
                logger.warning(f"⚠️  Skipping {aspect}: training failed - {str(e)}")
                continue

            # Evaluate
            try:
                y_pred = model.predict(X_test)

                # Calculate metrics
                f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
                f1_weighted = f1_score(
                    y_test, y_pred, average="weighted", zero_division=0
                )
                precision = precision_score(
                    y_test, y_pred, average="weighted", zero_division=0
                )
                recall = recall_score(
                    y_test, y_pred, average="weighted", zero_division=0
                )

                # Store model and results
                self.models[aspect] = model
                results[aspect] = {
                    "f1_macro": f1_macro,
                    "f1_weighted": f1_weighted,
                    "precision": precision,
                    "recall": recall,
                }

                logger.info(f"  F1 (macro): {f1_macro:.3f}")
                logger.info(f"  F1 (weighted): {f1_weighted:.3f}")
                logger.info(f"  Precision: {precision:.3f}")
                logger.info(f"  Recall: {recall:.3f}")

                # Classification report (suppress warnings)
                logger.info(f"\nClassification Report for {aspect}:")
                report = classification_report(y_test, y_pred, zero_division=0)
                logger.info(f"\n{report}")

            except Exception as e:
                logger.warning(f"⚠️  Evaluation failed for {aspect}: {str(e)}")
                # Still save the model even if evaluation fails
                self.models[aspect] = model
                results[aspect] = {
                    "f1_macro": 0.0,
                    "f1_weighted": 0.0,
                    "precision": 0.0,
                    "recall": 0.0,
                    "error": str(e),
                }

        logger.info(
            f"\n✅ Training complete! Trained {len(self.models)}/{len(aspects)} models"
        )

        return results

    def predict(self, texts: List[str]) -> pd.DataFrame:
        """
        Predict sentiments for multiple texts

        Args:
            texts: List of text documents

        Returns:
            DataFrame with aspect sentiment predictions
        """
        if not self.models or not self.vectorizer:
            raise ValueError("Model not trained. Call train() first.")

        X = self.vectorizer.transform(texts)

        predictions = {}
        for aspect, model in self.models.items():
            predictions[aspect] = model.predict(X)

        return pd.DataFrame(predictions)

    def predict_single(self, text: str) -> Dict[str, int]:
        """
        Predict sentiment for a single text

        Args:
            text: Input text

        Returns:
            Dictionary of {aspect: sentiment}
        """
        if not self.models or not self.vectorizer:
            logger.warning("Model not trained, returning neutral sentiments")
            return {aspect: 0 for aspect in self.aspects}

        X = self.vectorizer.transform([text])

        predictions = {}
        for aspect, model in self.models.items():
            predictions[aspect] = int(model.predict(X)[0])

        # Fill in missing aspects with neutral
        for aspect in self.aspects:
            if aspect not in predictions:
                predictions[aspect] = 0

        return predictions

    def save(self, model_dir: Path, vectorizer_dir: Path):
        """
        Save trained models

        Args:
            model_dir: Directory to save aspect models
            vectorizer_dir: Directory to save vectorizer
        """
        model_dir = Path(model_dir)
        vectorizer_dir = Path(vectorizer_dir)

        model_dir.mkdir(parents=True, exist_ok=True)
        vectorizer_dir.mkdir(parents=True, exist_ok=True)

        # Save models
        for aspect, model in self.models.items():
            model_path = model_dir / f"{aspect}_model.pkl"
            joblib.dump(model, model_path)

        # Save vectorizer
        vectorizer_path = vectorizer_dir / "tfidf_vectorizer.pkl"
        joblib.dump(self.vectorizer, vectorizer_path)

        # Save metadata
        metadata = {
            "aspects": self.aspects,
            "model_type": self.model_type,
            "trained_aspects": list(self.models.keys()),
        }
        metadata_path = model_dir / "metadata.pkl"
        joblib.dump(metadata, metadata_path)

        logger.info(f"✅ Saved {len(self.models)} models to {model_dir}")
        logger.info(f"✅ Saved vectorizer to {vectorizer_dir}")

    def load(self, model_dir: Path, vectorizer_dir: Path):
        """
        Load trained models

        Args:
            model_dir: Directory containing aspect models
            vectorizer_dir: Directory containing vectorizer
        """
        model_dir = Path(model_dir)
        vectorizer_dir = Path(vectorizer_dir)

        # Load metadata
        metadata_path = model_dir / "metadata.pkl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")

        metadata = joblib.load(metadata_path)
        self.aspects = metadata["aspects"]
        self.model_type = metadata["model_type"]

        # Load vectorizer
        vectorizer_path = vectorizer_dir / "tfidf_vectorizer.pkl"
        if not vectorizer_path.exists():
            raise FileNotFoundError(f"Vectorizer not found: {vectorizer_path}")

        self.vectorizer = joblib.load(vectorizer_path)

        # Load models
        self.models = {}
        trained_aspects = metadata.get("trained_aspects", self.aspects)

        for aspect in trained_aspects:
            model_path = model_dir / f"{aspect}_model.pkl"
            if model_path.exists():
                self.models[aspect] = joblib.load(model_path)
            else:
                logger.warning(f"Model not found for aspect: {aspect}")

        logger.info(f"✅ Loaded {len(self.models)} models from {model_dir}")


def main():
    """Demo - requires real dataset"""
    print("=" * 60)
    print("ABSA CLASSIFIER")
    print("=" * 60)
    print("\nThis is a library module.")
    print("Use scripts/train_absa_models.py to train models.")
    print("=" * 60)


if __name__ == "__main__":
    main()
