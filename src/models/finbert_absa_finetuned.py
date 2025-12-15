"""
Fine-tuned FinBERT ABSA Classifier
Fine-tunes FinBERT on annotated ABSA dataset for better accuracy
"""

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

logger = logging.getLogger(__name__)


class ABSADataset(Dataset):
    """Dataset for aspect-based sentiment analysis"""

    def __init__(
        self,
        texts: List[str],
        aspects: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 512,
    ):
        """
        Args:
            texts: List of news texts
            aspects: List of aspect names
            labels: List of sentiment labels (-1, 0, 1)
            tokenizer: FinBERT tokenizer
            max_length: Max sequence length
        """
        self.texts = texts
        self.aspects = aspects
        self.labels = [self._convert_label(l) for l in labels]  # Convert to 0,1,2
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _convert_label(self, label: int) -> int:
        """Convert -1/0/1 to 0/1/2 for classification"""
        mapping = {-1: 0, 0: 1, 1: 2}  # negative=0, neutral=1, positive=2
        return mapping[label]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        aspect = self.aspects[idx]
        label = self.labels[idx]

        # Combine text with aspect as context
        input_text = f"Aspect: {aspect}. Text: {text}"

        # Tokenize
        encoding = self.tokenizer(
            input_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


class FinBERTABSAFineTuned:
    """
    Fine-tuned FinBERT for ABSA

    Trains separate model per aspect for best accuracy
    """

    def __init__(self, model_dir: Path = None):
        """
        Initialize fine-tuned FinBERT ABSA

        Args:
            model_dir: Directory to save/load models
        """
        # Import settings
        from config.settings import settings

        self.settings = settings  # Store as instance variable

        self.model_name = "ProsusAI/finbert"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if model_dir is None:
            self.model_dir = self.settings.MODELS_DIR / "finbert_absa"
        else:
            self.model_dir = Path(model_dir)

        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Store models per aspect
        self.models = {}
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

    def prepare_data(self, dataset_path: Path) -> Dict[str, Tuple]:
        """
        Prepare training data from annotated dataset

        Args:
            dataset_path: Path to absa_dataset.csv

        Returns:
            Dict of {aspect: (train_data, val_data)} tuples
        """
        logger.info(f"Loading dataset from {dataset_path}")

        df = pd.read_csv(dataset_path)

        aspect_data = {}

        for aspect in self.aspects:
            if aspect not in df.columns:
                logger.warning(f"Aspect {aspect} not in dataset, skipping")
                continue

            # Extract data for this aspect
            texts = df["text"].tolist()
            labels = df[aspect].tolist()
            aspects_list = [aspect] * len(texts)

            # Split train/val
            (
                texts_train,
                texts_val,
                labels_train,
                labels_val,
                aspects_train,
                aspects_val,
            ) = train_test_split(
                texts,
                labels,
                aspects_list,
                test_size=0.2,
                random_state=42,
                stratify=labels,
            )

            aspect_data[aspect] = {
                "train": (texts_train, aspects_train, labels_train),
                "val": (texts_val, aspects_val, labels_val),
            }

            logger.info(f"{aspect}: {len(texts_train)} train, {len(texts_val)} val")

        return aspect_data

    def train_aspect_model(
        self,
        aspect: str,
        train_data: Tuple,
        val_data: Tuple,
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
    ):
        """
        Train FinBERT model for specific aspect

        Args:
            aspect: Aspect name
            train_data: (texts, aspects, labels)
            val_data: (texts, aspects, labels)
            epochs: Number of epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        logger.info(f"Training model for {aspect}...")

        # Unpack data
        texts_train, aspects_train, labels_train = train_data
        texts_val, aspects_val, labels_val = val_data

        # Create datasets
        train_dataset = ABSADataset(
            texts_train, aspects_train, labels_train, self.tokenizer
        )
        val_dataset = ABSADataset(texts_val, aspects_val, labels_val, self.tokenizer)

        # Initialize model
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=3  # negative, neutral, positive
        )
        model.to(self.device)

        # Training arguments - using self.settings for paths
        training_args = TrainingArguments(
            output_dir=str(self.settings.CHECKPOINTS_DIR / aspect),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            logging_dir=str(self.settings.CHECKPOINTS_DIR / aspect / "logs"),
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2,
            report_to="none",
        )

        # Define metrics
        def compute_metrics(pred):
            labels = pred.label_ids
            preds = pred.predictions.argmax(-1)
            f1 = f1_score(labels, preds, average="weighted")
            return {"f1": f1}

        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
        )

        # Train
        logger.info(f"Starting training for {aspect}...")
        trainer.train()

        # Evaluate
        results = trainer.evaluate()
        logger.info(f"{aspect} - Validation F1: {results['eval_f1']:.3f}")

        # Save final model to MODELS_DIR
        model_path = self.model_dir / aspect
        trainer.save_model(str(model_path))
        self.tokenizer.save_pretrained(str(model_path))
        logger.info(f"Model saved to {model_path}")

        # Load into memory
        self.models[aspect] = model

        return results

    def train_all_aspects(
        self, dataset_path: Path, epochs: int = 3, batch_size: int = 8
    ) -> Dict[str, Dict]:
        """
        Train models for all aspects

        Args:
            dataset_path: Path to absa_dataset.csv
            epochs: Number of epochs per aspect
            batch_size: Batch size

        Returns:
            Dict of {aspect: metrics}
        """
        # Prepare data
        aspect_data = self.prepare_data(dataset_path)

        results = {}

        # Train each aspect
        for aspect in self.aspects:
            if aspect not in aspect_data:
                logger.warning(f"Skipping {aspect} - no data")
                continue

            try:
                train_data = aspect_data[aspect]["train"]
                val_data = aspect_data[aspect]["val"]

                metrics = self.train_aspect_model(
                    aspect, train_data, val_data, epochs, batch_size
                )

                results[aspect] = metrics

            except Exception as e:
                logger.error(f"Failed to train {aspect}: {str(e)}")
                results[aspect] = {"error": str(e)}

        # Save training summary
        summary_path = self.model_dir / "training_summary.json"
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Training summary saved to {summary_path}")

        return results

    def load_models(self):
        """Load all trained models"""
        logger.info("Loading fine-tuned models...")

        for aspect in self.aspects:
            model_path = self.model_dir / aspect

            if not model_path.exists():
                logger.warning(f"Model for {aspect} not found at {model_path}")
                continue

            try:
                model = AutoModelForSequenceClassification.from_pretrained(
                    str(model_path)
                )
                model.to(self.device)
                model.eval()

                self.models[aspect] = model
                logger.info(f"Loaded {aspect} model")

            except Exception as e:
                logger.error(f"Failed to load {aspect} model: {str(e)}")

        logger.info(f"Loaded {len(self.models)}/{len(self.aspects)} models")

    def predict_single(self, text: str) -> Dict[str, int]:
        """
        Predict sentiment for each aspect

        Args:
            text: News article text

        Returns:
            Dict mapping aspect names to sentiment (-1, 0, or 1)
        """
        if not self.models:
            logger.warning("No models loaded, loading now...")
            self.load_models()

        results = {}

        for aspect in self.aspects:
            if aspect not in self.models:
                results[aspect] = 0  # Neutral if model not available
                continue

            # Prepare input
            input_text = f"Aspect: {aspect}. Text: {text}"

            inputs = self.tokenizer(
                input_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )

            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Inference
            with torch.no_grad():
                outputs = self.models[aspect](**inputs)

            # Get prediction
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_class = probs.argmax().item()
            confidence = probs[0, pred_class].item()

            # Convert back to -1/0/1
            label_mapping = {0: -1, 1: 0, 2: 1}  # reverse of training mapping

            # Use confidence threshold
            if confidence < 0.6:
                results[aspect] = 0
            else:
                results[aspect] = label_mapping[pred_class]

        return results

    def predict(self, texts: List[str]) -> Dict[str, List[int]]:
        """
        Predict sentiments for multiple texts (batch)
        Compatible with evaluation scripts

        Args:
            texts: List of text strings

        Returns:
            Dict of {aspect: [predictions]}
        """
        results = {aspect: [] for aspect in self.aspects}

        for text in texts:
            predictions = self.predict_single(text)
            for aspect, score in predictions.items():
                results[aspect].append(score)

        return results


def main():
    """Train and test fine-tuned FinBERT ABSA"""
    print("=" * 70)
    print("FINE-TUNED FINBERT ABSA")
    print("=" * 70)

    from config.settings import settings

    dataset_path = settings.PROCESSED_DATA_DIR / "absa_dataset.csv"

    if not dataset_path.exists():
        print(f"\n❌ Dataset not found: {dataset_path}")
        print("Please run: python scripts/annotate_dataset.py")
        return

    print(f"\n📊 Dataset: {dataset_path}")

    # Initialize
    classifier = FinBERTABSAFineTuned()

    # Option 1: Train all models
    train = input("\n🤔 Train models? (This requires GPU and takes 1-2 hours) [y/N]: ")

    if train.lower() == "y":
        print("\n🚀 Starting training...")
        results = classifier.train_all_aspects(dataset_path, epochs=3, batch_size=8)

        print("\n📊 Training Results:")
        for aspect, metrics in results.items():
            if "error" in metrics:
                print(f"  ❌ {aspect}: {metrics['error']}")
            else:
                print(f"  ✅ {aspect}: F1 = {metrics.get('eval_f1', 'N/A'):.3f}")

    # Option 2: Load existing models and test
    else:
        print("\n📦 Loading existing models...")
        classifier.load_models()

        if not classifier.models:
            print("❌ No models found. Please train first.")
            return

        # Test
        print("\n🧪 Testing predictions...")

        test_text = "Apple reports strong quarterly earnings with revenue up 15%, but faces regulatory scrutiny over app store policies."

        results = classifier.predict_single(test_text)

        print(f"\nTest text: {test_text[:100]}...")
        print("\n📊 Predictions:")

        for aspect, score in results.items():
            if score != 0:
                emoji = "📈" if score > 0 else "📉"
                sentiment = "Positive" if score > 0 else "Negative"
                print(f"  {emoji} {aspect}: {sentiment} ({score:+d})")

    print("\n" + "=" * 70)
    print("✅ COMPLETE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
