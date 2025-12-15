"""
Model 4: Word Embeddings + Neural Network (PyTorch)
Dense word embeddings with PyTorch neural network + training visualization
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
import matplotlib.pyplot as plt
import seaborn as sns

# PyTorch imports
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score

from src.models.embedding_utils import WordEmbeddings, EmbeddingCache

logger = logging.getLogger(__name__)

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)


class ABSADataset(Dataset):
    """PyTorch Dataset for ABSA"""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        Args:
            features: Embedding features (n_samples, embedding_dim)
            labels: Labels converted to 0/1/2 (n_samples,)
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class ABSANetwork(nn.Module):
    """Neural Network for ABSA classification"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 256,
        hidden_dim2: int = 128,
        dropout: float = 0.3,
        num_classes: int = 3,
    ):
        """
        Args:
            input_dim: Input dimension (embedding dimension)
            hidden_dim1: First hidden layer size
            hidden_dim2: Second hidden layer size
            dropout: Dropout rate
            num_classes: Output classes (3 for neg/neu/pos)
        """
        super(ABSANetwork, self).__init__()

        self.network = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden_dim1),
            # Layer 2
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden_dim2),
            # Output
            nn.Linear(hidden_dim2, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class EmbeddingNNClassifierPyTorch:
    """
    ABSA classifier using word embeddings + PyTorch neural network

    Features: Dense word embeddings (100d)
    Architecture: Input Dense(256, ReLU) , Dropout(0.3) , BatchNorm
                   Dense(128, ReLU) , Dropout(0.3) , BatchNorm
                   Dense(3, Softmax)
    """

    def __init__(
        self,
        aspects: List[str],
        embedding_model: str = "glove-wiki-gigaword-100",
        aggregation: str = "mean",
        device: str = None,
    ):
        """
        Initialize classifier

        Args:
            aspects: List of aspect names
            embedding_model: Pre-trained embedding model name
            aggregation: How to aggregate word vectors ('mean', 'max', 'sum')
            device: 'cuda' or 'cpu' (auto-detect if None)
        """
        self.aspects = aspects
        self.embedding_model = embedding_model
        self.aggregation = aggregation

        # Initialize embeddings
        logger.info(f"Loading embeddings: {embedding_model}")
        self.embeddings = WordEmbeddings(embedding_model)
        self.cache = EmbeddingCache(self.embeddings)
        self.embedding_dim = self.embeddings.embedding_dim

        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # One model per aspect
        self.models: Dict[str, ABSANetwork] = {}
        self.training_history: Dict[str, Dict] = {}

        logger.info(f"Initialized PyTorch NN Classifier for {len(aspects)} aspects")

    def extract_features(self, texts: List[str]) -> np.ndarray:
        """Extract embedding features from texts"""
        return self.cache.get_batch_vectors(texts, method=self.aggregation)

    def train_aspect(
        self,
        aspect: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001,
        patience: int = 10,
        verbose: bool = True,
    ):
        """
        Train model for single aspect

        Args:
            aspect: Aspect name
            X_train: Training features
            y_train: Training labels (converted to 0/1/2)
            X_val: Validation features
            y_val: Validation labels (converted to 0/1/2)
            epochs: Maximum epochs
            batch_size: Batch size
            lr: Learning rate
            patience: Early stopping patience
            verbose: Print progress

        Returns:
            Training history dict
        """
        # Create datasets
        train_dataset = ABSADataset(X_train, y_train)
        val_dataset = ABSADataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Initialize model
        model = ABSANetwork(input_dim=self.embedding_dim).to(self.device)

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )

        # Training history
        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "learning_rates": [],
        }

        best_val_loss = float("inf")
        patience_counter = 0
        best_model_state = None

        # Training loop
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for features, labels in train_loader:
                features, labels = features.to(self.device), labels.to(self.device)

                # Forward pass
                optimizer.zero_grad()
                outputs = model(features)
                loss = criterion(outputs, labels)

                # Backward pass
                loss.backward()
                optimizer.step()

                # Statistics
                train_loss += loss.item() * features.size(0)
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

            train_loss = train_loss / len(train_dataset)
            train_acc = train_correct / train_total

            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for features, labels in val_loader:
                    features, labels = features.to(self.device), labels.to(self.device)

                    outputs = model(features)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item() * features.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

            val_loss = val_loss / len(val_dataset)
            val_acc = val_correct / val_total

            # Update scheduler
            scheduler.step(val_loss)

            # Record history
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["learning_rates"].append(optimizer.param_groups[0]["lr"])

            # Print progress
            if verbose and (epoch + 1) % 5 == 0:
                logger.info(
                    f"  Epoch {epoch+1}/{epochs} - "
                    f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                    f"Train Acc: {train_acc:.3f}, Val Acc: {val_acc:.3f}"
                )

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1

                if patience_counter >= patience:
                    if verbose:
                        logger.info(f"  Early stopping at epoch {epoch+1}")
                    break

        # Restore best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        self.models[aspect] = model
        self.training_history[aspect] = history

        return history

    def train(
        self,
        X_train: pd.Series,
        y_train: pd.DataFrame,
        X_val: pd.Series,
        y_val: pd.DataFrame,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001,
        plot: bool = True,
    ):
        """
        Train models for all aspects

        Args:
            X_train: Training texts
            y_train: Training labels
            X_val: Validation texts
            y_val: Validation labels
            epochs: Maximum epochs
            batch_size: Batch size
            lr: Learning rate
            plot: Whether to plot training curves
        """
        logger.info("Training Model 4: Embeddings + Neural Network (PyTorch)")

        # Extract features once
        logger.info("Extracting embedding features...")
        X_train_features = self.extract_features(X_train.tolist())
        X_val_features = self.extract_features(X_val.tolist())
        logger.info(f"Train feature shape: {X_train_features.shape}")
        logger.info(f"Val feature shape: {X_val_features.shape}")

        # Train each aspect
        for aspect in self.aspects:
            logger.info(f"\nTraining {aspect}...")

            y_train_aspect = y_train[aspect].values
            y_val_aspect = y_val[aspect].values

            # Convert -1/0/1 to 0/1/2
            y_train_conv = y_train_aspect + 1
            y_val_conv = y_val_aspect + 1

            # Train
            history = self.train_aspect(
                aspect=aspect,
                X_train=X_train_features,
                y_train=y_train_conv,
                X_val=X_val_features,
                y_val=y_val_conv,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                verbose=True,
            )

            final_epoch = len(history["train_loss"])
            best_val_acc = max(history["val_acc"])
            logger.info(
                f"  Completed: {final_epoch} epochs, Best val acc: {best_val_acc:.3f}"
            )

        # Plot training curves
        if plot:
            self.plot_training_curves()

        logger.info("\nTraining complete!")

    def plot_training_curves(self, save_path: Path = None):
        """
        Plot training and validation loss/accuracy curves

        Args:
            save_path: Path to save plot (if None, displays only)
        """
        n_aspects = len(self.aspects)

        # Create figure with subplots
        fig, axes = plt.subplots(n_aspects, 2, figsize=(15, 4 * n_aspects))

        if n_aspects == 1:
            axes = axes.reshape(1, -1)

        for i, aspect in enumerate(self.aspects):
            history = self.training_history[aspect]
            epochs = range(1, len(history["train_loss"]) + 1)

            # Loss plot
            axes[i, 0].plot(
                epochs, history["train_loss"], "b-", label="Training Loss", linewidth=2
            )
            axes[i, 0].plot(
                epochs, history["val_loss"], "r-", label="Validation Loss", linewidth=2
            )
            axes[i, 0].set_xlabel("Epoch", fontsize=12)
            axes[i, 0].set_ylabel("Loss", fontsize=12)
            axes[i, 0].set_title(f"{aspect} - Loss", fontsize=14, fontweight="bold")
            axes[i, 0].legend(fontsize=10)
            axes[i, 0].grid(True, alpha=0.3)

            # Accuracy plot
            axes[i, 1].plot(
                epochs,
                history["train_acc"],
                "b-",
                label="Training Accuracy",
                linewidth=2,
            )
            axes[i, 1].plot(
                epochs,
                history["val_acc"],
                "r-",
                label="Validation Accuracy",
                linewidth=2,
            )
            axes[i, 1].set_xlabel("Epoch", fontsize=12)
            axes[i, 1].set_ylabel("Accuracy", fontsize=12)
            axes[i, 1].set_title(f"{aspect} - Accuracy", fontsize=14, fontweight="bold")
            axes[i, 1].legend(fontsize=10)
            axes[i, 1].grid(True, alpha=0.3)
            axes[i, 1].set_ylim([0, 1])

        plt.tight_layout()

        # Save if path provided
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            logger.info(f"Training curves saved to: {save_path}")

        # plt.show()

    def predict_single(self, text: str) -> Dict[str, int]:
        """Predict sentiment for single text"""
        features = self.cache.get_vector(text, method=self.aggregation)
        features = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        results = {}
        for aspect, model in self.models.items():
            model.eval()
            with torch.no_grad():
                outputs = model(features)
                _, predicted = torch.max(outputs, 1)
                results[aspect] = int(predicted.item() - 1)

        return results

    def predict(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """Predict sentiments for multiple texts"""
        X_features = self.extract_features(texts)
        X_tensor = torch.FloatTensor(X_features).to(self.device)

        results = {}
        for aspect, model in self.models.items():
            model.eval()
            with torch.no_grad():
                outputs = model(X_tensor)
                _, predicted = torch.max(outputs, 1)
                results[aspect] = predicted.cpu().numpy() - 1

        return results

    def evaluate(self, X_test: pd.Series, y_test: pd.DataFrame) -> Dict[str, Dict]:
        """Evaluate on test set"""
        logger.info("Evaluating Model 4...")

        predictions = self.predict(X_test.tolist())

        results = {}
        for aspect in self.aspects:
            y_true = y_test[aspect].values
            y_pred = predictions[aspect]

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
            model_path = path / f"{aspect}_model.pth"
            torch.save(model.state_dict(), model_path)

        # Save metadata
        metadata = {
            "aspects": self.aspects,
            "embedding_model": self.embedding_model,
            "aggregation": self.aggregation,
            "embedding_dim": self.embedding_dim,
            "training_history": self.training_history,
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
        self.embedding_dim = metadata["embedding_dim"]
        self.training_history = metadata.get("training_history", {})

        # Load models
        self.models = {}
        for aspect in self.aspects:
            model_path = path / f"{aspect}_model.pth"
            model = ABSANetwork(input_dim=self.embedding_dim).to(self.device)
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            self.models[aspect] = model

        logger.info(f"Model loaded from {path}")


def main():
    """Test Model 4 with PyTorch"""

    print("\n" + "=" * 70)
    print("MODEL 4: EMBEDDINGS + NEURAL NETWORK (PYTORCH)")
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
    print(f"\nInitializing PyTorch classifier...")
    classifier = EmbeddingNNClassifierPyTorch(
        aspects=aspects, embedding_model="glove-wiki-gigaword-100", aggregation="mean"
    )

    # Train
    print(f"\nTraining (with early stopping)...")
    import time

    start = time.time()

    classifier.train(
        train["text"],
        train[aspects],
        val["text"],
        val[aspects],
        epochs=50,
        batch_size=32,
        lr=0.001,
        plot=True,  # Show training plots
    )

    train_time = time.time() - start
    print(f"\n Training time: {train_time:.1f}s ({train_time/60:.1f} min)")

    # Evaluate on test
    print(f"\n Test Results:")
    test_results = classifier.evaluate(test["text"], test[aspects])

    # Save model to stratified location
    model_dir = settings.MODELS_DIR / "model4_embed_nn_stratified"
    print(f"\n💾 Saving model to {model_dir}")
    classifier.save(model_dir)

    # Save training plots
    plot_path = settings.RESULTS_DIR / "model4_training_curves.png"
    print(f" Saving training curves to {plot_path}")
    classifier.plot_training_curves(save_path=plot_path)

    # Test single prediction
    print(f"\n Testing single prediction:")
    test_text = "Apple reports strong earnings growth with revenue up 15%"
    pred = classifier.predict_single(test_text)

    print(f"   Text: {test_text[:60]}...")
    print(f"   Predictions:")
    for aspect, score in pred.items():
        if score != 0:
            emoji = "" if score > 0 else ""
            sentiment = "Positive" if score > 0 else "Negative"
            print(f"      {emoji} {aspect}: {sentiment}")

    print("\n" + "=" * 70)
    print(" MODEL 4 COMPLETE")
    print("=" * 70)
    print(f"\nResults Summary:")
    print(f"   Test F1:       {test_results['overall']['macro_f1']:.3f}")
    print(f"   Training time: {train_time:.1f}s")
    print(f"   Plots saved:   {plot_path}")
    print()


if __name__ == "__main__":
    main()
