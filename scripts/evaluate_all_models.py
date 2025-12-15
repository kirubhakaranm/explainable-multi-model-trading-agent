"""
Evaluate All Models on Test Set
Complete evaluation with comprehensive metrics
"""

import torch
import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
import json
import time
from config.settings import settings


def evaluate_model(model, X_test, y_test, aspects, model_name):
    """
    Evaluate single model on test set

    Args:
        model: Trained model with predict() method
        X_test: Test texts
        y_test: Test labels
        aspects: List of aspect names
        model_name: Name for display

    Returns:
        Dictionary with evaluation results
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING: {model_name}")
    print(f"{'='*70}")

    # Time inference
    start_time = time.time()
    predictions = model.predict(X_test.tolist())
    inference_time = time.time() - start_time

    results = {
        "model": model_name,
        "inference_time": inference_time,
        "inference_per_sample": inference_time / len(X_test),
        "aspects": {},
    }

    # Per-aspect metrics
    all_y_true = []
    all_y_pred = []

    for aspect in aspects:
        y_true = y_test[aspect].values
        y_pred = predictions[aspect]

        # Store for overall metrics
        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

        # Calculate metrics
        f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[-1, 0, 1])

        # Per-class F1
        f1_per_class = f1_score(
            y_true, y_pred, average=None, labels=[-1, 0, 1], zero_division=0
        )

        results["aspects"][aspect] = {
            "f1_weighted": float(f1_weighted),
            "f1_macro": float(f1_macro),
            "precision": float(precision),
            "recall": float(recall),
            "f1_negative": float(f1_per_class[0]),
            "f1_neutral": float(f1_per_class[1]),
            "f1_positive": float(f1_per_class[2]),
            "confusion_matrix": cm.tolist(),
            "support": len(y_true),
        }

        print(
            f"   {aspect:20s}: F1={f1_weighted:.3f}, P={precision:.3f}, R={recall:.3f}"
        )

    # Overall metrics
    overall_f1_weighted = f1_score(
        all_y_true, all_y_pred, average="weighted", zero_division=0
    )
    overall_f1_macro = f1_score(
        all_y_true, all_y_pred, average="macro", zero_division=0
    )

    # Per-aspect F1 statistics
    aspect_f1s = [results["aspects"][a]["f1_weighted"] for a in aspects]

    results["overall"] = {
        "f1_weighted": float(overall_f1_weighted),
        "f1_macro": float(overall_f1_macro),
        "aspect_f1_mean": float(np.mean(aspect_f1s)),
        "aspect_f1_std": float(np.std(aspect_f1s)),
        "aspect_f1_min": float(np.min(aspect_f1s)),
        "aspect_f1_max": float(np.max(aspect_f1s)),
    }

    print(f"\n   Overall Metrics:")
    print(f"      F1 (weighted): {overall_f1_weighted:.3f}")
    print(f"      F1 (macro):    {overall_f1_macro:.3f}")
    print(
        f"      Aspect F1:     {results['overall']['aspect_f1_mean']:.3f} ± {results['overall']['aspect_f1_std']:.3f}"
    )
    print(
        f"      Inference:     {inference_time:.2f}s ({results['inference_per_sample']*1000:.1f}ms/sample)"
    )

    return results


def main():
    """Main evaluation pipeline"""

    print("\n" + "🎯" * 35)
    print("EVALUATE ALL MODELS ON TEST SET (6 MODELS)")
    print("🎯" * 35)

    # Load test set
    splits_dir = settings.PROCESSED_DATA_DIR / "splits_stratified"

    if not splits_dir.exists():
        print(f"\n❌ Splits not found: {splits_dir}")
        print("   Run: python scripts/split_dataset.py")
        return

    print(f"\n📊 Loading test data from: {splits_dir}")
    test = pd.read_csv(splits_dir / "test_stratified.csv")

    # Identify aspects
    aspects = [col for col in test.columns if col not in ["date", "ticker", "text"]]

    print(f"   Test samples: {len(test)}")
    print(f"   Aspects: {len(aspects)}")
    print(f"   Aspects: {', '.join(aspects)}")

    # Store all results
    all_results = []

    # ========================================================================
    # MODEL 1: TF-IDF + Logistic Regression
    # ========================================================================
    print("\n" + "=" * 70)
    print("MODEL 1: TF-IDF + LOGISTIC REGRESSION")
    print("=" * 70)

    try:
        from src.models.absa_classifier import ABSAClassifier

        model1_dir = settings.MODELS_DIR / "model1_tfidf_logreg_stratified"

        if not model1_dir.exists():
            print(f"⚠️  Model not found: {model1_dir}")
            print("   Train first: python scripts/train_all_models_stratified.py")
        else:
            model1 = ABSAClassifier(aspects=aspects)
            vectorizer_dir = model1_dir  # Same directory
            model1.load(model1_dir, vectorizer_dir)

            result1 = evaluate_model(
                model1, test["text"], test[aspects], aspects, "TF-IDF + LogReg"
            )
            all_results.append(result1)

    except Exception as e:
        print(f"❌ Model 1 evaluation failed: {str(e)}")
        import traceback

        traceback.print_exc()

    # ========================================================================
    # MODEL 2: Embeddings + Logistic Regression
    # ========================================================================
    print("\n" + "=" * 70)
    print("MODEL 2: EMBEDDINGS + LOGISTIC REGRESSION")
    print("=" * 70)

    try:
        from src.models.embedding_logreg import EmbeddingLogRegClassifier

        model2_dir = settings.MODELS_DIR / "model2_embed_logreg_stratified"

        if not model2_dir.exists():
            print(f"⚠️  Model not found: {model2_dir}")
            print("   Train first: python scripts/train_all_models_stratified.py")
        else:
            model2 = EmbeddingLogRegClassifier(aspects=aspects)
            model2.load(model2_dir)

            result2 = evaluate_model(
                model2, test["text"], test[aspects], aspects, "Embeddings + LogReg"
            )
            all_results.append(result2)

    except Exception as e:
        print(f"❌ Model 2 evaluation failed: {str(e)}")
        import traceback

        traceback.print_exc()

    # ========================================================================
    # MODEL 3: Embeddings + SVM
    # ========================================================================
    print("\n" + "=" * 70)
    print("MODEL 3: EMBEDDINGS + SVM")
    print("=" * 70)

    try:
        from src.models.embedding_svm import EmbeddingSVMClassifier

        model3_dir = settings.MODELS_DIR / "model3_embed_svm_stratified"

        if not model3_dir.exists():
            print(f"⚠️  Model not found: {model3_dir}")
            print("   Train first: python scripts/train_all_models_stratified.py")
        else:
            model3 = EmbeddingSVMClassifier(aspects=aspects)
            model3.load(model3_dir)

            result3 = evaluate_model(
                model3, test["text"], test[aspects], aspects, "Embeddings + SVM"
            )
            all_results.append(result3)

    except Exception as e:
        print(f"❌ Model 3 evaluation failed: {str(e)}")
        import traceback

        traceback.print_exc()

    # ========================================================================
    # MODEL 4: Embeddings + Neural Network (PyTorch)
    # ========================================================================
    print("\n" + "=" * 70)
    print("MODEL 4: EMBEDDINGS + NEURAL NETWORK (PYTORCH)")
    print("=" * 70)

    try:
        from src.models.embedding_nn_pytorch import EmbeddingNNClassifierPyTorch

        model4_dir = settings.MODELS_DIR / "model4_embed_nn_stratified"
        model4_metadata = model4_dir / "metadata.pkl"

        if not model4_dir.exists():
            print(f"⚠️  Model not found: {model4_dir}")
            print("   Train first: python scripts/train_all_models_stratified.py")
        elif not model4_metadata.exists():
            print(f"⚠️  Model metadata not found: {model4_metadata}")
            print("   Model appears incomplete. Run training again:")
            print("   python train_model4.py")
        else:
            model4 = EmbeddingNNClassifierPyTorch(aspects=aspects)
            model4.load(model4_dir)

            result4 = evaluate_model(
                model4,
                test["text"],
                test[aspects],
                aspects,
                "Embeddings + NN (PyTorch)",
            )
            all_results.append(result4)

    except Exception as e:
        print(f"❌ Model 4 evaluation failed: {str(e)}")
        import traceback

        traceback.print_exc()

    # ========================================================================
    # MODEL 5: FinBERT (Base)
    # ========================================================================
    print("\n" + "=" * 70)
    print("MODEL 5: FINBERT (BASE)")
    print("=" * 70)

    try:
        from src.models.finbert_absa_classifier import FinBERTABSAClassifier

        print("   Loading base FinBERT...")
        model5 = FinBERTABSAClassifier()

        result5 = evaluate_model(
            model5, test["text"], test[aspects], aspects, "FinBERT Base"
        )
        all_results.append(result5)

    except Exception as e:
        print(f"⚠️  Model 5 (FinBERT Base) evaluation failed: {str(e)}")
        print("   This is optional")

    # ========================================================================
    # MODEL 6: FinBERT (Fine-tuned) 🆕
    # ========================================================================
    print("\n" + "=" * 70)
    print("MODEL 6: FINBERT (FINE-TUNED) 🆕")
    print("=" * 70)

    try:
        from src.models.finbert_absa_finetuned import FinBERTABSAFineTuned

        model6_dir = settings.MODELS_DIR / "finbert_absa"

        if not model6_dir.exists():
            print(f"⚠️  Model not found: {model6_dir}")
            print("   Train first: python scripts/train_finbert_absa.py")
            print("   (Requires GPU, takes 2-3 hours)")
        else:
            print("   Loading fine-tuned FinBERT models...")
            model6 = FinBERTABSAFineTuned()
            model6.load_models()

            if not model6.models:
                print("⚠️  No fine-tuned models loaded, skipping...")
            else:
                result6 = evaluate_model(
                    model6, test["text"], test[aspects], aspects, "FinBERT Fine-tuned"
                )
                all_results.append(result6)

    except Exception as e:
        print(f"⚠️  Model 6 (FinBERT Fine-tuned) evaluation failed: {str(e)}")
        print("   Train with: python scripts/train_finbert_absa.py")
        import traceback

        traceback.print_exc()

    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    if not all_results:
        print("\n❌ No models were evaluated successfully!")
        print("   Train models first: python scripts/train_all_models.py")
        return

    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    # Save detailed results
    results_path = settings.RESULTS_DIR / "test_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"✅ Detailed results saved to: {results_path}")

    # Create summary table
    summary_data = []
    for result in all_results:
        summary_data.append(
            {
                "Model": result["model"],
                "F1 (Weighted)": f"{result['overall']['f1_weighted']:.3f}",
                "F1 (Macro)": f"{result['overall']['f1_macro']:.3f}",
                "Aspect F1 (Mean ± Std)": f"{result['overall']['aspect_f1_mean']:.3f} ± {result['overall']['aspect_f1_std']:.3f}",
                "Inference Time (s)": f"{result['inference_time']:.2f}",
                "Time per Sample (ms)": f"{result['inference_per_sample']*1000:.1f}",
            }
        )

    summary_df = pd.DataFrame(summary_data)
    summary_path = settings.RESULTS_DIR / "test_results_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"✅ Summary table saved to: {summary_path}")

    # Display summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(summary_df.to_string(index=False))

    # Highlight best model
    best_idx = summary_df["F1 (Weighted)"].str.replace("0.", "").astype(int).idxmax()
    best_model = summary_df.iloc[best_idx]["Model"]
    best_f1 = summary_df.iloc[best_idx]["F1 (Weighted)"]

    print(f"\n🏆 BEST MODEL: {best_model} (F1 = {best_f1})")

    # ========================================================================
    # FINAL MESSAGE
    # ========================================================================
    print("\n" + "=" * 70)
    print("✅ EVALUATION COMPLETE")
    print("=" * 70)
    print(f"\n📊 Results saved:")
    print(f"   - Detailed: {results_path}")
    print(f"   - Summary:  {summary_path}")
    print(f"\n💡 Next step:")
    print(f"   python scripts/compare_all_models.py")
    print()


if __name__ == "__main__":
    main()
