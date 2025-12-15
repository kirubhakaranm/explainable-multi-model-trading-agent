"""
Compare All Models
Generate comparison tables, charts, and analysis
"""

import sys
from pathlib import Path

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from config.settings import settings

# Set style
sns.set_style("whitegrid")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"


def load_results():
    """Load evaluation results"""
    results_path = settings.RESULTS_DIR / "test_results.json"

    if not results_path.exists():
        print(f"\n❌ Results not found: {results_path}")
        print("   Run: python scripts/evaluate_all_models.py")
        return None

    with open(results_path, "r") as f:
        results = json.load(f)

    return results


def create_overall_comparison(results):
    """Create overall model comparison table"""

    print("\n" + "=" * 70)
    print("OVERALL MODEL COMPARISON")
    print("=" * 70)

    comparison_data = []

    for result in results:
        comparison_data.append(
            {
                "Model": result["model"],
                "F1 Weighted": result["overall"]["f1_weighted"],
                "F1 Macro": result["overall"]["f1_macro"],
                "Aspect F1 Mean": result["overall"]["aspect_f1_mean"],
                "Aspect F1 Std": result["overall"]["aspect_f1_std"],
                "Inference (s)": result["inference_time"],
                "ms/sample": result["inference_per_sample"] * 1000,
            }
        )

    df = pd.DataFrame(comparison_data)

    # Sort by F1 Weighted descending
    df = df.sort_values("F1 Weighted", ascending=False)

    # Format for display
    df_display = df.copy()
    df_display["F1 Weighted"] = df_display["F1 Weighted"].apply(lambda x: f"{x:.3f}")
    df_display["F1 Macro"] = df_display["F1 Macro"].apply(lambda x: f"{x:.3f}")
    df_display["Aspect F1 Mean"] = df_display["Aspect F1 Mean"].apply(
        lambda x: f"{x:.3f}"
    )
    df_display["Aspect F1 Std"] = df_display["Aspect F1 Std"].apply(
        lambda x: f"{x:.3f}"
    )
    df_display["Inference (s)"] = df_display["Inference (s)"].apply(
        lambda x: f"{x:.2f}"
    )
    df_display["ms/sample"] = df_display["ms/sample"].apply(lambda x: f"{x:.1f}")

    print("\n" + df_display.to_string(index=False))

    # Save
    csv_path = settings.RESULTS_DIR / "model_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n💾 Saved to: {csv_path}")

    return df


def create_per_aspect_comparison(results):
    """Create per-aspect F1 comparison table"""

    print("\n" + "=" * 70)
    print("PER-ASPECT F1 COMPARISON")
    print("=" * 70)

    aspects_data = []

    for result in results:
        for aspect, metrics in result["aspects"].items():
            aspects_data.append(
                {
                    "Model": result["model"],
                    "Aspect": aspect,
                    "F1": metrics["f1_weighted"],
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                }
            )

    df = pd.DataFrame(aspects_data)

    # Pivot table for F1
    pivot_f1 = df.pivot(index="Aspect", columns="Model", values="F1")

    # Sort aspects by average F1
    pivot_f1["Mean"] = pivot_f1.mean(axis=1)
    pivot_f1 = pivot_f1.sort_values("Mean", ascending=False)
    pivot_f1 = pivot_f1.drop("Mean", axis=1)

    print("\n" + pivot_f1.to_string())

    # Save
    csv_path = settings.RESULTS_DIR / "per_aspect_f1.csv"
    pivot_f1.to_csv(csv_path)
    print(f"\n💾 Saved to: {csv_path}")

    return pivot_f1, df


def create_visualizations(comparison_df, pivot_f1):
    """Create comprehensive comparison visualizations"""

    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    # Create figure with 4 subplots
    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Color palette (6 colors for 6 models)
    colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c", "#9b59b6", "#1abc9c"][
        : len(comparison_df)
    ]

    # ========================================================================
    # Plot 1: Overall F1 Comparison (Bar Chart)
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, 0])

    models = comparison_df["Model"].tolist()
    f1_scores = comparison_df["F1 Weighted"].tolist()

    bars = ax1.barh(models, f1_scores, color=colors, edgecolor="black", linewidth=1.5)

    ax1.set_xlabel("F1 Score (Weighted)", fontsize=14, fontweight="bold")
    ax1.set_title(
        "Overall Model Performance (6 Models)", fontsize=16, fontweight="bold"
    )
    ax1.set_xlim(0, 1.0)
    ax1.grid(axis="x", alpha=0.3)

    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, f1_scores)):
        ax1.text(
            score + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            fontsize=11,
            fontweight="bold",
        )

    # Highlight best model
    best_idx = f1_scores.index(max(f1_scores))
    bars[best_idx].set_edgecolor("gold")
    bars[best_idx].set_linewidth(3)

    # ========================================================================
    # Plot 2: Per-Aspect F1 Heatmap
    # ========================================================================
    ax2 = fig.add_subplot(gs[0, 1])

    sns.heatmap(
        pivot_f1,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        ax=ax2,
        cbar_kws={"label": "F1 Score"},
        linewidths=0.5,
        linecolor="gray",
        vmin=0.4,
        vmax=1.0,
    )

    ax2.set_title("F1 Scores by Aspect and Model", fontsize=16, fontweight="bold")
    ax2.set_xlabel("Model", fontsize=14, fontweight="bold")
    ax2.set_ylabel("Aspect", fontsize=14, fontweight="bold")

    # Rotate x labels
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha="right", fontsize=10)
    ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=10)

    # ========================================================================
    # Plot 3: Inference Time Comparison
    # ========================================================================
    ax3 = fig.add_subplot(gs[1, 0])

    inference_times = comparison_df["ms/sample"].tolist()

    bars = ax3.bar(
        range(len(models)),
        inference_times,
        color=colors,
        edgecolor="black",
        linewidth=1.5,
    )

    ax3.set_xlabel("Model", fontsize=14, fontweight="bold")
    ax3.set_ylabel("Inference Time (ms/sample)", fontsize=14, fontweight="bold")
    ax3.set_title("Inference Speed Comparison", fontsize=16, fontweight="bold")
    ax3.set_xticks(range(len(models)))
    ax3.set_xticklabels(models, rotation=45, ha="right", fontsize=10)
    ax3.grid(axis="y", alpha=0.3)

    # Add value labels
    for i, (bar, time) in enumerate(zip(bars, inference_times)):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(inference_times) * 0.02,
            f"{time:.1f}ms",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    # Highlight fastest model
    fastest_idx = inference_times.index(min(inference_times))
    bars[fastest_idx].set_edgecolor("green")
    bars[fastest_idx].set_linewidth(3)

    # ========================================================================
    # Plot 4: F1 vs Speed Scatter Plot
    # ========================================================================
    ax4 = fig.add_subplot(gs[1, 1])

    f1_values = comparison_df["F1 Weighted"].tolist()
    speed_values = comparison_df["ms/sample"].tolist()

    scatter = ax4.scatter(
        speed_values,
        f1_values,
        s=400,
        c=colors,
        edgecolors="black",
        linewidth=2,
        alpha=0.8,
    )

    # Annotate each point with shortened model names
    model_short_names = []
    for model in models:
        if "TF-IDF" in model:
            short = "TF-IDF"
        elif "NN" in model:
            short = "NN"
        elif "SVM" in model:
            short = "SVM"
        elif "Fine-tuned" in model:
            short = "FinBERT-FT"
        elif "Base" in model:
            short = "FinBERT-Base"
        elif "LogReg" in model:
            short = "Embed+LR"
        else:
            short = model[:15]
        model_short_names.append(short)

    for i, (short_name, color) in enumerate(zip(model_short_names, colors)):
        ax4.annotate(
            short_name,
            (speed_values[i], f1_values[i]),
            xytext=(10, 5),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor=color, alpha=0.3),
        )

    ax4.set_xlabel("Inference Time (ms/sample)", fontsize=14, fontweight="bold")
    ax4.set_ylabel("F1 Score (Weighted)", fontsize=14, fontweight="bold")
    ax4.set_title("Accuracy vs Speed Trade-off", fontsize=16, fontweight="bold")
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0.5, 1.05)

    # Add reference lines
    ax4.axhline(
        y=0.7,
        color="gray",
        linestyle="--",
        alpha=0.5,
        linewidth=1.5,
        label="Good (F1=0.7)",
    )
    ax4.axhline(
        y=0.8,
        color="orange",
        linestyle="--",
        alpha=0.5,
        linewidth=1.5,
        label="Very Good (F1=0.8)",
    )
    ax4.axhline(
        y=0.9,
        color="green",
        linestyle="--",
        alpha=0.5,
        linewidth=1.5,
        label="Excellent (F1=0.9)",
    )
    ax4.legend(loc="lower right", fontsize=10)

    # Add title
    fig.suptitle(
        "EMMTA: Complete Model Comparison (6 Models)",
        fontsize=20,
        fontweight="bold",
        y=0.98,
    )

    # Save figure
    fig_path = settings.RESULTS_DIR / "model_comparison.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"✅ Visualization saved to: {fig_path}")

    plt.show()


def create_detailed_analysis(results, comparison_df, pivot_f1):
    """Create detailed analysis report"""

    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS")
    print("=" * 70)

    analysis = []

    # Best overall model
    best_model = comparison_df.iloc[0]
    analysis.append(f"\n🏆 BEST OVERALL MODEL: {best_model['Model']}")
    analysis.append(f"   F1 Score: {best_model['F1 Weighted']:.3f}")
    analysis.append(f"   Inference: {best_model['ms/sample']:.1f} ms/sample")

    # Fastest model
    fastest_idx = comparison_df["ms/sample"].idxmin()
    fastest_model = comparison_df.iloc[fastest_idx]
    analysis.append(f"\n⚡ FASTEST MODEL: {fastest_model['Model']}")
    analysis.append(f"   Speed: {fastest_model['ms/sample']:.1f} ms/sample")
    analysis.append(f"   F1 Score: {fastest_model['F1 Weighted']:.3f}")

    # Best accuracy/speed balance
    comparison_df["efficiency_score"] = comparison_df["F1 Weighted"] / (
        comparison_df["ms/sample"] / 1000
    )
    best_balanced_idx = comparison_df["efficiency_score"].idxmax()
    best_balanced = comparison_df.iloc[best_balanced_idx]
    analysis.append(f"\n⚖️  BEST BALANCED (Accuracy/Speed): {best_balanced['Model']}")
    analysis.append(
        f"   F1: {best_balanced['F1 Weighted']:.3f}, Speed: {best_balanced['ms/sample']:.1f}ms"
    )

    # FinBERT comparison
    finbert_models = comparison_df[comparison_df["Model"].str.contains("FinBERT")]
    if len(finbert_models) > 1:
        analysis.append(f"\n🤖 FINBERT COMPARISON:")
        for _, model in finbert_models.iterrows():
            analysis.append(f"   {model['Model']}: F1={model['F1 Weighted']:.3f}")

        if len(finbert_models) == 2:
            improvement = (
                (
                    finbert_models.iloc[0]["F1 Weighted"]
                    - finbert_models.iloc[1]["F1 Weighted"]
                )
                / finbert_models.iloc[1]["F1 Weighted"]
            ) * 100
            analysis.append(f"   Fine-tuning improvement: {abs(improvement):.1f}%")

    # Best aspect performance
    best_aspects = {}
    for col in pivot_f1.columns:
        best_aspect = pivot_f1[col].idxmax()
        best_f1 = pivot_f1[col].max()
        best_aspects[col] = (best_aspect, best_f1)

    analysis.append(f"\n📊 BEST ASPECT PER MODEL:")
    for model, (aspect, f1) in best_aspects.items():
        analysis.append(f"   {model}: {aspect} (F1={f1:.3f})")

    # Hardest aspects
    aspect_means = pivot_f1.mean(axis=1).sort_values()
    analysis.append(f"\n🎯 HARDEST ASPECTS (lowest avg F1):")
    for aspect in aspect_means.head(3).index:
        avg_f1 = aspect_means[aspect]
        analysis.append(f"   {aspect}: {avg_f1:.3f}")

    analysis.append(f"\n📈 EASIEST ASPECTS (highest avg F1):")
    for aspect in aspect_means.tail(3).index:
        avg_f1 = aspect_means[aspect]
        analysis.append(f"   {aspect}: {avg_f1:.3f}")

    # Model improvements over baseline
    if len(comparison_df) > 1:
        baseline_f1 = comparison_df.iloc[-1]["F1 Weighted"]
        analysis.append(
            f"\n📊 IMPROVEMENTS OVER BASELINE ({comparison_df.iloc[-1]['Model']}):"
        )

        for i in range(len(comparison_df) - 1):
            model = comparison_df.iloc[i]
            improvement = ((model["F1 Weighted"] - baseline_f1) / baseline_f1) * 100
            analysis.append(f"   {model['Model']}: +{improvement:.1f}%")

    # Statistical summary
    analysis.append(f"\n📊 STATISTICAL SUMMARY:")
    analysis.append(f"   Models Evaluated: {len(comparison_df)}")
    analysis.append(
        f"   F1 Range: {comparison_df['F1 Weighted'].min():.3f} - {comparison_df['F1 Weighted'].max():.3f}"
    )
    analysis.append(f"   F1 Mean: {comparison_df['F1 Weighted'].mean():.3f}")
    analysis.append(f"   F1 Std Dev: {comparison_df['F1 Weighted'].std():.3f}")
    analysis.append(
        f"   Speed Range: {comparison_df['ms/sample'].min():.1f} - {comparison_df['ms/sample'].max():.1f} ms/sample"
    )

    # Key findings
    analysis.append(f"\n💡 KEY FINDINGS:")

    # Check if traditional ML beats deep learning
    tfidf_f1 = comparison_df[comparison_df["Model"].str.contains("TF-IDF")][
        "F1 Weighted"
    ].values
    finbert_f1 = comparison_df[comparison_df["Model"].str.contains("FinBERT")][
        "F1 Weighted"
    ].max()

    if len(tfidf_f1) > 0 and tfidf_f1[0] > finbert_f1:
        analysis.append(f"   ⭐ Traditional ML (TF-IDF) outperforms FinBERT!")
        analysis.append(f"      TF-IDF: {tfidf_f1[0]:.3f} vs FinBERT: {finbert_f1:.3f}")
        analysis.append(
            f"      Possible reason: Small dataset size favors simpler models"
        )

    # Check if fine-tuning helped
    if len(finbert_models) > 1:
        finetuned_f1 = finbert_models[
            finbert_models["Model"].str.contains("Fine-tuned")
        ]["F1 Weighted"].values
        base_f1 = finbert_models[finbert_models["Model"].str.contains("Base")][
            "F1 Weighted"
        ].values

        if len(finetuned_f1) > 0 and len(base_f1) > 0:
            if finetuned_f1[0] > base_f1[0]:
                analysis.append(f"   ⭐ Fine-tuning significantly improved FinBERT!")
                improvement = ((finetuned_f1[0] - base_f1[0]) / base_f1[0]) * 100
                analysis.append(f"      Improvement: +{improvement:.1f}%")

    # Print analysis
    for line in analysis:
        print(line)

    # Save analysis
    analysis_path = settings.RESULTS_DIR / "analysis_report.txt"
    with open(analysis_path, "w", encoding="utf-8") as f:
        f.write("\n".join(analysis))

    print(f"\n💾 Analysis saved to: {analysis_path}")

    return analysis


def create_latex_table(comparison_df, pivot_f1):
    """Generate LaTeX table for paper"""

    print("\n" + "=" * 70)
    print("LATEX TABLE FOR PAPER")
    print("=" * 70)

    latex_lines = []

    # Overall comparison table
    latex_lines.append("\\begin{table}[h]")
    latex_lines.append("\\centering")
    latex_lines.append("\\caption{Model Comparison on Test Set (6 Models)}")
    latex_lines.append("\\begin{tabular}{lcccc}")
    latex_lines.append("\\hline")
    latex_lines.append(
        "Model & F1 (Weighted) & F1 (Macro) & Inference (ms) \\\\ \\hline"
    )

    for _, row in comparison_df.iterrows():
        latex_lines.append(
            f"{row['Model']} & {row['F1 Weighted']:.3f} & {row['F1 Macro']:.3f} & {row['ms/sample']:.1f} \\\\"
        )

    latex_lines.append("\\hline")
    latex_lines.append("\\end{tabular}")
    latex_lines.append("\\label{tab:model_comparison}")
    latex_lines.append("\\end{table}")

    latex = "\n".join(latex_lines)
    print("\n" + latex)

    # Save
    latex_path = settings.RESULTS_DIR / "latex_table.tex"
    with open(latex_path, "w") as f:
        f.write(latex)

    print(f"\n💾 LaTeX table saved to: {latex_path}")


def main():
    """Main comparison pipeline"""

    print("\n" + "📊" * 35)
    print("COMPARE ALL MODELS (6 MODELS)")
    print("📊" * 35)

    # Load results
    results = load_results()
    if results is None:
        return

    print(f"\n✅ Loaded results for {len(results)} models")

    # Create comparisons
    comparison_df = create_overall_comparison(results)
    pivot_f1, aspects_df = create_per_aspect_comparison(results)

    # Create visualizations
    create_visualizations(comparison_df, pivot_f1)

    # Detailed analysis
    create_detailed_analysis(results, comparison_df, pivot_f1)

    # LaTeX table
    create_latex_table(comparison_df, pivot_f1)

    # ========================================================================
    # FINAL MESSAGE
    # ========================================================================
    print("\n" + "=" * 70)
    print("✅ COMPARISON COMPLETE")
    print("=" * 70)

    print(f"\n📊 Generated files in {settings.RESULTS_DIR}:")
    print(f"   - model_comparison.csv")
    print(f"   - per_aspect_f1.csv")
    print(f"   - model_comparison.png (4 charts)")
    print(f"   - analysis_report.txt")
    print(f"   - latex_table.tex")

    print(f"\n💡 Use these for:")
    print(f"   - Paper/report (LaTeX table)")
    print(f"   - Presentation (PNG charts)")
    print(f"   - Analysis (TXT report)")

    print(f"\n🎯 Key Highlights:")
    best_model = comparison_df.iloc[0]
    print(
        f"   🏆 Best Model: {best_model['Model']} (F1={best_model['F1 Weighted']:.3f})"
    )

    # Check if fine-tuned FinBERT exists
    finbert_ft = comparison_df[comparison_df["Model"].str.contains("Fine-tuned")]
    if not finbert_ft.empty:
        print(f"   🆕 Fine-tuned FinBERT: F1={finbert_ft.iloc[0]['F1 Weighted']:.3f}")

    print()


if __name__ == "__main__":
    main()
