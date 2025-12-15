"""
Download GloVe Embeddings for Models 2, 3, 4
Required for: LogReg, SVM, NN models (not TF-IDF+LogReg or FinBERT)
"""

import sys
from pathlib import Path
import pickle

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings


def download_glove_embeddings():
    """Download GloVe embeddings using gensim"""

    embeddings_path = (
        settings.BASE_DIR / "data" / "embeddings_cache" / "glove-wiki-gigaword-100.pkl"
    )

    if embeddings_path.exists():
        print(f"✅ Embeddings already exist at {embeddings_path}")
        print(f"   Size: {embeddings_path.stat().st_size / 1_000_000:.2f} MB")
        return True

    print("=" * 70)
    print("DOWNLOADING GLOVE EMBEDDINGS")
    print("=" * 70)
    print("\n📥 Downloading GloVe-Wiki-Gigaword-100...")
    print("   This is required for LogReg, SVM, and NN models")
    print("   Size: ~470 MB")
    print("   This may take 5-10 minutes on first build...\n")

    try:
        import gensim.downloader as api

        # Download model
        print("⏳ Downloading via gensim...")
        model = api.load("glove-wiki-gigaword-100")

        # Cache it
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)

        print("💾 Saving to cache...")
        with open(embeddings_path, "wb") as f:
            pickle.dump(model, f)

        print(f"✅ Embeddings downloaded and cached!")
        print(f"   Location: {embeddings_path}")
        print(f"   Size: {embeddings_path.stat().st_size / 1_000_000:.2f} MB\n")

        return True

    except Exception as e:
        print(f"❌ Failed to download embeddings: {e}")
        print("\n⚠️  Models 2, 3, 4 (LogReg, SVM, NN) will not work without embeddings!")
        print("   Model 1 (TF-IDF+LogReg) will still work.\n")
        return False


def main():
    """Main download workflow"""
    print("\n" + "🔽" * 35)
    print("GLOVE EMBEDDINGS DOWNLOADER".center(70))
    print("🔽" * 35 + "\n")

    success = download_glove_embeddings()

    print("=" * 70)
    if success:
        print("✅ DOWNLOAD COMPLETE")
    else:
        print("⚠️  DOWNLOAD FAILED")
    print("=" * 70 + "\n")

    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
