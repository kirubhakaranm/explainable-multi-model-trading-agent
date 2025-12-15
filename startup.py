"""
Application Startup Script
Initializes the application and checks dependencies
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def check_directories():
    """Create necessary directories"""
    from config.settings import settings

    print("📁 Creating directories...")
    settings.create_directories()
    print("✅ Directories created")


def check_models():
    """Check if models are available"""
    from config.settings import settings

    print("\n🤖 Checking models...")
    model_path = settings.MODELS_DIR / "absa_models" / "metadata.pkl"

    if model_path.exists():
        print("✅ ABSA models found")
        return True
    else:
        print("⚠️  No trained models found")
        print("   System will use neutral sentiment scores")
        print("   To train: python scripts/train_absa_models.py")
        return False


def check_environment():
    """Check environment variables"""
    import os

    print("\n🔐 Checking environment...")

    required = []
    optional = ["GEMINI_API_KEY", "ALPHA_VANTAGE_API_KEY"]

    # Check required
    for var in required:
        if not os.getenv(var):
            print(f"❌ Missing required: {var}")
            return False

    # Check optional
    for var in optional:
        if os.getenv(var):
            print(f"✅ {var} configured")
        else:
            print(f"⚠️  {var} not set (optional)")

    return True


def check_python_environment():
    """Check Python version and conda environment"""
    print("\n🐍 Checking Python environment...")

    # Check Python version
    version = sys.version_info
    print(f"   Python version: {version.major}.{version.minor}.{version.micro}")

    if version.major != 3 or version.minor < 10:
        print(f"⚠️  Python 3.10+ recommended (you have {version.major}.{version.minor})")
    else:
        print("✅ Python version OK")

    # Check if conda is active
    import os

    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    if conda_env:
        print(f"✅ Conda environment: {conda_env}")
    else:
        print("⚠️  No conda environment detected")
        print("   Run: conda activate emmta")

    return True


def main():
    """Run startup checks"""
    print("=" * 70)
    print("EMMTA STARTUP".center(70))
    print("=" * 70)

    try:
        check_python_environment()  # NEW
        check_directories()
        check_environment()
        check_models()

        print("\n" + "=" * 70)
        print("✅ STARTUP COMPLETE".center(70))
        print("=" * 70)
        print("\n🚀 Starting Streamlit dashboard...")

        return True

    except Exception as e:
        print(f"\n❌ Startup failed: {str(e)}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
