"""
Cleanup Script for Deployment
Removes unnecessary files and prepares repo for Docker
"""

import shutil
from pathlib import Path

# Project root
project_root = Path(__file__).parent.parent


def cleanup_pycache():
    """Remove all __pycache__ directories"""
    print("🧹 Removing __pycache__ directories...")
    count = 0
    for pycache in project_root.rglob("__pycache__"):
        shutil.rmtree(pycache)
        count += 1
    print(f"   Removed {count} __pycache__ directories")


def cleanup_embeddings():
    """Remove embeddings (will be downloaded during Docker build)"""
    print("\n🧹 Removing embeddings cache...")
    embeddings_dir = project_root / "data" / "embeddings_cache"
    if embeddings_dir.exists():
        for file in embeddings_dir.glob("*.pkl"):
            size_mb = file.stat().st_size / 1_000_000
            print(f"   Removing: {file.name} ({size_mb:.2f} MB)")
            file.unlink()
        print("   ✅ Embeddings will be downloaded during Docker build")


def cleanup_data():
    """Clean up data files - keep only absa_dataset.csv and trained models"""
    print("\n🧹 Cleaning data directory...")

    data_dir = project_root / "data"

    # Remove ALL raw news files (don't need for deployment)
    raw_news = data_dir / "raw" / "news"
    if raw_news.exists():
        # Remove archive directory entirely
        archive_dir = raw_news / "archive"
        if archive_dir.exists():
            print(f"   Removing large archive directory...")
            shutil.rmtree(archive_dir)
            print(f"   ✅ Removed archive/ (FinancialPhraseBank data)")

        for csv in raw_news.glob("*.csv"):
            print(f"   Removing: {csv.name}")
            csv.unlink()
        print("   ✅ Removed all raw news files")

    # Remove raw prices
    raw_prices = data_dir / "raw" / "prices"
    if raw_prices.exists():
        for file in raw_prices.glob("*"):
            if file.is_file():
                print(f"   Removing: {file.name}")
                file.unlink()
        print("   ✅ Removed raw price files")

    # Keep ONLY absa_dataset.csv in processed, remove backups
    processed = data_dir / "processed"
    if processed.exists():
        for file in processed.glob("*.csv"):
            if file.name != "absa_dataset.csv":
                print(f"   Removing: {file.name}")
                file.unlink()
        print("   ✅ Kept only absa_dataset.csv")

        # Remove old non-stratified splits
        old_splits = processed / "splits"
        if old_splits.exists():
            print(f"   Removing old splits/ directory (using splits_stratified/)")
            shutil.rmtree(old_splits)
            print(f"   ✅ Removed non-stratified splits")


def cleanup_model_test_code():
    """Remove test/demo code from model files"""
    print("\n🧹 Cleaning test code from model files...")

    files_to_clean = [
        project_root / "src" / "models" / "finbert_absa_classifier.py",
        project_root / "src" / "agents" / "absa_agent.py",
    ]

    for file_path in files_to_clean:
        if file_path.exists():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                # Check if it has a main() test section
                if 'if __name__ == "__main__":' in content:
                    # Split at the main section
                    parts = content.split('if __name__ == "__main__":')
                    if len(parts) > 1:
                        # Keep only the main code, remove test section
                        cleaned_content = parts[0].rstrip() + "\n"

                        with open(file_path, "w", encoding="utf-8") as f:
                            f.write(cleaned_content)

                        print(f"   ✅ Removed test code from {file_path.name}")
            except Exception as e:
                print(f"   ⚠️  Could not clean {file_path.name}: {e}")


def cleanup_readme_demo_code():
    """Remove demo code blocks from README.md"""
    print("\n🧹 Cleaning demo code from README...")

    readme_path = project_root / "README.md"
    if readme_path.exists():
        try:
            with open(readme_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            # Find and remove demo function definitions
            cleaned_lines = []
            skip = False

            for line in lines:
                # Skip lines between demo function markers
                if "def demo_" in line or "def print_header" in line:
                    skip = True
                elif (
                    skip
                    and line.strip()
                    and not line.startswith(" ")
                    and not line.startswith("def")
                ):
                    skip = False

                if not skip:
                    cleaned_lines.append(line)

            with open(readme_path, "w", encoding="utf-8") as f:
                f.writelines(cleaned_lines)

            print(f"   ✅ Cleaned demo code from README.md")
        except Exception as e:
            print(f"   ⚠️  Could not clean README.md: {e}")


def cleanup_scripts():
    """Remove ALL scripts except 3 essential ones - AGGRESSIVE"""
    print("\n🧹 Removing development scripts (keeping only 3 essential)...")

    scripts_dir = project_root / "scripts"

    if not scripts_dir.exists():
        print("   No scripts directory found")
        return

    # Keep ONLY these 3 scripts
    essential_scripts = {
        "train_absa_models_stratified.py",
        "download_embeddings.py",
        "cleanup_for_deployment.py",
    }

    count = 0
    for script in scripts_dir.glob("*.py"):
        if script.name not in essential_scripts:
            print(f"   Removing: {script.name}")
            script.unlink()
            count += 1

    # Also remove any other files in scripts (not just .py)
    for file in scripts_dir.glob("*"):
        if file.is_file() and file.name not in essential_scripts:
            print(f"   Removing: {file.name}")
            file.unlink()
            count += 1

    if count > 0:
        print(f"   ✅ Removed {count} unnecessary files")
    else:
        print("   ✅ Scripts already clean")

    print(f"   ✅ Kept only {len(essential_scripts)} essential scripts")


def cleanup_annotation_module():
    """Remove annotation module (not needed after manual annotation)"""
    print("\n🧹 Removing annotation module...")

    annotation_dir = project_root / "src" / "annotation"
    if annotation_dir.exists():
        shutil.rmtree(annotation_dir)
        print("   ✅ Removed annotation module")
    else:
        print("   No annotation module found")


def cleanup_data_collection_module():
    """Remove data collection module (not needed for deployment)"""
    print("\n🧹 Removing data collection module...")

    data_collection_dir = project_root / "src" / "data_collection"

    # DON'T REMOVE - It's needed for PriceFetcher
    if data_collection_dir.exists():
        print("   ⚠️  Keeping data_collection module (needed for price fetching)")

        # Only remove specific unnecessary files if any
        unnecessary_files = [
            "news_scraper.py",
            "news_collector.py",
        ]

        for file_name in unnecessary_files:
            file_path = data_collection_dir / file_name
            if file_path.exists():
                file_path.unlink()
                print(f"   Removed: {file_name}")
    else:
        print("   No data_collection module found")


def cleanup_checkpoints():
    """Remove model checkpoints"""
    print("\n🧹 Removing checkpoints...")
    checkpoints = project_root / "checkpoints"
    if checkpoints.exists():
        shutil.rmtree(checkpoints)
        print("   Removed checkpoints directory")


def cleanup_logs():
    """Remove log files"""
    print("\n🧹 Removing logs...")
    logs = project_root / "data" / "logs"
    if logs.exists():
        for log in logs.glob("*.log"):
            log.unlink()
        print(f"   Removed log files")


def cleanup_results_aggressive():
    """Remove ALL result files everywhere - AGGRESSIVE"""
    print("\n🧹 Removing ALL result/output files...")

    count = 0

    # Remove entire result directories
    result_dirs = [
        project_root / "data" / "results",
        project_root / "results",
        project_root / "output",
        project_root / "outputs",
        project_root / "logs",
    ]

    for result_dir in result_dirs:
        if result_dir.exists():
            shutil.rmtree(result_dir)
            print(f"   Removed directory: {result_dir.relative_to(project_root)}")
            count += 1

    # Find and remove stray result files ANYWHERE
    result_patterns = [
        "*.log",
        "*_output.*",
        "*_results.*",
        "*_report.*",
        "backtest_*.csv",
        "comparison_*.txt",
        "session_*.csv",
        "output_*.txt",
        "console_*.txt",
        "debug_*.log",
        "error_*.log",
        "*.out",
    ]

    for pattern in result_patterns:
        for file in project_root.rglob(pattern):
            # Skip if in protected dirs
            if not any(
                x in str(file) for x in ["data/models", "data/processed", ".git"]
            ):
                print(f"   Removing: {file.relative_to(project_root)}")
                try:
                    file.unlink()
                    count += 1
                except:
                    pass

    if count > 0:
        print(f"   ✅ Removed {count} result files/directories")


def cleanup_test_files():
    """Remove ALL test files and directories - AGGRESSIVE"""
    print("\n🧹 Removing ALL test files and directories...")

    count = 0

    # Test directories
    test_dirs = [
        project_root / "tests",
        project_root / "test",
        project_root / "__tests__",
    ]

    for test_dir in test_dirs:
        if test_dir.exists():
            shutil.rmtree(test_dir)
            print(f"   Removed directory: {test_dir.name}/")
            count += 1

    # Test files ANYWHERE (already removed from scripts by cleanup_scripts)
    test_patterns = [
        "test_*.py",
        "*_test.py",
    ]

    for pattern in test_patterns:
        for file in project_root.rglob(pattern):
            # Skip scripts dir (already cleaned)
            if file.parent.name != "scripts":
                print(f"   Removing: {file.relative_to(project_root)}")
                try:
                    file.unlink()
                    count += 1
                except:
                    pass

    if count > 0:
        print(f"   ✅ Removed {count} test files/directories")


def cleanup_readme_files():
    """Remove ALL README files except main README.md - AGGRESSIVE"""
    print("\n🧹 Removing unnecessary documentation files...")

    count = 0

    # Remove ALL markdown files except main README.md
    for md_file in project_root.glob("*.md"):
        if md_file.name != "README.md":
            print(f"   Removing: {md_file.name}")
            md_file.unlink()
            count += 1

    # Remove ALL .txt files in root
    for txt_file in project_root.glob("*.txt"):
        if txt_file.name != "requirements.txt":
            print(f"   Removing: {txt_file.name}")
            txt_file.unlink()
            count += 1

    # Remove docs directory
    docs_dir = project_root / "docs"
    if docs_dir.exists():
        shutil.rmtree(docs_dir)
        print(f"   Removed docs/ directory")
        count += 1

    if count > 0:
        print(f"   ✅ Removed {count} documentation files")


def cleanup_config_files():
    """Remove stale/unnecessary config files"""
    print("\n🧹 Removing stale config files...")

    count = 0

    # Remove these config files
    stale_configs = [
        ".pylintrc",
        ".flake8",
        "setup.py",
        "setup.cfg",
        "pyproject.toml",
        "pytest.ini",
        "tox.ini",
        ".coveragerc",
        "Makefile",
    ]

    for config in stale_configs:
        config_path = project_root / config
        if config_path.exists():
            print(f"   Removing: {config}")
            config_path.unlink()
            count += 1

    # Remove stale .env files (keep only .env.example)
    for env_file in project_root.glob(".env*"):
        if env_file.name not in [".env", ".env.example"]:
            print(f"   Removing: {env_file.name}")
            env_file.unlink()
            count += 1

    if count > 0:
        print(f"   ✅ Removed {count} stale config files")


def cleanup_redundant_config_files():
    """Remove redundant configuration files"""
    print("\n🧹 Removing redundant config files...")

    count = 0

    # Remove stale .env files (keep only .env.example)
    for env_file in project_root.glob(".env*"):
        if env_file.name not in [".env", ".env.example"]:
            print(f"   Removing: {env_file.name}")
            env_file.unlink()
            count += 1

    # Remove any duplicate requirements files
    for req_file in project_root.glob("requirements*.txt"):
        if req_file.name not in ["requirements.txt"]:
            print(f"   Removing: {req_file.name}")
            req_file.unlink()
            count += 1

    if count > 0:
        print(f"   ✅ Removed {count} redundant config files")


def cleanup_cache_files():
    """Remove ALL cache files - AGGRESSIVE"""
    print("\n🧹 Removing cache and temporary files...")

    count = 0

    # Cache directories
    cache_dirs = [
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        "htmlcov",
        ".coverage",
    ]

    for cache_dir in cache_dirs:
        cache_path = project_root / cache_dir
        if cache_path.exists():
            if cache_path.is_dir():
                shutil.rmtree(cache_path)
            else:
                cache_path.unlink()
            print(f"   Removed: {cache_dir}")
            count += 1

    # Cache file patterns
    cache_patterns = [
        "*.pyc",
        "*.pyo",
        "*.pyd",
        ".DS_Store",
        "Thumbs.db",
        "*.swp",
        "*.swo",
        "*~",
    ]

    for pattern in cache_patterns:
        for file in project_root.rglob(pattern):
            try:
                file.unlink()
                count += 1
            except:
                pass

    if count > 0:
        print(f"   ✅ Removed {count} cache/temp files")


def cleanup_media_files():
    """Remove images, videos (if not needed for dashboard)"""
    print("\n🧹 Removing media files...")

    count = 0

    # Remove media directories in root
    media_dirs = [
        project_root / "images",
        project_root / "screenshots",
        project_root / "media",
        project_root / "assets",
    ]

    for media_dir in media_dirs:
        if media_dir.exists():
            shutil.rmtree(media_dir)
            print(f"   Removed directory: {media_dir.name}/")
            count += 1

    # Remove stray media files in root (keep dashboard assets)
    media_patterns = ["*.png", "*.jpg", "*.jpeg", "*.gif"]

    for pattern in media_patterns:
        for file in project_root.glob(pattern):
            print(f"   Removing: {file.name}")
            file.unlink()
            count += 1

    if count > 0:
        print(f"   ✅ Removed {count} media files")
    else:
        print("   No media files found")


def cleanup_qrcode_folder():
    """Remove qrcode folder if it exists"""
    print("\n🧹 Removing qrcode folder...")

    qrcode_dir = project_root / "qrcode"
    if qrcode_dir.exists():
        shutil.rmtree(qrcode_dir)
        print("   ✅ Removed qrcode/ directory")


def cleanup_empty_folders():
    """Remove empty directories"""
    print("\n🧹 Removing empty directories...")

    count = 0
    # Walk bottom-up to remove nested empty folders
    for dirpath in sorted(project_root.rglob("*"), reverse=True):
        if dirpath.is_dir() and not any(dirpath.iterdir()):
            # Skip critical directories
            if dirpath.name not in [".git", ".streamlit", "data", "models"]:
                print(f"   Removing empty: {dirpath.relative_to(project_root)}")
                dirpath.rmdir()
                count += 1

    if count > 0:
        print(f"   ✅ Removed {count} empty directories")
    else:
        print("   No empty directories found")


def cleanup_notebooks():
    """Remove Jupyter notebooks"""
    print("\n🧹 Removing Jupyter notebooks...")

    notebooks_dir = project_root / "notebooks"
    if notebooks_dir.exists():
        shutil.rmtree(notebooks_dir)
        print("   Removed notebooks directory")

    # Remove stray notebooks
    count = 0
    for notebook in project_root.rglob("*.ipynb"):
        print(f"   Removing: {notebook.relative_to(project_root)}")
        notebook.unlink()
        count += 1

    if count > 0:
        print(f"   ✅ Removed {count} notebook files")


def cleanup_git_files():
    """Remove git-related files (except .gitignore)"""
    print("\n🧹 Removing git metadata files...")

    git_files = [
        ".gitattributes",
        ".git-lfs",
    ]

    count = 0
    for git_file in git_files:
        git_path = project_root / git_file
        if git_path.exists():
            print(f"   Removing: {git_file}")
            if git_path.is_dir():
                shutil.rmtree(git_path)
            else:
                git_path.unlink()
            count += 1

    if count > 0:
        print(f"   ✅ Removed {count} git metadata files")


def show_size():
    """Show repo size"""
    print("\n📊 Repository size:")

    total = 0
    file_count = 0
    for file in project_root.rglob("*"):
        if file.is_file() and ".git" not in str(file):
            total += file.stat().st_size
            file_count += 1

    print(f"   Total size: {total / 1_000_000:.2f} MB")
    print(f"   File count: {file_count}")


def main():
    """Run cleanup"""
    print("=" * 70)
    print("🚨 AGGRESSIVE DEPLOYMENT CLEANUP 🚨")
    print("=" * 70)

    cleanup_pycache()
    cleanup_embeddings()
    cleanup_data()
    cleanup_model_test_code()
    cleanup_readme_demo_code()
    cleanup_scripts()
    cleanup_annotation_module()
    cleanup_data_collection_module()
    cleanup_notebooks()
    cleanup_readme_files()
    cleanup_test_files()
    cleanup_results_aggressive()
    cleanup_config_files()
    cleanup_redundant_config_files()
    cleanup_media_files()
    cleanup_qrcode_folder()
    cleanup_checkpoints()
    cleanup_logs()
    cleanup_git_files()
    cleanup_empty_folders()
    show_size()

    print("\n" + "=" * 70)
    print("✅ AGGRESSIVE CLEANUP COMPLETE")
    print("=" * 70)
    print("\n📌 What was COMPLETELY removed:")
    print("   • ALL Python cache (__pycache__, .pyc, .pyo)")
    print("   • ALL embeddings (download during build)")
    print("   • ALL raw data (news, prices)")
    print("   • Archive directory with FinancialPhraseBank data")
    print("   • Backup CSV files (absa_dataset - Copy.csv, etc.)")
    print("   • Old non-stratified splits/ folder")
    print("   • Test code from model files")
    print("   • Demo code from README.md")
    print("   • ALL result files and directories")
    print("   • ALL test files and directories")
    print("   • ALL console outputs and logs")
    print("   • ALL development scripts (kept only 3)")
    print("   • ALL documentation (except README.md)")
    print("   • ALL stale config files")
    print("   • ALL cache directories")
    print("   • ALL media files")
    print("   • qrcode/ folder")
    print("   • Data collection & annotation modules")
    print("   • Jupyter notebooks")
    print("   • Checkpoints")
    print("   • Empty directories")
    print("\n📌 What was KEPT (bare minimum):")
    print("   ✅ README.md (cleaned)")
    print("   ✅ absa_dataset.csv (training data)")
    print("   ✅ splits_stratified/ (only stratified splits)")
    print("   ✅ Trained models (data/models/)")
    print("   ✅ Core code (src/, dashboard/) - cleaned")
    print("   ✅ 3 essential scripts:")
    print("      - train_absa_models_stratified.py")
    print("      - download_embeddings.py")
    print("      - cleanup_for_deployment.py")
    print("   ✅ Essential configs:")
    print("      - requirements.txt")
    print("      - Dockerfile")
    print("      - .dockerignore")
    print("      - render.yaml")
    print("      - .env.example")
    print("      - .gitignore")
    print("\n📌 Next steps:")
    print("   1. git status (review what's gone)")
    print("   2. git add .")
    print("   3. git commit -m 'Aggressive cleanup for deployment'")
    print("   4. git push origin deployment_branch")
    print("   5. Deploy on Render!")
    print("=" * 70)


if __name__ == "__main__":
    main()
