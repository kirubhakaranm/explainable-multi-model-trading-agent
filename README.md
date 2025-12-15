# EMMTA: Explainable Multi-Model Trading Agent

A financial trading system combining **Aspect-Based Sentiment Analysis (ABSA)** with **technical analysis** to generate explainable trading signals.

## 🎯 Overview

Analyzes financial news across 10 key business aspects (Earnings, Revenue, Market Position, Regulatory Risk, Management, Acquisitions, Product Innovation, Operational Issues, Market Sentiment, Future Guidance) using weighted ensemble models with 96.8% F1-score.

## 🏗️ Architecture

- **ABSA Models**: 5 trained sentiment classifiers (best: FinBERT)
- **Decision Model**: Weighted strategy (60% ABSA + 40% Technical)
- **Multi-Agent System**: LangGraph-based orchestration
- **Backtesting Engine**: Event-driven simulator
- **Dashboard**: Interactive Streamlit UI

## 🚀 Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Train ABSA Models
```bash
python scripts/train_all_models_stratified.py
```

### Evaluate and Compare Models
```bash
python scripts/evaluate_all_models.py
python scripts/compare_all_models.py
```

### Start Services
```bash
python src/services/absa_service.py
python src/services/technical_service.py
```

### Run Live Dashboard
```bash
streamlit run dashboard/app.py
```

## 📁 Project Structure
```
src/
├── agents/          # LangGraph trade manager
├── models/          # ABSA classifiers
├── backtesting/     # Simulator & portfolio
├── strategy/        # Decision model & scoring
└── services/        # ABSA & technical services
scripts/             # Training & evaluation
dashboard/           # Streamlit UI
config/              # Model weights & settings
data/                # Datasets & splits
```

## ✨ Key Features

- ✅ Explainable trade decisions with detailed rationale
- ✅ Multi-aspect sentiment analysis (10 dimensions)
- ✅ Ensemble model evaluation & comparison
- ✅ Real-time portfolio simulation
- ✅ Backtesting with Sharpe ratio, drawdown, win rate metrics
- ✅ Clean stratified data splits (zero leakage)

## 📦 Requirements

Python 3.8+, scikit-learn, transformers, torch, pandas, numpy, streamlit

See `requirements.txt` for full dependencies.

### Data Source

- [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) - Sentiment labeled financial news dataset

## 📹 Demo

[Watch EMMTA Trading System Demo](https://youtu.be/WaMz-aRkpdM)

## Interactive Application

[Live app available here](https://emmta-dashboard.onrender.com/)

## 👨‍💻 Authors

- **Barath Sundaram** [bl8329@g.rit.edu](bl8329@g.rit.edu)
- **Kirubhakaran Meenakshi Sundaram** [km1079@g.rit.edu](km1079@g.rit.edu)

---

