"""
EMMTA Dashboard
Streamlit dashboard for trading system visualization and analysis
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from pathlib import Path
import sys
import time
import logging
import concurrent.futures

# Add project root to path FIRST
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Then import project modules
from config.settings import settings

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Graceful imports with fallbacks
try:
    from src.agents.trade_manager import TradeManager
except Exception as e:
    logger.error(f"Trade Manager unavailable: {e}")
    TradeManager = None

try:
    from src.backtesting.simulator import BacktestSimulator
except Exception as e:
    logger.error(f"Backtest Simulator unavailable: {e}")
    BacktestSimulator = None

try:
    from src.streaming.session_manager import SessionManager
    from src.streaming.session_state import SessionState
except Exception as e:
    logger.error(f"Session Manager unavailable: {e}")
    SessionManager = None
    SessionState = None

# Page config
st.set_page_config(
    page_title="EMMTA Trading System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .positive {
        color: #00C853;
    }
    .negative {
        color: #D50000;
    }
    .neutral {
        color: #757575;
    }
</style>
""",
    unsafe_allow_html=True,
)


def initialize_session_state():
    """Initialize session state variables with caching"""
    if "trade_manager" not in st.session_state:
        st.session_state.trade_manager = None
    if "backtest_results" not in st.session_state:
        st.session_state.backtest_results = None
    if "absa_mode" not in st.session_state:
        st.session_state.absa_mode = "tfidf_logreg"
    if "cached_models" not in st.session_state:
        st.session_state.cached_models = {}
    if "last_model_time" not in st.session_state:
        st.session_state.last_model_time = {}
    if "comparison_results" not in st.session_state:
        st.session_state.comparison_results = None


# ============ INPUT VALIDATION UTILITIES ============


def validate_ticker(ticker: str) -> tuple[bool, str]:
    """Validate stock ticker format"""
    ticker = ticker.strip().upper()
    if not ticker:
        return False, "Ticker cannot be empty"
    if len(ticker) > 5:
        return False, "Ticker must be 1-5 characters"
    if not ticker.isalpha():
        return False, "Ticker must contain only letters"
    return True, ticker


def validate_news_text(text: str) -> tuple[bool, str]:
    """Validate news text"""
    text = text.strip()
    if not text:
        return False, "News text cannot be empty"
    if len(text) < 10:
        return False, "News text must be at least 10 characters"
    if len(text) > 5000:
        return False, "News text must be less than 5000 characters"
    return True, text


def validate_backtest_params(
    initial_capital: float, commission: float, max_position: float
) -> tuple[bool, str]:
    """Validate backtest parameters"""
    if initial_capital <= 0:
        return False, "Initial capital must be positive"
    if initial_capital > 1e8:
        return False, "Initial capital exceeds maximum (100M)"
    if commission < 0 or commission > 0.1:
        return False, "Commission must be between 0% and 10%"
    if max_position <= 0 or max_position > 1.0:
        return False, "Max position must be between 0% and 100%"
    return True, "Valid"


def validate_csv_columns(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate CSV has required columns"""
    required_cols = {"date", "ticker", "text"}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        return False, f"Missing columns: {', '.join(missing)}"
    return True, "Valid"


# ============ MODEL CACHING UTILITIES ============


@st.cache_resource(ttl=3600)
def get_cached_trade_manager(mode: str) -> TradeManager:
    """Get or create cached trade manager"""
    logger.info(f"Loading TradeManager with mode: {mode}")
    try:
        return TradeManager(absa_mode=mode)
    except Exception as e:
        logger.error(f"Failed to load TradeManager: {e}")
        raise


# ============ SENTIMENT VISUALIZATION ============


def plot_sentiment_distribution(absa_scores: dict) -> go.Figure:
    """Create sentiment distribution chart"""
    aspects = []
    scores = []

    for aspect, score in absa_scores.items():
        if score != 0:
            aspects.append(aspect)
            scores.append(score)

    if not aspects:
        # Return empty figure with message
        fig = go.Figure()
        fig.add_annotation(text="No sentiment detected", showarrow=False)
        return fig

    colors = ["#00C853" if s > 0 else "#D50000" for s in scores]

    fig = go.Figure(
        data=[go.Bar(x=aspects, y=scores, marker=dict(color=colors), text=scores)]
    )
    fig.update_layout(
        xaxis_title="Aspect",
        yaxis_title="Sentiment Score",
        height=300,
        showlegend=False,
    )
    return fig


def render_header():
    """Render dashboard header"""
    st.markdown(
        '<h1 class="main-header">📊 EMMTA Trading System</h1>', unsafe_allow_html=True
    )
    st.markdown(
        '<p style="text-align: center; color: #666;">Explainable Multi-Model Trading Agent</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")


def render_sidebar():
    """Render sidebar with navigation and controls"""
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/stocks.png", width=100)
        st.title("Navigation")

        page = st.radio(
            "Select Page",
            [
                "🏠 Home",
                "📈 Live Trading",
                "🔬 ABSA Comparison",
                "🎬 Live Session",
                "🔄 Backtesting",
                "📊 Analytics",
                "⚙️ Settings",
            ],
            key="navigation_radio",
        )

        st.markdown("---")

        st.subheader("System Status")

        # Check if models are loaded
        try:
            available_count = 0
            if (settings.MODELS_DIR / "model1_tfidf_logreg").exists():
                available_count += 1
            if (settings.MODELS_DIR / "model2_embed_logreg").exists():
                available_count += 1
            if (settings.MODELS_DIR / "model3_embed_svm").exists():
                available_count += 1
            if (settings.MODELS_DIR / "model4_embed_nn_pytorch").exists():
                available_count += 1
            if (settings.MODELS_DIR / "finbert_absa").exists():
                available_count += 1

            if available_count > 0:
                st.success(f"✅ {available_count}/5 Models Available")
            else:
                st.warning("⚠️ No Models Trained")
        except Exception as e:
            st.error("❌ Error checking models")

        # Show current model
        current_mode = st.session_state.get("absa_mode", "tfidf_logreg")
        st.info(f"🤖 Current: {current_mode}")

        st.markdown("---")
        st.caption("EMMTA v1.0 | Phase 4")

    return page


def render_home_page():
    """Render home page with overview"""
    st.header("🏠 System Overview")

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("ABSA Models", "5", help="TF-IDF, Embeddings, NN, FinBERT")

    with col2:
        st.metric("ABSA Aspects", "10", help="Sentiment aspects analyzed")

    with col3:
        st.metric("Active Agents", "4", help="ABSA, Technical, Strategy, Risk")

    with col4:
        st.metric("Best F1 Score", "0.968", help="FinBERT Fine-tuned")

    st.markdown("---")

    # System architecture
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📐 System Architecture")
        st.markdown(
            """
        **Multi-Agent Trading System** with explainable decision-making:
        
        1. **ABSA Agent**: Extracts sentiment from 10 financial aspects
        2. **Technical Agent**: Computes RSI, MACD, SMA indicators
        3. **Strategy Agent**: Weighted probabilistic decision model
        4. **Risk Agent**: Validates trades against risk constraints
        
        **Key Features:**
        - 5 ABSA models (TF-IDF, Embeddings, NN, FinBERT)
        - Fully explainable trade rationales
        - Real-time price data integration
        - Event-driven backtesting
        - Performance metrics (Sharpe, drawdown, win rate)
        """
        )

    with col2:
        st.subheader("🎯 ABSA Models")
        st.markdown("✓ TF-IDF + LogReg (0.967)")
        st.markdown("✓ Embeddings + LogReg (0.902)")
        st.markdown("✓ Embeddings + SVM (0.909)")
        st.markdown("✓ Embeddings + NN (0.960)")
        st.markdown("✓ FinBERT Fine-tuned (0.968)")

    st.markdown("---")

    # Quick stats
    st.subheader("📊 Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            """
        **Traditional ML**
        - TF-IDF + LogReg: 0.967 F1
        - Embeddings + LogReg: 0.902 F1
        - Embeddings + SVM: 0.909 F1
        """
        )

    with col2:
        st.info(
            """
        **Deep Learning**
        - Embeddings + NN: 0.960 F1
        - FinBERT Fine-tuned: 0.968 F1
        - Speed: 2.6ms vs 413ms
        """
        )

    with col3:
        st.info(
            """
        **Trade-offs**
        - Fastest: TF-IDF (0.0ms)
        - Best accuracy: FinBERT (0.968)
        - Balanced: NN (0.960, 2.6ms)
        """
        )


def render_live_trading_page():
    """Render live trading analysis page"""
    st.header("📈 Live Trading Analysis")

    if TradeManager is None:
        st.error("❌ Trade Manager not available. Check imports.")
        return

    current_mode = st.session_state.get("absa_mode", "tfidf_logreg")
    st.info(f"🤖 Using ABSA Model: **{current_mode}** (Change in Settings)")

    # Input form
    with st.form("trading_form", clear_on_submit=False):
        col1, col2 = st.columns(2)

        with col1:
            ticker = st.text_input(
                "Stock Ticker", "AAPL", help="Enter stock symbol (e.g., AAPL, TSLA)"
            )
            date = st.date_input("Trading Date", datetime.now(), help="Select date")

        with col2:
            news_text = st.text_area(
                "News Article",
                "Apple reports strong quarterly earnings with revenue up 20%...",
                height=100,
                help="Enter financial news text (min 10 chars)",
            )

        submitted = st.form_submit_button("🔍 Analyze", use_container_width=True)

    if submitted:
        # Validate inputs
        ticker_valid, ticker_msg = validate_ticker(ticker)
        if not ticker_valid:
            st.error(f"❌ Invalid ticker: {ticker_msg}")
            return

        text_valid, text_msg = validate_news_text(news_text)
        if not text_valid:
            st.error(f"❌ Invalid news text: {text_msg}")
            return

        with st.spinner("Processing trade decision..."):
            try:
                # Get cached trade manager
                if (
                    st.session_state.trade_manager is None
                    or st.session_state.get("_current_mode") != current_mode
                ):
                    try:
                        st.session_state.trade_manager = get_cached_trade_manager(
                            current_mode
                        )
                        st.session_state._current_mode = current_mode
                    except Exception as e:
                        st.error(f"❌ Failed to initialize Trade Manager: {str(e)}")
                        with st.expander("🔍 Debug Info"):
                            st.code(str(e))
                        return

                # Process trade
                state = st.session_state.trade_manager.process_trade(
                    ticker=ticker_msg,
                    date=datetime.combine(date, datetime.min.time()),
                    news_text=news_text,
                )

                # Display results
                st.success("✅ Analysis Complete!")

                # Trade decision
                st.markdown("---")
                st.subheader("🎯 Trade Decision")

                signal = state.get("trade_signal", "UNKNOWN")
                confidence = state.get("confidence", 0)
                trade_score = state.get("trade_score", 0)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Signal", signal)
                with col2:
                    st.metric("Confidence", f"{confidence:.1%}")
                with col3:
                    st.metric("Trade Score", f"{trade_score:.3f}")

                # Rationale
                st.markdown("---")
                st.subheader("📝 Trade Rationale")
                st.info(state.get("rationale", "N/A"))

                # Sentiment breakdown with visualization
                st.markdown("---")
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("💭 Sentiment Analysis")
                    absa_scores = state.get("absa_scores", {})

                    if absa_scores and any(v != 0 for v in absa_scores.values()):
                        # Display chart
                        fig = plot_sentiment_distribution(absa_scores)
                        st.plotly_chart(fig, use_container_width=True)

                        # Display text summary
                        st.markdown("**Detected Aspects:**")
                        for aspect, score in absa_scores.items():
                            if score != 0:
                                emoji = "📈" if score > 0 else "📉"
                                sentiment = "Positive" if score > 0 else "Negative"
                                st.markdown(
                                    f"{emoji} **{aspect}**: {sentiment} ({score:+d})"
                                )
                    else:
                        st.warning("⚠️ No sentiment detected in text")

                with col2:
                    st.subheader("📊 Technical Indicators")
                    tech = state.get("technical_indicators", {})

                    if tech:
                        if "price" in tech:
                            st.metric("Price", f"${tech['price']:.2f}")
                        if "rsi" in tech:
                            st.metric("RSI", f"{tech['rsi']:.2f}")
                        if "macd" in tech:
                            st.metric("MACD", f"{tech['macd']:.2f}")
                        if "sma" in tech:
                            st.metric("SMA (20)", f"{tech['sma']:.2f}")
                    else:
                        st.info("ℹ️ Technical data unavailable (may be live/weekend)")

                # Risk check
                st.markdown("---")
                st.subheader("🛡️ Risk Assessment")
                risk_passed = state.get("risk_check_passed", False)
                risk_warnings = state.get("risk_warnings", [])

                if risk_passed:
                    st.success("✅ Risk Check: PASSED")
                else:
                    st.error("❌ Risk Check: FAILED")
                    if risk_warnings:
                        st.markdown("**Warnings:**")
                        for warning in risk_warnings:
                            st.warning(f"⚠️ {warning}")

            except Exception as e:
                st.error(f"❌ Analysis failed: {str(e)}")
                with st.expander("🔍 Error Details"):
                    import traceback

                    st.code(traceback.format_exc())


def render_settings_page():
    """Render settings page with all 5 ABSA models"""
    st.header("⚙️ Settings")

    st.subheader("🤖 ABSA Model Selection (Stratified)")

    # Check which models are available
    model_status = {
        "tfidf_logreg": False,
        "embed_logreg": False,
        "embed_svm": False,
        "embed_nn": False,
        "finbert_finetuned": False,
    }

    try:
        # Use stratified models (trained on balanced data)
        model1_dir = settings.MODELS_DIR / "model1_tfidf_logreg_stratified"
        model_status["tfidf_logreg"] = model1_dir.exists()

        model2_dir = settings.MODELS_DIR / "model2_embed_logreg_stratified"
        model_status["embed_logreg"] = model2_dir.exists()

        model3_dir = settings.MODELS_DIR / "model3_embed_svm_stratified"
        model_status["embed_svm"] = model3_dir.exists()

        model4_dir = settings.MODELS_DIR / "model4_embed_nn_stratified"
        model_status["embed_nn"] = model4_dir.exists()

        finbert_dir = settings.MODELS_DIR / "finbert_absa"
        model_status["finbert_finetuned"] = finbert_dir.exists()
    except Exception as e:
        st.warning(f"⚠️ Error checking model availability: {str(e)}")

    # Display model availability with stratified performance
    with st.expander("📊 Model Availability (Stratified Dataset)", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Traditional ML:**")
            st.markdown(
                f"{'✅' if model_status['tfidf_logreg'] else '❌'} TF-IDF + LogReg (🏆 F1: 0.967, Speed: 0.0ms)"
            )
            st.markdown(
                f"{'✅' if model_status['embed_logreg'] else '❌'} Embeddings + LogReg (F1: 0.902, Speed: 0.2ms)"
            )
            st.markdown(
                f"{'✅' if model_status['embed_svm'] else '❌'} Embeddings + SVM (F1: 0.909, Speed: 0.8ms)"
            )
        with col2:
            st.markdown("**Deep Learning:**")
            st.markdown(
                f"{'✅' if model_status['embed_nn'] else '❌'} Embeddings + NN (F1: 0.960, Speed: 0.4ms)"
            )
            st.markdown(
                f"{'✅' if model_status['finbert_finetuned'] else '❌'} FinBERT Fine-tuned (F1: 0.968, Speed: 413ms)"
            )

    st.info("Choose which ABSA model to use for sentiment analysis")

    # Available models list
    available_models = []
    model_labels = {}

    if model_status["tfidf_logreg"]:
        available_models.append("tfidf_logreg")
        model_labels["tfidf_logreg"] = (
            "⚡ TF-IDF + LogReg (BEST & FASTEST) - F1: 0.967, Speed: 0.0ms"
        )

    if model_status["embed_logreg"]:
        available_models.append("embed_logreg")
        model_labels["embed_logreg"] = (
            "📊 Embeddings + LogReg (Fast) - F1: 0.902, Speed: 0.2ms"
        )

    if model_status["embed_svm"]:
        available_models.append("embed_svm")
        model_labels["embed_svm"] = (
            "🎯 Embeddings + SVM (Medium) - F1: 0.909, Speed: 0.8ms"
        )

    if model_status["embed_nn"]:
        available_models.append("embed_nn")
        model_labels["embed_nn"] = (
            "🧠 Embeddings + NN (Balanced) - F1: 0.960, Speed: 0.4ms"
        )

    if model_status["finbert_finetuned"]:
        available_models.append("finbert_finetuned")
        model_labels["finbert_finetuned"] = (
            "🏆 FinBERT Fine-tuned (BEST) - F1: 0.968, Speed: 413ms"
        )

    # If no models available, show error
    if not available_models:
        st.error("❌ No trained models found!")
        st.markdown(
            """
        **To train models, run:**
        ```bash
        python scripts/train_all_models.py
        python scripts/train_finbert_absa.py  # For FinBERT
        ```
        """
        )
        return

    # Default index
    default_index = 0
    current_mode = st.session_state.get("absa_mode", "tfidf_logreg")
    if current_mode in available_models:
        default_index = available_models.index(current_mode)

    # Mode selector
    absa_mode = st.radio(
        "ABSA Model",
        available_models,
        index=default_index,
        format_func=lambda x: model_labels[x],
        key="absa_mode_selector",
    )

    # Save to session state
    if "absa_mode" not in st.session_state or st.session_state.absa_mode != absa_mode:
        st.session_state.absa_mode = absa_mode
        st.session_state.trade_manager = None  # Force reload
        st.success(f"✅ Switched to **{absa_mode}** - will apply on next analysis")

    # Show current mode info
    st.markdown("---")
    st.markdown(
        f"**Current Active Model:** `{st.session_state.get('absa_mode', 'tfidf_logreg')}`"
    )

    # Performance comparison
    st.markdown("---")
    st.subheader("📈 Model Performance Comparison")

    comparison_data = {
        "Model": [
            "TF-IDF + LogReg",
            "Embed + LogReg",
            "Embed + SVM",
            "Embed + NN",
            "FinBERT Fine-tuned",
        ],
        "F1 Score": [0.967, 0.902, 0.909, 0.960, 0.968],
        "Speed (ms)": [0.0, 0.3, 1.1, 2.6, 413.1],
        "Status": [
            "✅" if model_status["tfidf_logreg"] else "❌",
            "✅" if model_status["embed_logreg"] else "❌",
            "✅" if model_status["embed_svm"] else "❌",
            "✅" if model_status["embed_nn"] else "❌",
            "✅" if model_status["finbert_finetuned"] else "❌",
        ],
    }

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    # Recommendations
    st.markdown("---")
    st.subheader("💡 Recommendations")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**For Speed:**")
        st.markdown("TF-IDF + LogReg")
        st.caption("0.0ms, 0.967 F1")

    with col2:
        st.markdown("**For Balance:**")
        st.markdown("Embeddings + NN")
        st.caption("2.6ms, 0.960 F1")

    with col3:
        st.markdown("**For Accuracy:**")
        st.markdown("FinBERT Fine-tuned")
        st.caption("413ms, 0.968 F1")


def render_backtesting_page():
    """Render backtesting page"""
    st.header("🔄 Backtesting")

    if BacktestSimulator is None:
        st.error("❌ Backtest Simulator not available. Check imports.")
        return

    st.info("📌 Upload news data CSV with required columns: date, ticker, text")

    # File upload
    uploaded_file = st.file_uploader("Upload News Data (CSV)", type=["csv"])

    if uploaded_file is not None:
        try:
            # Load and validate CSV
            news_data = pd.read_csv(uploaded_file)

            # Validate columns
            cols_valid, cols_msg = validate_csv_columns(news_data)
            if not cols_valid:
                st.error(f"❌ {cols_msg}")
                return

            # Validate date column
            try:
                news_data["date"] = pd.to_datetime(news_data["date"])
            except Exception as e:
                st.error(f"❌ Date conversion failed: {str(e)}")
                return

            # Check for empty rows
            if news_data.isnull().any().any():
                null_counts = news_data.isnull().sum()
                st.warning(
                    f"⚠️ Found {null_counts.sum()} null values. They will be skipped."
                )
                news_data = news_data.dropna()

            if len(news_data) == 0:
                st.error("❌ No valid data after cleaning")
                return

            st.success(f"✅ Loaded {len(news_data)} news articles")

            # Show data preview
            with st.expander("📋 Data Preview"):
                st.dataframe(news_data.head(10))

            # Backtest parameters
            st.subheader("⚙️ Backtest Configuration")

            col1, col2, col3 = st.columns(3)
            with col1:
                initial_capital = st.number_input(
                    "Initial Capital ($)",
                    value=100000,
                    min_value=1000,
                    max_value=int(1e8),
                    step=10000,
                )
            with col2:
                commission_pct = st.number_input(
                    "Commission (%)", value=0.1, min_value=0.0, max_value=10.0, step=0.1
                )
                commission = commission_pct / 100
            with col3:
                max_position_pct = st.number_input(
                    "Max Position (%)", value=20, min_value=1, max_value=100, step=5
                )
                max_position = max_position_pct / 100

            # Validate parameters
            params_valid, params_msg = validate_backtest_params(
                initial_capital, commission, max_position
            )
            if not params_valid:
                st.error(f"❌ {params_msg}")
                return

            # Show configuration summary
            st.info(
                f"""
            📊 **Backtest Configuration:**
            - Initial Capital: ${initial_capital:,.0f}
            - Commission: {commission_pct:.2f}%
            - Max Position: {max_position_pct:.0f}%
            - Articles: {len(news_data)}
            - Date Range: {news_data['date'].min().date()} to {news_data['date'].max().date()}
            """
            )

            if st.button("🚀 Run Backtest", use_container_width=True):
                with st.spinner("Running backtest..."):
                    try:
                        # Get selected model from settings
                        selected_model = st.session_state.get(
                            "absa_mode", "tfidf_logreg"
                        )

                        simulator = BacktestSimulator(
                            initial_capital=initial_capital,
                            commission_rate=commission,
                            max_position_pct=max_position,
                            absa_mode=selected_model,
                        )

                        results = simulator.run_backtest(news_data)
                        st.session_state.backtest_results = results

                        st.success("✅ Backtest Complete!")
                        st.rerun()

                    except Exception as e:
                        st.error(f"❌ Backtest failed: {str(e)}")
                        with st.expander("🔍 Error Details"):
                            import traceback

                            st.code(traceback.format_exc())

        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
            with st.expander("🔍 Debug Info"):
                st.code(str(e))

    # Display results if available
    if st.session_state.backtest_results is not None:
        st.markdown("---")
        st.subheader("📊 Backtest Results")

        results = st.session_state.backtest_results
        metrics = results.get("metrics", {})

        if not metrics:
            st.warning("⚠️ No metrics available in results")
            return

        # Performance metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            total_return = metrics.get("total_return_pct", 0)
            st.metric(
                "Total Return",
                f"{total_return:.2f}%",
                delta=f"{total_return - 0:.2f}%" if total_return != 0 else None,
            )
        with col2:
            sharpe = metrics.get("sharpe_ratio", 0)
            st.metric("Sharpe Ratio", f"{sharpe:.3f}")
        with col3:
            max_dd = metrics.get("max_drawdown", 0)
            st.metric("Max Drawdown", f"{max_dd:.2f}%")
        with col4:
            win_rate = metrics.get("win_rate", 0)
            st.metric("Win Rate", f"{win_rate:.1f}%")

        # Trade history
        st.markdown("---")
        st.subheader("📋 Trade History")
        trades_df = results.get("trades", pd.DataFrame())

        if not trades_df.empty:
            st.dataframe(trades_df, use_container_width=True)

            # Summary stats
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Trades", len(trades_df))
            with col2:
                buy_trades = (
                    len(trades_df[trades_df["action"] == "BUY"])
                    if "action" in trades_df.columns
                    else 0
                )
                st.metric("Buy Trades", buy_trades)
            with col3:
                sell_trades = (
                    len(trades_df[trades_df["action"] == "SELL"])
                    if "action" in trades_df.columns
                    else 0
                )
                st.metric("Sell Trades", sell_trades)
        else:
            st.warning("⚠️ No trades executed. This might indicate:")
            st.markdown(
                """
                - All signals were HOLD
                - Insufficient capital for position sizing
                - Risk checks prevented trades
                Try adjusting backtest parameters or using different news data.
                """
            )

        # Clear results button
        if st.button("🔄 Clear Results"):
            st.session_state.backtest_results = None
            st.rerun()


def render_analytics_page():
    """Render analytics and visualizations"""
    st.header("📊 Advanced Analytics")

    if st.session_state.backtest_results is None:
        st.warning(
            "⚠️ No backtest results available. "
            "Run a backtest on the **Backtesting** page first."
        )
        st.markdown(
            """
        **How to get started:**
        1. Go to the **Backtesting** page
        2. Upload a CSV file with columns: date, ticker, text
        3. Configure backtest parameters
        4. Click **Run Backtest**
        5. Return here to see detailed analytics
        """
        )
        return

    results = st.session_state.backtest_results
    portfolio_df = results.get("portfolio_history", pd.DataFrame())

    if portfolio_df.empty:
        st.warning("⚠️ No portfolio history available")
        return

    # Portfolio value chart
    st.subheader("💰 Portfolio Value Over Time")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=portfolio_df["date"],
            y=portfolio_df["portfolio_value"],
            mode="lines",
            name="Portfolio Value",
            line=dict(color="#1f77b4", width=2),
            fill="tozeroy",
            fillcolor="rgba(31, 119, 180, 0.2)",
        )
    )

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        hovermode="x unified",
        height=400,
        template="plotly_white",
    )

    st.plotly_chart(fig, use_container_width=True)

    # Returns distribution
    st.subheader("📈 Daily Returns Distribution")

    # Calculate returns carefully, handling NaN
    returns = portfolio_df["portfolio_value"].pct_change()
    returns = returns.dropna()

    if len(returns) > 0:
        fig = go.Figure(
            data=[
                go.Histogram(
                    x=returns,
                    nbinsx=30,
                    name="Daily Return",
                    marker_color="#00C853",
                )
            ]
        )
        fig.update_layout(
            xaxis_title="Daily Return (%)",
            yaxis_title="Frequency",
            height=300,
            template="plotly_white",
            showlegend=False,
        )

        st.plotly_chart(fig, use_container_width=True)

        # Returns statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mean Return", f"{returns.mean() * 100:.2f}%")
        with col2:
            st.metric("Std Dev", f"{returns.std() * 100:.2f}%")
        with col3:
            st.metric("Min Return", f"{returns.min() * 100:.2f}%")
        with col4:
            st.metric("Max Return", f"{returns.max() * 100:.2f}%")
    else:
        st.info("ℹ️ Insufficient data for returns distribution (need at least 2 days)")

    # Drawdown chart
    st.markdown("---")
    st.subheader("📉 Drawdown Analysis")

    # Calculate drawdown
    cumulative = (1 + returns).cumprod() if len(returns) > 0 else pd.Series()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max

    if len(drawdown) > 0:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=portfolio_df.iloc[1:]["date"],
                y=drawdown.values * 100,
                fill="tozeroy",
                fillcolor="rgba(213, 0, 0, 0.3)",
                line=dict(color="#D50000", width=2),
                name="Drawdown %",
            )
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            height=300,
            template="plotly_white",
            showlegend=False,
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("ℹ️ Insufficient data for drawdown analysis")

    # Performance metrics summary
    st.markdown("---")
    st.subheader("📈 Performance Summary")

    metrics = results.get("metrics", {})

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Overall Metrics:**")
        st.markdown(f"- Total Return: `{metrics.get('total_return_pct', 0):.2f}%`")
        st.markdown(f"- Sharpe Ratio: `{metrics.get('sharpe_ratio', 0):.3f}`")
        st.markdown(f"- Max Drawdown: `{metrics.get('max_drawdown', 0):.2f}%`")
        st.markdown(f"- Win Rate: `{metrics.get('win_rate', 0):.1f}%`")

    with col2:
        st.markdown("**Risk Metrics:**")
        st.markdown(
            f"- Trades Executed: `{len(results.get('trades', pd.DataFrame()))}`"
        )
        st.markdown(f"- Profit Factor: `{metrics.get('profit_factor', 0):.2f}`")
        st.markdown(f"- Avg Trade P&L: `{metrics.get('avg_trade_pnl', 0):.2f}`")
        st.markdown(f"- Best Trade: `{metrics.get('best_trade_pnl', 0):.2f}`")

    # Trade list
    st.markdown("---")
    st.subheader("📋 Detailed Trade List")

    trades_df = results.get("trades", pd.DataFrame())
    if not trades_df.empty:
        st.dataframe(trades_df, use_container_width=True, hide_index=True)
    else:
        st.info("ℹ️ No trades were executed during backtest")


def render_absa_comparison_page():
    """Compare different ABSA models side-by-side"""
    st.header("🔬 ABSA Model Comparison")

    st.markdown("Compare all available ABSA models on the same news article")

    # Input
    with st.form("comparison_form", clear_on_submit=False):
        ticker = st.text_input("Stock Ticker", "AAPL", help="Ticker for reference only")
        date = st.date_input("Date", datetime.now())
        news_text = st.text_area(
            "News Article",
            "Apple reports strong quarterly earnings with revenue up 15%, but faces regulatory scrutiny over app store policies.",
            height=100,
            help="Enter news text to analyze with all models",
        )
        submitted = st.form_submit_button("🔍 Compare Models", use_container_width=True)

    if submitted:
        # Validate news text
        text_valid, text_msg = validate_news_text(news_text)
        if not text_valid:
            st.error(f"❌ Invalid news text: {text_msg}")
            return

        st.markdown("---")
        st.subheader("📊 Results Comparison")

        # Available models
        modes = [
            ("tfidf_logreg", "⚡ TF-IDF + LogReg"),
            ("embed_logreg", "📊 Embeddings + LogReg"),
            ("embed_svm", "🎯 Embeddings + SVM"),
            # ("embed_nn", "🧠 Embeddings + NN"),
            # ("finbert_finetuned", "🏆 FinBERT Fine-tuned"),
        ]

        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()

        results = []

        def analyze_with_model(mode_key, mode_name):
            """Analyze sentiment with a specific model"""
            try:
                from src.agents.absa_agent import ABSAAgent

                agent = ABSAAgent(model_type=mode_key)
                start = time.time()
                scores = agent.analyze_sentiment(news_text)
                elapsed = time.time() - start

                detected = [(k, v) for k, v in scores.items() if v != 0]

                return {
                    "model": mode_name,
                    "time": elapsed,
                    "detected": len(detected),
                    "scores": scores,
                    "success": True,
                }
            except Exception as e:
                return {
                    "model": mode_name,
                    "time": 0,
                    "detected": 0,
                    "scores": {},
                    "success": False,
                    "error": str(e),
                }

        # Sequential processing with progress updates
        for idx, (mode_key, mode_name) in enumerate(modes):
            status_text.text(f"Processing {mode_name}...")
            progress_bar.progress((idx + 1) / len(modes))

            result = analyze_with_model(mode_key, mode_name)
            results.append(result)

        progress_bar.empty()
        status_text.empty()

        # Store results in session
        st.session_state.comparison_results = results

        # Display results in columns
        cols = st.columns(len(results))

        success_count = sum(1 for r in results if r["success"])
        st.info(f"✅ {success_count}/{len(results)} models analyzed successfully")

        for i, result in enumerate(results):
            with cols[i]:
                st.markdown(f"### {result['model']}")

                if result["success"]:
                    st.metric("Time (s)", f"{result['time']:.3f}")
                    st.metric("Aspects Detected", result["detected"])

                    if result["detected"] > 0:
                        st.markdown("**Detected Sentiment:**")
                        for aspect, score in result["scores"].items():
                            if score != 0:
                                emoji = "📈" if score > 0 else "📉"
                                st.markdown(f"{emoji} {aspect}")
                    else:
                        st.info("No sentiment detected")

                    st.success("✅ Success")
                else:
                    st.error(f"❌ Failed")
                    with st.expander("Error"):
                        st.code(result.get("error", "Unknown error"))

        # Summary visualization
        st.markdown("---")
        st.subheader("⚡ Performance Comparison")

        success_results = [r for r in results if r["success"]]
        if success_results:
            summary_data = {
                "Model": [r["model"].split(" ", 1)[1] for r in success_results],
                "Time (ms)": [r["time"] * 1000 for r in success_results],
                "Aspects": [r["detected"] for r in success_results],
            }
            summary_df = pd.DataFrame(summary_data)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(
                    summary_df,
                    x="Model",
                    y="Time (ms)",
                    title="Inference Speed",
                    color="Time (ms)",
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.bar(
                    summary_df,
                    x="Model",
                    y="Aspects",
                    title="Aspects Detected",
                    color="Aspects",
                )
                st.plotly_chart(fig, use_container_width=True)

        # Download results
        if results:
            csv = pd.DataFrame(
                [
                    {
                        "Model": r["model"],
                        "Success": r["success"],
                        "Time (s)": r.get("time", 0),
                        "Aspects": r.get("detected", 0),
                        "Error": r.get("error", ""),
                    }
                    for r in results
                ]
            ).to_csv(index=False)

            st.download_button(
                label="📥 Download Results CSV",
                data=csv,
                file_name=f"absa_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )


def render_live_session():
    """Render live session page"""
    st.title("🎬 Live Trading Session")
    st.markdown("Simulate realistic trading with sequential news events")

    # Initialize session state variables
    if "session_manager" not in st.session_state:
        st.session_state.session_manager = None
    if "session_active" not in st.session_state:
        st.session_state.session_active = False
    if "session_paused" not in st.session_state:
        st.session_state.session_paused = False
    if "playback_mode" not in st.session_state:
        st.session_state.playback_mode = "Manual"
    if "playback_speed" not in st.session_state:
        st.session_state.playback_speed = 1.0
    if "selected_absa_mode" not in st.session_state:
        st.session_state.selected_absa_mode = "tfidf_logreg"

    # SESSION SETUP
    st.subheader("📋 Session Setup")

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Upload News CSV (date, ticker, text)", type=["csv"], key="session_upload"
        )

    with col2:
        playback_mode = st.radio(
            "Playback Mode",
            ["Manual", "Auto"],
            key="playback_mode_radio",
            horizontal=True,
        )
        st.session_state.playback_mode = playback_mode

    with col3:
        st.session_state.selected_absa_mode = st.selectbox(
            "ABSA Model",
            ["tfidf_logreg", "embed_logreg", "embed_svm"],  # "embed_nn"
            key="absa_mode_select",
        )

    with col4:
        if playback_mode == "Auto":
            speed = st.selectbox(
                "Speed",
                [("1x", 1.0), ("5x", 0.2), ("10x", 0.1), ("Max", 0.01)],
                format_func=lambda x: x[0],
                key="speed_select",
            )
            st.session_state.playback_speed = speed[1]

    # Load CSV and start session
    if uploaded_file is not None:
        try:
            news_df = pd.read_csv(uploaded_file)

            if st.button("▶️ Start Session", type="primary"):
                st.session_state.session_manager = SessionManager(
                    news_df, absa_mode=st.session_state.selected_absa_mode
                )
                st.session_state.session_manager.start_session()
                st.session_state.session_active = True
                st.session_state.session_paused = False
                st.success(
                    f"✅ Session started with {len(news_df)} events using {st.session_state.selected_absa_mode}"
                )
                st.rerun()

        except Exception as e:
            st.error(f"❌ Error loading CSV: {str(e)}")

    # SESSION DISPLAY
    if st.session_state.session_manager is not None:
        session = st.session_state.session_manager
        state = session.get_session_state()

        # Progress bar
        st.progress(state["progress"] / 100, text=f"Progress: {state['progress']:.1f}%")

        # Controls
        st.subheader("🎮 Controls")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if st.button("⏭️ Next Event"):
                if state["progress"] < 100:
                    event = session.get_next_event()
                    if event is not None:
                        result = session.process_event(event)
                        st.rerun()

        with col2:
            if st.button(
                "⏸️ Pause" if not st.session_state.session_paused else "▶️ Resume"
            ):
                st.session_state.session_paused = not st.session_state.session_paused
                st.rerun()

        with col3:
            if st.button("⏩ Skip 5"):
                for _ in range(min(5, state["total_events"] - state["current_index"])):
                    event = session.get_next_event()
                    if event is not None:
                        session.process_event(event)
                st.rerun()

        with col4:
            if st.button("🔄 Reset"):
                session.reset_session()
                st.session_state.session_active = False
                st.rerun()

        # NEWS STREAM
        if len(session.session_history) > 0:
            latest_result = session.session_history[-1]

            st.subheader("📰 Latest Event")

            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown(
                    f"**Event {latest_result['event_index'] + 1} of {state['total_events']}**"
                )
                st.markdown(f"⏰ {latest_result['date'].strftime('%Y-%m-%d %H:%M')}")
                st.markdown(
                    f"🏢 **{latest_result['ticker']}** @ ${latest_result['price']:.2f}"
                )

                # Show news text (truncated)
                news_text = latest_result["event"]["text"]
                st.text_area(
                    "News",
                    news_text[:300] + "..." if len(news_text) > 300 else news_text,
                    height=100,
                    key="news_display",
                    disabled=True,
                )

                # Decision summary
                st.markdown("### 🤖 System Decision")
                st.markdown(SessionState.format_decision_summary(latest_result))

            with col2:
                # Portfolio status
                st.markdown("### 💼 Portfolio")
                st.markdown(SessionState.format_portfolio_summary(state))

        # PORTFOLIO CHART
        if len(session.session_history) > 1:
            st.subheader("📊 Portfolio Value")

            portfolio_df = session.get_portfolio_history()

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=portfolio_df["date"],
                    y=portfolio_df["portfolio_value"],
                    mode="lines+markers",
                    name="Portfolio Value",
                    line=dict(color="#1f77b4", width=2),
                    marker=dict(size=6),
                )
            )

            fig.update_layout(
                title="Portfolio Value Over Time",
                xaxis_title="Date",
                yaxis_title="Value ($)",
                hovermode="x unified",
                height=400,
            )

            st.plotly_chart(fig, use_container_width=True)

        # SESSION LOG
        if len(session.session_history) > 0:
            st.subheader("📋 Event Log")

            log_data = []
            for event in session.session_history:
                log_data.append(
                    {
                        "Event": event["event_index"] + 1,
                        "Date": event["date"].strftime("%Y-%m-%d"),
                        "Ticker": event["ticker"],
                        "Signal": event["decision"]["signal"],
                        "Confidence": f"{event['decision']['confidence']:.1f}%",
                        "Action": (
                            event["trade"]["action"]
                            if event["trade"]["executed"]
                            else "HOLD"
                        ),
                        "Price": f"${event['price']:.2f}" if event["price"] else "N/A",
                    }
                )

            log_df = pd.DataFrame(log_data)
            st.dataframe(log_df, use_container_width=True, height=200)

        # FINAL RESULTS
        if state["progress"] >= 100:
            st.success("🎉 Session Complete!")

            st.subheader("📊 Final Results")

            metrics = session.get_session_metrics()

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Trades", metrics.get("num_trades", 0))
            with col2:
                st.metric("Final Value", f"${metrics.get('final_value', 0):,.2f}")
            with col3:
                st.metric("Return", f"{metrics.get('total_return_pct', 0):.2f}%")
            with col4:
                st.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.3f}")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Max Drawdown", f"{metrics.get('max_drawdown', 0):.2f}%")
            with col2:
                st.metric("Win Rate", f"{metrics.get('win_rate', 0):.1f}%")
            with col3:
                st.metric("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}")
            with col4:
                st.metric(
                    "Buy Trades",
                    len(session.get_trades()[session.get_trades()["action"] == "BUY"]),
                )

            # Export option
            if st.button("📥 Export Session Report"):
                trades_df = session.get_trades()
                csv = trades_df.to_csv(index=False)
                st.download_button(
                    "Download Trades CSV", csv, "session_trades.csv", "text/csv"
                )

        # Auto-advance logic (if in Auto mode and not paused)
        if (
            st.session_state.playback_mode == "Auto"
            and not st.session_state.session_paused
            and state["progress"] < 100
        ):

            time.sleep(st.session_state.playback_speed)

            event = session.get_next_event()
            if event is not None:
                session.process_event(event)
                st.rerun()

    else:
        st.info("👆 Upload a news CSV file and click Start to begin session")

        st.markdown(
            """
        ### How It Works
        
        1. **Upload** a CSV file with columns: `date`, `ticker`, `text`
        2. **Select** an ABSA model (tfidf_logreg, embed_logreg, embed_svm, embed_nn)
        3. **Choose** Manual (step-through) or Auto (continuous) mode
        4. **Watch** as the system processes news events sequentially
        5. **Track** portfolio changes in real-time
        6. **Analyze** final session performance
        
        ### Sample Data
        
        Use `data/raw/news/training_news.csv` to test with 25 pre-written articles.
        
        ### Available Models
        
        - **tfidf_logreg**: TF-IDF + Logistic Regression (F1: 0.967) - Default, Fast
        - **embed_logreg**: Embeddings + Logistic Regression (F1: 0.902) - Fast
        - **embed_svm**: Embeddings + SVM (F1: 0.909) - Medium
        - **embed_nn**: Embeddings + Neural Network (F1: 0.970) - Best Performance
        """
        )


def main():
    """Main dashboard application"""
    initialize_session_state()
    render_header()

    page = render_sidebar()

    # Route to appropriate page - FIXED: Use exact matches
    try:
        if page == "🏠 Home":
            render_home_page()
        elif page == "📈 Live Trading":
            render_live_trading_page()
        elif page == "🔬 ABSA Comparison":
            render_absa_comparison_page()
        elif page == "🎬 Live Session":
            render_live_session()
        elif page == "🔄 Backtesting":
            render_backtesting_page()
        elif page == "📊 Analytics":
            render_analytics_page()
        elif page == "⚙️ Settings":
            render_settings_page()
        else:
            st.error(f"❌ Unknown page: {page}")
    except Exception as e:
        st.error(f"❌ Page rendering error: {str(e)}")
        with st.expander("🔍 Error Details"):
            import traceback

            st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
