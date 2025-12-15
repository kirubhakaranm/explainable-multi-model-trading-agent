"""
Trade Manager
Orchestrates multi-agent workflow for trading decisions
"""

import sys
from pathlib import Path

# Add project root to path (for standalone execution)
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))

from typing import Dict, Any
from datetime import datetime
import logging

from langgraph.graph import StateGraph, END
from src.agents.schemas import TradingState

logger = logging.getLogger(__name__)


class TradeManager:
    """
    Manages the multi-agent trading workflow with support for all 5 ABSA models

    Supported ABSA models:
    - tfidf_logreg: TF-IDF + LogReg (0.967 F1, 0.0ms)
    - embed_logreg: Embeddings + LogReg (0.902 F1, 0.3ms)
    - embed_svm: Embeddings + SVM (0.909 F1, 1.1ms)
    - embed_nn: Embeddings + NN (0.960 F1, 2.6ms)
    - finbert_finetuned: FinBERT Fine-tuned (0.968 F1, 413ms)

    Backward compatible:
    - logreg -> tfidf_logreg
    - finbert -> finbert_finetuned
    """

    # Model name mapping for backward compatibility
    MODEL_MAPPING = {
        "logreg": "tfidf_logreg",
        "finbert": "finbert_finetuned",
        "finbert_finetuned": "finbert_finetuned",
        "tfidf_logreg": "tfidf_logreg",
        "embed_logreg": "embed_logreg",
        "embed_svm": "embed_svm",
        "embed_nn": "embed_nn",
    }

    def __init__(self, absa_mode: str = "tfidf_logreg"):
        """
        Initialize trade manager

        Args:
            absa_mode: ABSA model to use (see MODEL_MAPPING for options)
        """
        # Map old names to new names
        mapped_mode = self.MODEL_MAPPING.get(absa_mode, absa_mode)

        if absa_mode != mapped_mode:
            logger.warning(f"Deprecated mode '{absa_mode}' mapped to '{mapped_mode}'")

        self.absa_mode = mapped_mode
        logger.info(f"Initializing TradeManager with ABSA mode: {self.absa_mode}")

        # Initialize agents
        from src.agents.technical_agent import TechnicalAgent
        from src.agents.strategy_agent import StrategyAgent
        from src.agents.risk_agent import RiskAgent

        # Initialize ABSA agent (try new unified agent first, fallback to FinBERT agent)
        self.absa_agent = self._initialize_absa_agent()

        self.technical_agent = TechnicalAgent()
        self.strategy_agent = StrategyAgent()
        self.risk_agent = RiskAgent()

        # Build workflow
        self.workflow = self.build_workflow()

    def _initialize_absa_agent(self):
        """
        Initialize the appropriate ABSA agent

        Returns:
            Initialized ABSA agent
        """
        try:
            # Try unified ABSAAgent first
            from src.agents.absa_agent import ABSAAgent

            logger.info(f"Using unified ABSAAgent with model: {self.absa_mode}")
            return ABSAAgent(model_type=self.absa_mode)

        except (ImportError, FileNotFoundError, Exception) as e:
            # Fallback to ABSAAgentFinBERT
            logger.warning(
                f"Unified ABSAAgent not available ({e}), trying ABSAAgentFinBERT"
            )

            try:
                from src.agents.absa_agent_finbert import ABSAAgentFinBERT

                # Map to FinBERT modes
                if self.absa_mode == "finbert_finetuned":
                    mode = "finbert_finetuned"
                elif self.absa_mode in [
                    "tfidf_logreg",
                    "embed_logreg",
                    "embed_svm",
                    "embed_nn",
                ]:
                    mode = "logreg"  # Fallback for traditional models
                    logger.warning(
                        f"Model {self.absa_mode} not supported by ABSAAgentFinBERT, using 'logreg'"
                    )
                else:
                    mode = "logreg"

                return ABSAAgentFinBERT(mode=mode)

            except Exception as e2:
                logger.error(f"Failed to initialize any ABSA agent: {e2}")
                raise RuntimeError(f"No ABSA agent available. Train models first.")

    def build_workflow(self) -> StateGraph:
        """
        Build LangGraph workflow

        Returns:
            Compiled StateGraph
        """
        # Create graph
        workflow = StateGraph(TradingState)

        # Add nodes as FUNCTIONS (not objects)
        workflow.add_node("absa_agent", self._absa_node)
        workflow.add_node("technical_agent", self._technical_node)
        workflow.add_node("strategy_agent", self._strategy_node)
        workflow.add_node("risk_agent", self._risk_node)

        # Define edges
        workflow.set_entry_point("absa_agent")
        workflow.add_edge("absa_agent", "technical_agent")
        workflow.add_edge("technical_agent", "strategy_agent")
        workflow.add_edge("strategy_agent", "risk_agent")
        workflow.add_edge("risk_agent", END)

        # Compile
        return workflow.compile()

    def _absa_node(self, state: TradingState) -> TradingState:
        """
        ABSA agent node (wrapper function)

        Args:
            state: Current trading state

        Returns:
            Updated state with ABSA scores
        """
        logger.info(f"Running ABSA agent ({self.absa_mode})...")

        news_text = state.get("news_text", "")

        if not news_text:
            logger.warning("No news text provided")
            state["absa_scores"] = {}
            return state

        try:
            # Get ABSA scores
            scores = self.absa_agent.analyze_sentiment(news_text)
            state["absa_scores"] = scores

            detected_count = len([s for s in scores.values() if s != 0])
            logger.info(
                f"ABSA detected {detected_count} aspects using {self.absa_mode}"
            )

        except Exception as e:
            logger.error(f"ABSA analysis failed: {e}")
            state["absa_scores"] = {}

        return state

    def _technical_node(self, state: TradingState) -> TradingState:
        """
        Technical agent node (wrapper function)

        Args:
            state: Current trading state

        Returns:
            Updated state with technical indicators
        """
        logger.info("Running Technical agent...")

        ticker = state.get("ticker", "")
        date = state.get("date", datetime.now())

        if not ticker:
            logger.warning("No ticker provided")
            state["technical_indicators"] = {}
            return state

        try:
            # Get technical indicators
            indicators = self.technical_agent.analyze(ticker, date)
            state["technical_indicators"] = indicators

            logger.info(f"Technical analysis complete for {ticker}")

        except Exception as e:
            logger.error(f"Technical analysis failed: {e}")
            state["technical_indicators"] = {}

        return state

    def _strategy_node(self, state: TradingState) -> TradingState:
        """
        Strategy agent node (wrapper function)

        Args:
            state: Current trading state

        Returns:
            Updated state with trade decision
        """
        logger.info("Running Strategy agent...")

        absa_scores = state.get("absa_scores", {})
        technical = state.get("technical_indicators", {})

        try:
            # Generate decision
            decision = self.strategy_agent.decide(absa_scores, technical)

            state["trade_signal"] = decision["signal"]
            state["confidence"] = decision["confidence"]
            state["trade_score"] = decision["score"]
            state["rationale"] = decision["rationale"]

            logger.info(
                f"Strategy decision: {decision['signal']} (confidence: {decision['confidence']:.2%})"
            )

        except Exception as e:
            logger.error(f"Strategy decision failed: {e}")
            state["trade_signal"] = "HOLD"
            state["confidence"] = 0
            state["trade_score"] = 0
            state["rationale"] = f"Error: {str(e)}"

        return state

    def _risk_node(self, state: TradingState) -> TradingState:
        """
        Risk agent node (wrapper function)

        Args:
            state: Current trading state

        Returns:
            Updated state with risk validation
        """
        logger.info("Running Risk agent...")

        signal = state.get("trade_signal", "HOLD")
        confidence = state.get("confidence", 0)
        technical = state.get("technical_indicators", {})
        score = state.get("trade_score", 0)

        try:
            # Validate decision
            risk_passed, warnings = self.risk_agent.validate(
                signal, confidence, technical, score
            )

            state["risk_check_passed"] = risk_passed
            state["risk_warnings"] = warnings

            # Override signal if risk check failed
            if not risk_passed:
                logger.warning(f"Risk check FAILED - Overriding {signal} to HOLD")
                state["trade_signal"] = "HOLD"
            else:
                logger.info("Risk check PASSED")

        except Exception as e:
            logger.error(f"Risk validation failed: {e}")
            state["risk_check_passed"] = False
            state["risk_warnings"] = [str(e)]
            state["trade_signal"] = "HOLD"

        return state

    def process_trade(
        self, ticker: str, date: datetime, news_text: str
    ) -> Dict[str, Any]:
        """
        Process a trade decision

        Args:
            ticker: Stock ticker symbol
            date: Trading date
            news_text: News article text

        Returns:
            Dict with trade decision and details
        """
        logger.info(f"Processing trade for {ticker} on {date} using {self.absa_mode}")

        # Initialize state
        initial_state = TradingState(ticker=ticker, date=date, news_text=news_text)

        # Run workflow
        try:
            final_state = self.workflow.invoke(initial_state)

            # Extract results
            result = {
                "ticker": ticker,
                "date": date,
                "absa_model": self.absa_mode,  # Include model used
                "trade_signal": final_state.get("trade_signal", "HOLD"),
                "confidence": final_state.get("confidence", 0),
                "trade_score": final_state.get("trade_score", 0),
                "rationale": final_state.get("rationale", "No rationale provided"),
                "absa_scores": final_state.get("absa_scores", {}),
                "technical_indicators": final_state.get("technical_indicators", {}),
                "risk_check_passed": final_state.get("risk_check_passed", False),
                "risk_warnings": final_state.get("risk_warnings", []),
            }

            logger.info(f"Trade processing complete: {result['trade_signal']}")

            return result

        except Exception as e:
            logger.error(f"Trade processing failed: {str(e)}")
            return {
                "ticker": ticker,
                "date": date,
                "absa_model": self.absa_mode,
                "trade_signal": "HOLD",
                "confidence": 0,
                "trade_score": 0,
                "rationale": f"Error: {str(e)}",
                "absa_scores": {},
                "technical_indicators": {},
                "risk_check_passed": False,
                "risk_warnings": [str(e)],
            }


def main():
    """Test trade manager with all models"""
    print("=" * 70)
    print("TESTING TRADE MANAGER WITH ALL 5 MODELS")
    print("=" * 70)

    # Test with all 5 models
    models = [
        ("tfidf_logreg", "TF-IDF + LogReg"),
        ("embed_logreg", "Embeddings + LogReg"),
        ("embed_svm", "Embeddings + SVM"),
        ("embed_nn", "Embeddings + NN"),
        ("finbert_finetuned", "FinBERT Fine-tuned"),
    ]

    for mode, name in models:
        print(f"\n{'='*70}")
        print(f"MODEL: {name}")
        print(f"{'='*70}")

        try:
            # Initialize
            manager = TradeManager(absa_mode=mode)

            # Process trade
            result = manager.process_trade(
                ticker="AAPL",
                date=datetime(2024, 1, 15),
                news_text="Apple reports strong quarterly earnings with revenue growth of 15%.",
            )

            print(f"\n📊 Results:")
            print(f"   Model: {result['absa_model']}")
            print(f"   Signal: {result['trade_signal']}")
            print(f"   Confidence: {result['confidence']:.1%}")

            detected = [(k, v) for k, v in result["absa_scores"].items() if v != 0]
            print(f"   ABSA Detected: {len(detected)} aspects")

            if detected[:3]:  # Show first 3
                print(f"\n   Top Aspects:")
                for aspect, score in detected[:3]:
                    emoji = "📈" if score > 0 else "📉"
                    print(f"      {emoji} {aspect}: {score:+d}")

            print(
                f"\n   Risk: {'✅ PASSED' if result['risk_check_passed'] else '❌ FAILED'}"
            )

        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            import traceback

            traceback.print_exc()

    print(f"\n{'='*70}")
    print("✅ TESTING COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
