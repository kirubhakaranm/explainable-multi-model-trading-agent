"""
Decision Model
Weighted probabilistic model for trade decisions
"""

import json
from pathlib import Path
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class DecisionModel:
    """Weighted probabilistic decision model"""

    def __init__(self, weights_path: Path = None):
        """
        Initialize decision model

        Args:
            weights_path: Path to weights configuration file
        """
        self.weights = self.load_weights(weights_path)

    def load_weights(self, weights_path: Path = None) -> Dict:
        """
        Load weight configuration

        Args:
            weights_path: Path to weights file

        Returns:
            Dictionary of weights
        """
        if weights_path and weights_path.exists():
            with open(weights_path, "r") as f:
                weights = json.load(f)
            logger.info(f"Loaded weights from {weights_path}")
        else:
            # Default weights (hand-tuned based on domain knowledge)
            weights = {
                # ABSA aspect weights (sum to 1.0)
                "absa": {
                    "Earnings": 0.20,
                    "Revenue": 0.15,
                    "Market_Position": 0.10,
                    "Regulatory_Risk": 0.10,
                    "Management": 0.08,
                    "Acquisitions": 0.08,
                    "Product_Innovation": 0.10,
                    "Operational_Issues": 0.10,
                    "Market_Sentiment": 0.05,
                    "Future_Guidance": 0.04,
                },
                # Technical indicator weights
                "technical": {"rsi_weight": 0.3, "macd_weight": 0.7},
                # Overall contribution weights
                "contribution": {
                    "absa_contribution": 0.6,  # 60% from sentiment
                    "technical_contribution": 0.4,  # 40% from technical
                },
                # Decision thresholds
                "thresholds": {"buy_threshold": 0.3, "sell_threshold": -0.3},
            }
            logger.info("Using default weights")

        return weights

    def normalize_rsi(self, rsi: float) -> float:
        """
        Normalize RSI to [-1, 1] range

        Args:
            rsi: RSI value (0-100)

        Returns:
            Normalized RSI
        """
        # RSI > 70 is overbought (negative signal)
        # RSI < 30 is oversold (positive signal)
        # RSI = 50 is neutral
        return (50 - rsi) / 50

    def normalize_macd(self, macd: float) -> float:
        """
        Normalize MACD to [-1, 1] range

        Args:
            macd: MACD value

        Returns:
            Normalized MACD
        """
        # Positive MACD is bullish, negative is bearish
        # Clamp to [-5, 5] then normalize
        clamped = max(-5, min(5, macd))
        return clamped / 5

    def calculate_absa_score(self, absa_scores: Dict[str, int]) -> float:
        """
        Calculate weighted ABSA score

        Args:
            absa_scores: Dictionary of aspect sentiments (-1, 0, 1)

        Returns:
            Weighted ABSA score
        """
        score = 0.0
        total_weight = 0.0

        for aspect, sentiment in absa_scores.items():
            if aspect in self.weights["absa"]:
                weight = self.weights["absa"][aspect]
                score += weight * sentiment
                total_weight += weight

        # Normalize by total weight used
        if total_weight > 0:
            score = score / total_weight

        return score

    def calculate_technical_score(
        self, technical_indicators: Dict[str, float]
    ) -> float:
        """
        Calculate weighted technical score

        Args:
            technical_indicators: Dictionary of technical indicators

        Returns:
            Weighted technical score
        """
        rsi = technical_indicators.get("rsi")
        macd = technical_indicators.get("macd")

        score = 0.0
        total_weight = 0.0

        # RSI component
        if rsi is not None:
            rsi_normalized = self.normalize_rsi(rsi)
            rsi_weight = self.weights["technical"]["rsi_weight"]
            score += rsi_weight * rsi_normalized
            total_weight += rsi_weight

        # MACD component
        if macd is not None:
            macd_normalized = self.normalize_macd(macd)
            macd_weight = self.weights["technical"]["macd_weight"]
            score += macd_weight * macd_normalized
            total_weight += macd_weight

        # Normalize by total weight used
        if total_weight > 0:
            score = score / total_weight

        return score

    def calculate_trade_score(
        self, absa_scores: Dict[str, int], technical_indicators: Dict[str, float]
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate overall trade score

        Args:
            absa_scores: ABSA sentiment scores
            technical_indicators: Technical indicators

        Returns:
            Tuple of (trade_score, components_breakdown)
        """
        # Calculate component scores
        absa_score = self.calculate_absa_score(absa_scores)
        technical_score = self.calculate_technical_score(technical_indicators)

        # Weight the components
        absa_weight = self.weights["contribution"]["absa_contribution"]
        tech_weight = self.weights["contribution"]["technical_contribution"]

        trade_score = (absa_weight * absa_score) + (tech_weight * technical_score)

        # Components breakdown for explainability
        components = {
            "absa_score": absa_score,
            "technical_score": technical_score,
            "absa_contribution": absa_weight * absa_score,
            "technical_contribution": tech_weight * technical_score,
        }

        return trade_score, components

    def generate_signal(self, trade_score: float) -> Tuple[str, float]:
        """
        Generate trade signal from score

        Args:
            trade_score: Overall trade score

        Returns:
            Tuple of (signal, confidence)
        """
        buy_threshold = self.weights["thresholds"]["buy_threshold"]
        sell_threshold = self.weights["thresholds"]["sell_threshold"]

        if trade_score >= buy_threshold:
            signal = "BUY"
            # Confidence scales from threshold to 1.0
            confidence = min(1.0, (trade_score - buy_threshold) / (1.0 - buy_threshold))
        elif trade_score <= sell_threshold:
            signal = "SELL"
            # Confidence scales from threshold to -1.0
            confidence = min(
                1.0, (sell_threshold - trade_score) / (1.0 - sell_threshold)
            )
        else:
            signal = "HOLD"
            # Confidence is inverse of distance from thresholds
            distance_to_buy = abs(trade_score - buy_threshold)
            distance_to_sell = abs(trade_score - sell_threshold)
            min_distance = min(distance_to_buy, distance_to_sell)
            confidence = 1.0 - (min_distance / buy_threshold)

        # Ensure confidence is in [0, 1]
        confidence = max(0.0, min(1.0, confidence))

        return signal, confidence


def main():
    """Test decision model"""
    print("=" * 60)
    print("TESTING DECISION MODEL")
    print("=" * 60)

    # Initialize model
    model = DecisionModel()

    # Test case 1: Positive sentiment + bullish technicals
    print("\n" + "=" * 60)
    print("TEST CASE 1: Positive News + Bullish Technicals")
    print("=" * 60)

    absa_scores = {
        "Earnings": 1,
        "Revenue": 1,
        "Market_Position": 0,
        "Regulatory_Risk": 0,
        "Management": 1,
        "Acquisitions": 0,
        "Product_Innovation": 1,
        "Operational_Issues": 0,
        "Market_Sentiment": 1,
        "Future_Guidance": 1,
    }

    technical_indicators = {"rsi": 65, "macd": 1.5}

    trade_score, components = model.calculate_trade_score(
        absa_scores, technical_indicators
    )
    signal, confidence = model.generate_signal(trade_score)

    print(f"\nABSA Score: {components['absa_score']:.3f}")
    print(f"Technical Score: {components['technical_score']:.3f}")
    print(f"Trade Score: {trade_score:.3f}")
    print(f"\n→ Signal: {signal}")
    print(f"→ Confidence: {confidence:.2%}")

    # Test case 2: Negative sentiment + bearish technicals
    print("\n" + "=" * 60)
    print("TEST CASE 2: Negative News + Bearish Technicals")
    print("=" * 60)

    absa_scores = {
        "Earnings": -1,
        "Revenue": -1,
        "Market_Position": 0,
        "Regulatory_Risk": -1,
        "Management": 0,
        "Acquisitions": 0,
        "Product_Innovation": 0,
        "Operational_Issues": -1,
        "Market_Sentiment": -1,
        "Future_Guidance": -1,
    }

    technical_indicators = {"rsi": 25, "macd": -2.0}

    trade_score, components = model.calculate_trade_score(
        absa_scores, technical_indicators
    )
    signal, confidence = model.generate_signal(trade_score)

    print(f"\nABSA Score: {components['absa_score']:.3f}")
    print(f"Technical Score: {components['technical_score']:.3f}")
    print(f"Trade Score: {trade_score:.3f}")
    print(f"\n→ Signal: {signal}")
    print(f"→ Confidence: {confidence:.2%}")

    # Test case 3: Mixed signals
    print("\n" + "=" * 60)
    print("TEST CASE 3: Mixed Signals")
    print("=" * 60)

    absa_scores = {
        "Earnings": 1,
        "Revenue": 1,
        "Market_Position": 0,
        "Regulatory_Risk": -1,
        "Management": 0,
        "Acquisitions": 0,
        "Product_Innovation": 0,
        "Operational_Issues": -1,
        "Market_Sentiment": 0,
        "Future_Guidance": 0,
    }

    technical_indicators = {"rsi": 50, "macd": 0.2}

    trade_score, components = model.calculate_trade_score(
        absa_scores, technical_indicators
    )
    signal, confidence = model.generate_signal(trade_score)

    print(f"\nABSA Score: {components['absa_score']:.3f}")
    print(f"Technical Score: {components['technical_score']:.3f}")
    print(f"Trade Score: {trade_score:.3f}")
    print(f"\n→ Signal: {signal}")
    print(f"→ Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
