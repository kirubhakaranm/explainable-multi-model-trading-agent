"""
Strategy Agent
Makes trade decisions based on ABSA and technical signals
"""

import logging
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import settings

logger = logging.getLogger(__name__)


class StrategyAgent:
    """Agent for making trade decisions"""

    def __init__(self):
        """Initialize Strategy Agent"""
        # Default weights
        self.aspect_weights = {
            "Earnings": 0.15,
            "Revenue": 0.15,
            "Market_Position": 0.10,
            "Regulatory_Risk": 0.10,
            "Management": 0.08,
            "Acquisitions": 0.08,
            "Product_Innovation": 0.10,
            "Operational_Issues": 0.08,
            "Market_Sentiment": 0.08,
            "Future_Guidance": 0.08,
        }

        self.technical_weight = 0.4  # 40% weight to technical
        self.absa_weight = 0.6  # 60% weight to ABSA

        # Thresholds
        self.buy_threshold = 0.15
        self.sell_threshold = -0.15

        logger.info("Strategy Agent initialized")

    def set_sensitivity(self, sensitivity: str = "medium"):
        """
        Adjust strategy sensitivity to account for neutral-biased ABSA models

        Args:
            sensitivity: "conservative", "medium", "aggressive"
                - conservative: 0.25/-0.25 (fewer trades)
                - medium: 0.15/-0.15 (balanced)
                - aggressive: 0.05/-0.05 (more trades)
        """
        if sensitivity == "conservative":
            self.buy_threshold = 0.25
            self.sell_threshold = -0.25
            logger.info("🟡 Strategy sensitivity: CONSERVATIVE (fewer trades)")
        elif sensitivity == "aggressive":
            self.buy_threshold = 0.05
            self.sell_threshold = -0.05
            logger.info("🔴 Strategy sensitivity: AGGRESSIVE (more trades)")
        else:  # medium
            self.buy_threshold = 0.15
            self.sell_threshold = -0.15
            logger.info("🟢 Strategy sensitivity: MEDIUM (balanced)")

    def calculate_absa_score(self, absa_scores: dict) -> float:
        """
        Calculate weighted ABSA score with neutral-bias adjustment

        When models are biased toward neutral (95% neutral in training):
        - Weight positive/negative signals more heavily
        - Use aspect consensus for stronger signals
        - Account for absence of negative signals as positive

        Args:
            absa_scores: Dictionary of aspect scores (-1, 0, 1)

        Returns:
            Weighted ABSA score
        """
        if not absa_scores:
            return 0.0

        total_score = 0.0
        total_weight = 0.0
        non_neutral_count = 0

        for aspect, score in absa_scores.items():
            weight = self.aspect_weights.get(aspect, 0.0)

            if score != 0:
                weight *= 1.5  # 50% boost for positive/negative signals
                non_neutral_count += 1

            total_score += score * weight
            total_weight += weight

        if total_weight == 0:
            return 0.0

        weighted_score = total_score / total_weight

        # Amplify small non-zero signals slightly
        # When models are neutral-biased, even small signals are significant
        if non_neutral_count > 0 and abs(weighted_score) < 0.3:
            weighted_score *= 1.2  # Amplify weak signals by 20%

        return weighted_score

    def calculate_technical_score(self, technical_indicators: dict) -> float:
        """
        Calculate technical score from indicators

        Args:
            technical_indicators: Dictionary of technical indicators

        Returns:
            Technical score (-1 to 1)
        """
        if not technical_indicators:
            return 0.0

        score = 0.0
        count = 0

        # RSI scoring
        rsi = technical_indicators.get("rsi")
        if rsi is not None:
            if rsi > 70:
                score -= 0.5  # Overbought
            elif rsi < 30:
                score += 0.5  # Oversold
            else:
                score += (50 - rsi) / 100  # Neutral zone
            count += 1

        # MACD scoring
        macd = technical_indicators.get("macd")
        if macd is not None:
            # Normalize MACD (assume range -5 to 5)
            score += max(-1, min(1, macd / 5))
            count += 1

        # SMA crossover
        price = technical_indicators.get("price")
        sma_20 = technical_indicators.get("sma_20")
        sma_50 = technical_indicators.get("sma_50")

        if price and sma_20 and sma_50:
            if price > sma_20 > sma_50:
                score += 0.5  # Bullish
            elif price < sma_20 < sma_50:
                score -= 0.5  # Bearish
            count += 1

        if count == 0:
            return 0.0

        return score / count

    def decide(self, absa_scores: dict, technical_indicators: dict) -> dict:
        """
        Make trade decision based on ABSA and technical signals

        Adaptive weighting: When ABSA signals are weak (neutral-biased models),
        boost technical signal weight to maintain trading activity.

        Args:
            absa_scores: Dictionary of ABSA scores
            technical_indicators: Dictionary of technical indicators

        Returns:
            Dictionary with:
                - signal: "BUY", "SELL", or "HOLD"
                - confidence: float (0-1)
                - score: float (trade score)
                - rationale: str (explanation)
        """
        # Calculate component scores
        absa_score = self.calculate_absa_score(absa_scores)
        technical_score = self.calculate_technical_score(technical_indicators)

        # Adaptive weighting: Boost technical when ABSA is weak
        # If |absa_score| < 0.1 (very neutral), increase technical weight
        absa_weight = self.absa_weight
        technical_weight = self.technical_weight

        if abs(absa_score) < 0.1:  # Very neutral ABSA signal
            # Shift 20% of ABSA weight to technical
            absa_weight = 0.4
            technical_weight = 0.6
            logger.debug("🔄 Adaptive weighting: Technical boosted due to neutral ABSA")
        elif abs(absa_score) < 0.15:  # Weak ABSA signal
            # Shift 10% of ABSA weight to technical
            absa_weight = 0.5
            technical_weight = 0.5
            logger.debug("🔄 Adaptive weighting: Technical slightly boosted")

        # Combine scores with adaptive weights
        trade_score = (absa_weight * absa_score) + (technical_weight * technical_score)

        # Generate signal
        if trade_score >= self.buy_threshold:
            signal = "BUY"
            # Confidence: How far above threshold?
            # min threshold to max score (1.0)
            confidence = (trade_score - self.buy_threshold) / (1.0 - self.buy_threshold)
            confidence = max(
                0.2, min(1.0, confidence)
            )  # Min 20% for trades above threshold

        elif trade_score <= self.sell_threshold:
            signal = "SELL"
            # Confidence: How far below threshold?
            # max threshold to min score (-1.0)
            confidence = (self.sell_threshold - trade_score) / (1.0 - (-1.0))
            confidence = max(
                0.2, min(1.0, confidence)
            )  # Min 20% for trades below threshold

        else:
            signal = "HOLD"
            distance_to_buy = abs(trade_score - self.buy_threshold)
            distance_to_sell = abs(trade_score - self.sell_threshold)
            min_distance = min(distance_to_buy, distance_to_sell)
            # HOLD confidence: Higher when closer to threshold (indecisive)
            confidence = max(0.0, 1.0 - (min_distance / self.buy_threshold))

        # Ensure confidence is in [0, 1]
        confidence = max(0.0, min(1.0, confidence))

        # Generate rationale
        rationale = self.generate_rationale(
            absa_scores, technical_indicators, trade_score, signal
        )

        return {
            "signal": signal,
            "confidence": confidence,
            "score": trade_score,
            "rationale": rationale,
        }

    def generate_rationale(
        self,
        absa_scores: dict,
        technical_indicators: dict,
        trade_score: float,
        signal: str,
    ) -> str:
        """
        Generate human-readable rationale for the trade decision

        Args:
            absa_scores: ABSA sentiment scores
            technical_indicators: Technical indicators
            trade_score: Overall trade score
            signal: Trade signal (BUY/SELL/HOLD)

        Returns:
            Explanation string
        """
        rationale_parts = []

        # ABSA analysis
        positive_aspects = [k for k, v in absa_scores.items() if v > 0]
        negative_aspects = [k for k, v in absa_scores.items() if v < 0]

        if positive_aspects:
            rationale_parts.append(
                f"Positive sentiment in {', '.join(positive_aspects[:3])}"
                + (
                    f" and {len(positive_aspects)-3} more"
                    if len(positive_aspects) > 3
                    else ""
                )
            )

        if negative_aspects:
            rationale_parts.append(
                f"Negative sentiment in {', '.join(negative_aspects[:3])}"
                + (
                    f" and {len(negative_aspects)-3} more"
                    if len(negative_aspects) > 3
                    else ""
                )
            )

        if not positive_aspects and not negative_aspects:
            rationale_parts.append("Neutral sentiment across all aspects")

        # Technical analysis
        rsi = technical_indicators.get("rsi")
        macd = technical_indicators.get("macd")

        if rsi is not None:
            if rsi > 70:
                rationale_parts.append(f"RSI overbought at {rsi:.1f}")
            elif rsi < 30:
                rationale_parts.append(f"RSI oversold at {rsi:.1f}")
            else:
                rationale_parts.append(f"RSI neutral at {rsi:.1f}")

        if macd is not None:
            if macd > 0:
                rationale_parts.append(f"Bullish MACD at {macd:.2f}")
            elif macd < 0:
                rationale_parts.append(f"Bearish MACD at {macd:.2f}")

        # Decision summary
        rationale_parts.append(f"Overall score: {trade_score:.3f}")

        # Signal explanation
        if signal == "BUY":
            rationale_parts.append(
                "Signal: BUY - Positive indicators outweigh negatives"
            )
        elif signal == "SELL":
            rationale_parts.append("Signal: SELL - Negative indicators dominate")
        else:
            rationale_parts.append("Signal: HOLD - Mixed or weak signals")

        return ". ".join(rationale_parts) + "."


def main():
    """Test Strategy Agent"""
    print("=" * 60)
    print("TESTING STRATEGY AGENT")
    print("=" * 60)

    # Initialize agent
    agent = StrategyAgent()

    # Test case 1: Bullish scenario
    print("\n" + "=" * 60)
    print("TEST CASE 1: BULLISH SCENARIO")
    print("=" * 60)

    absa_scores = {
        "Earnings": 1,
        "Revenue": 1,
        "Market_Position": 0,
        "Regulatory_Risk": -1,
        "Management": 1,
        "Acquisitions": 0,
        "Product_Innovation": 1,
        "Operational_Issues": 0,
        "Market_Sentiment": 1,
        "Future_Guidance": 1,
    }

    technical_indicators = {
        "price": 185.50,
        "volume": 82488700,
        "rsi": 65.5,
        "macd": 1.5,
        "sma_20": 183.2,
        "sma_50": 180.5,
    }

    decision = agent.decide(absa_scores, technical_indicators)

    print(f"\n🎯 Trade Signal: {decision['signal']}")
    print(f"📊 Trade Score: {decision['score']:.3f}")
    print(f"💪 Confidence: {decision['confidence']:.2%}")
    print(f"\n📝 Rationale:")
    print(f"   {decision['rationale']}")

    # Test case 2: Bearish scenario
    print("\n" + "=" * 60)
    print("TEST CASE 2: BEARISH SCENARIO")
    print("=" * 60)

    absa_scores2 = {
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

    technical_indicators2 = {"price": 175.20, "rsi": 25.0, "macd": -2.5}

    decision2 = agent.decide(absa_scores2, technical_indicators2)

    print(f"\n🎯 Trade Signal: {decision2['signal']}")
    print(f"📊 Trade Score: {decision2['score']:.3f}")
    print(f"💪 Confidence: {decision2['confidence']:.2%}")
    print(f"\n📝 Rationale:")
    print(f"   {decision2['rationale']}")

    # Test case 3: Neutral scenario
    print("\n" + "=" * 60)
    print("TEST CASE 3: NEUTRAL SCENARIO")
    print("=" * 60)

    absa_scores3 = {aspect: 0 for aspect in settings.ABSA_ASPECTS}
    technical_indicators3 = {"rsi": 50.0, "macd": 0.0}

    decision3 = agent.decide(absa_scores3, technical_indicators3)

    print(f"\n🎯 Trade Signal: {decision3['signal']}")
    print(f"📊 Trade Score: {decision3['score']:.3f}")
    print(f"💪 Confidence: {decision3['confidence']:.2%}")
    print(f"\n📝 Rationale:")
    print(f"   {decision3['rationale']}")

    print("\n" + "=" * 60)
    print("✅ TESTING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
