"""
Risk Agent
Validates trade decisions against risk management rules
FIXED: Added validate() method for TradeManager compatibility
"""

import logging
from pathlib import Path
import sys
from typing import Tuple, List

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

logger = logging.getLogger(__name__)


class RiskAgent:
    """Agent for risk management validation"""

    def __init__(
        self,
        max_position_size: float = 0.2,  # Max 20% of portfolio per position
        min_confidence: float = 0.10,  # Minimum confidence for trades (block threshold)
        warn_confidence: float = 0.15,  # Warn threshold for confidence
        max_portfolio_risk: float = 0.5,  # Max 50% of portfolio at risk
    ):
        """
        Initialize Risk Agent

        Args:
            max_position_size: Maximum position size as fraction of portfolio
            min_confidence: Block threshold for confidence (hard block below this)
            warn_confidence: Warn threshold for confidence (warning between min and warn)
            max_portfolio_risk: Maximum portfolio risk exposure
        """
        self.max_position_size = max_position_size
        self.min_confidence = min_confidence
        self.warn_confidence = warn_confidence
        self.max_portfolio_risk = max_portfolio_risk
        logger.info("Risk Agent initialized")

    def validate(
        self,
        signal: str,
        confidence: float,
        technical_indicators: dict,
        trade_score: float,
    ) -> Tuple[bool, List[str]]:
        """
        Validate trade decision against risk rules

        This is the method called by TradeManager

        Args:
            signal: Trade signal (BUY/SELL/HOLD)
            confidence: Confidence level (0-1)
            technical_indicators: Technical indicators dict
            trade_score: Trade score

        Returns:
            Tuple of (passed: bool, warnings: List[str])
        """
        warnings = []
        risk_check_passed = True

        # Skip risk checks for HOLD signals
        if signal == "HOLD":
            logger.info("HOLD signal - risk checks skipped")
            return True, []

        # Run all risk checks
        checks = [
            self.check_confidence_threshold(confidence),
            self.check_signal_validity(signal, trade_score),
            self.check_extreme_indicators(technical_indicators),
            self.check_diverging_signals(signal, trade_score),
        ]

        for passed, warning in checks:
            if not passed and warning:
                warnings.append(warning)
                risk_check_passed = False

        if not risk_check_passed:
            logger.warning(f"Risk check FAILED: {warnings}")
        else:
            logger.info(f"Risk check PASSED for {signal} signal")

        return risk_check_passed, warnings

    def check_confidence_threshold(self, confidence: float) -> Tuple[bool, str]:
        """
        Check if confidence meets minimum threshold
        - Block if < 10%
        - Warn if 10-15%
        - Pass if > 15%

        Args:
            confidence: Trade confidence level

        Returns:
            Tuple of (passed, warning_message)
        """
        # Hard block below 10%
        if confidence < self.min_confidence:
            return (
                False,
                f"❌ BLOCKED: Confidence {confidence:.2%} below hard minimum {self.min_confidence:.2%}",
            )
        
        # Warn between 10-15%
        if confidence < self.warn_confidence:
            return (
                True,
                f"⚠️ WARNING: Confidence {confidence:.2%} is low (below {self.warn_confidence:.2%})",
            )
        
        return True, None

    def check_signal_validity(
        self, signal: str, trade_score: float
    ) -> Tuple[bool, str]:
        """
        Validate trade signal matches score

        Args:
            signal: Trade signal (BUY/SELL/HOLD)
            trade_score: Trade score

        Returns:
            Tuple of (passed, warning_message)
        """
        if signal == "BUY" and trade_score < 0:
            return False, "❌ BLOCKED: BUY signal with negative trade score"

        if signal == "SELL" and trade_score > 0:
            return False, "❌ BLOCKED: SELL signal with positive trade score"

        return True, None
    
    def check_diverging_signals(self, signal: str, trade_score: float) -> Tuple[bool, str]:
        """
        Check for diverging signals (allows contrarian trades with warning)
        
        Args:
            signal: Trade signal (BUY/SELL/HOLD)
            trade_score: Trade score
            
        Returns:
            Tuple of (passed, warning_message)
        """
        # Allow contrarian trades but warn about them
        if signal == "BUY" and trade_score < -0.2:
            return True, f"⚠️ WARNING: Contrarian BUY signal with negative score {trade_score:.2f}"
        
        if signal == "SELL" and trade_score > 0.2:
            return True, f"⚠️ WARNING: Contrarian SELL signal with positive score {trade_score:.2f}"
        
        return True, None

    def check_extreme_indicators(self, technical_indicators: dict) -> Tuple[bool, str]:
        """
        Check for extreme technical indicator values
        - RSI: Warn only if > 95 (overbought) or < 5 (oversold)
        - Volume: Warn if < 10k (not blocking)

        Args:
            technical_indicators: Technical indicators

        Returns:
            Tuple of (passed, warning_message)
        """
        warnings = []

        # RSI: Warn only on extreme levels (>95 or <5)
        rsi = technical_indicators.get("rsi")
        if rsi is not None:
            if rsi > 95:
                warnings.append(f"⚠️ WARNING: Extreme overbought RSI: {rsi:.1f}")
            elif rsi < 5:
                warnings.append(f"⚠️ WARNING: Extreme oversold RSI: {rsi:.1f}")

        # Check for very low volume (warn only if < 10k, not blocking)
        volume = technical_indicators.get("volume")
        if volume is not None and volume < 10000:
            warnings.append(f"⚠️ WARNING: Low trading volume: {volume}")

        if warnings:
            return False, "; ".join(warnings)

        return True, None


def main():
    """Test Risk Agent"""
    from datetime import datetime

    print("=" * 60)
    print("TESTING RISK AGENT")
    print("=" * 60)

    agent = RiskAgent()

    # Test case 1: Valid BUY signal
    print("\n" + "=" * 60)
    print("TEST CASE 1: Valid BUY Signal")
    print("=" * 60)

    passed, warnings = agent.validate(
        signal="BUY",
        confidence=0.75,
        technical_indicators={"rsi": 65, "macd": 1.5, "volume": 80000000},
        trade_score=0.6,
    )

    print(f"Signal: BUY")
    print(f"Risk Check: {'✅ PASSED' if passed else '❌ FAILED'}")
    if warnings:
        print(f"Warnings: {warnings}")

    # Test case 2: Low confidence
    print("\n" + "=" * 60)
    print("TEST CASE 2: Low Confidence")
    print("=" * 60)

    passed, warnings = agent.validate(
        signal="BUY",
        confidence=0.10,  # Below threshold
        technical_indicators={"rsi": 60, "macd": 0.5},
        trade_score=0.4,
    )

    print(f"Signal: BUY")
    print(f"Risk Check: {'✅ PASSED' if passed else '❌ FAILED'}")
    if warnings:
        print(f"Warnings: {warnings}")

    # Test case 3: Extreme RSI
    print("\n" + "=" * 60)
    print("TEST CASE 3: Extreme RSI")
    print("=" * 60)

    passed, warnings = agent.validate(
        signal="BUY",
        confidence=0.6,
        technical_indicators={"rsi": 95, "macd": 2.0},  # Extreme overbought
        trade_score=0.5,
    )

    print(f"Signal: BUY")
    print(f"Risk Check: {'✅ PASSED' if passed else '❌ FAILED'}")
    if warnings:
        print(f"Warnings: {warnings}")

    # Test case 4: HOLD signal (should skip checks)
    print("\n" + "=" * 60)
    print("TEST CASE 4: HOLD Signal")
    print("=" * 60)

    passed, warnings = agent.validate(
        signal="HOLD",
        confidence=0.5,
        technical_indicators={},
        trade_score=0.1,
    )

    print(f"Signal: HOLD")
    print(f"Risk Check: {'✅ PASSED' if passed else '❌ FAILED'}")
    print("(HOLD signals skip risk validation)")

    print("\n" + "=" * 60)
    print("✅ TESTING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
