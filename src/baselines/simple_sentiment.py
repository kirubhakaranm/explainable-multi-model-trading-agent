"""
Simple Sentiment Baselines
TextBlob, VADER, and Random trading strategies for comparison
"""

import logging
from typing import Dict
import random
import numpy as np

logger = logging.getLogger(__name__)


class TextBlobSentiment:
    """Simple sentiment using TextBlob"""

    def __init__(self):
        """Initialize TextBlob sentiment analyzer"""
        try:
            from textblob import TextBlob

            self.TextBlob = TextBlob
            self.available = True
            logger.info("TextBlob sentiment analyzer initialized")
        except ImportError:
            self.available = False
            logger.warning("TextBlob not installed. Install with: pip install textblob")

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using TextBlob

        Args:
            text: Input text

        Returns:
            Dictionary with polarity and subjectivity
        """
        if not self.available:
            return {"polarity": 0.0, "subjectivity": 0.0}

        blob = self.TextBlob(text)

        return {
            "polarity": blob.sentiment.polarity,  # -1 to 1
            "subjectivity": blob.sentiment.subjectivity,  # 0 to 1
        }

    def get_signal(self, text: str) -> tuple:
        """
        Get trading signal from sentiment

        Args:
            text: Input text

        Returns:
            Tuple of (signal, score, confidence)
        """
        sentiment = self.analyze(text)
        polarity = sentiment["polarity"]

        # Simple thresholding
        if polarity > 0.1:
            signal = "BUY"
            score = polarity
            confidence = abs(polarity)
        elif polarity < -0.1:
            signal = "SELL"
            score = polarity
            confidence = abs(polarity)
        else:
            signal = "HOLD"
            score = polarity
            confidence = 0.0

        return signal, score, confidence


class VADERSentiment:
    """Simple sentiment using VADER"""

    def __init__(self):
        """Initialize VADER sentiment analyzer"""
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            self.analyzer = SentimentIntensityAnalyzer()
            self.available = True
            logger.info("VADER sentiment analyzer initialized")
        except ImportError:
            self.available = False
            logger.warning(
                "VADER not installed. Install with: pip install vaderSentiment"
            )

    def analyze(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using VADER

        Args:
            text: Input text

        Returns:
            Dictionary with neg, neu, pos, compound scores
        """
        if not self.available:
            return {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}

        return self.analyzer.polarity_scores(text)

    def get_signal(self, text: str) -> tuple:
        """
        Get trading signal from sentiment

        Args:
            text: Input text

        Returns:
            Tuple of (signal, score, confidence)
        """
        scores = self.analyze(text)
        compound = scores["compound"]

        # VADER compound score is -1 to 1
        if compound >= 0.05:
            signal = "BUY"
            score = compound
            confidence = abs(compound)
        elif compound <= -0.05:
            signal = "SELL"
            score = compound
            confidence = abs(compound)
        else:
            signal = "HOLD"
            score = compound
            confidence = 0.0

        return signal, score, confidence


class RandomTrading:
    """Random trading baseline"""

    def __init__(self, seed: int = 42):
        """
        Initialize random trading

        Args:
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        np.random.seed(seed)
        logger.info(f"Random trading initialized with seed={seed}")

    def get_signal(self, text: str = None) -> tuple:
        """
        Get random trading signal

        Args:
            text: Ignored (for interface compatibility)

        Returns:
            Tuple of (signal, score, confidence)
        """
        # Random choice
        choice = random.random()

        if choice < 0.33:
            signal = "BUY"
            score = random.uniform(0.1, 0.5)
            confidence = random.uniform(0.2, 0.5)
        elif choice < 0.66:
            signal = "SELL"
            score = random.uniform(-0.5, -0.1)
            confidence = random.uniform(0.2, 0.5)
        else:
            signal = "HOLD"
            score = random.uniform(-0.1, 0.1)
            confidence = random.uniform(0.0, 0.2)

        return signal, score, confidence


class BuyAndHold:
    """Buy and hold baseline"""

    def __init__(self):
        """Initialize buy and hold strategy"""
        self.bought = False
        logger.info("Buy and hold strategy initialized")

    def get_signal(self, text: str = None) -> tuple:
        """
        Get buy and hold signal

        Args:
            text: Ignored

        Returns:
            Tuple of (signal, score, confidence)
        """
        if not self.bought:
            self.bought = True
            return "BUY", 1.0, 1.0
        else:
            return "HOLD", 0.0, 1.0

    def reset(self):
        """Reset strategy"""
        self.bought = False


def main():
    """Test sentiment baselines"""

    print("=" * 70)
    print("TESTING SENTIMENT BASELINES")
    print("=" * 70)

    # Test texts
    positive_text = "Apple reports record earnings with strong iPhone sales and optimistic guidance."
    negative_text = (
        "Tesla faces severe challenges with plummeting sales and regulatory issues."
    )
    neutral_text = "Microsoft reports quarterly results that meet analyst expectations."

    texts = [
        ("Positive", positive_text),
        ("Negative", negative_text),
        ("Neutral", neutral_text),
    ]

    # TextBlob
    print("\n" + "=" * 70)
    print("TEXTBLOB SENTIMENT")
    print("=" * 70)

    textblob = TextBlobSentiment()

    if textblob.available:
        for label, text in texts:
            signal, score, confidence = textblob.get_signal(text)
            print(f"\n{label} News:")
            print(f"  Text: {text[:60]}...")
            print(f"  Signal: {signal}")
            print(f"  Score: {score:.3f}")
            print(f"  Confidence: {confidence:.3f}")
    else:
        print("\n⚠️  TextBlob not available")
        print("Install with: pip install textblob")

    # VADER
    print("\n" + "=" * 70)
    print("VADER SENTIMENT")
    print("=" * 70)

    vader = VADERSentiment()

    if vader.available:
        for label, text in texts:
            signal, score, confidence = vader.get_signal(text)
            scores = vader.analyze(text)
            print(f"\n{label} News:")
            print(f"  Text: {text[:60]}...")
            print(
                f"  Scores: pos={scores['pos']:.3f}, neg={scores['neg']:.3f}, compound={scores['compound']:.3f}"
            )
            print(f"  Signal: {signal}")
            print(f"  Confidence: {confidence:.3f}")
    else:
        print("\n⚠️  VADER not available")
        print("Install with: pip install vaderSentiment")

    # Random
    print("\n" + "=" * 70)
    print("RANDOM TRADING")
    print("=" * 70)

    random_trader = RandomTrading()

    print("\n5 Random Signals:")
    for i in range(5):
        signal, score, confidence = random_trader.get_signal()
        print(
            f"  {i+1}. Signal: {signal:4s} | Score: {score:+.3f} | Confidence: {confidence:.3f}"
        )

    # Buy and Hold
    print("\n" + "=" * 70)
    print("BUY AND HOLD")
    print("=" * 70)

    buy_hold = BuyAndHold()

    print("\n5 Signals:")
    for i in range(5):
        signal, score, confidence = buy_hold.get_signal()
        print(f"  {i+1}. Signal: {signal:4s}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
