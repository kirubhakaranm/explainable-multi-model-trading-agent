"""
FinBERT ABSA Classifier
Uses FinBERT for aspect-based sentiment analysis via sentence extraction
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import logging
from typing import Dict, List
import re

logger = logging.getLogger(__name__)


class FinBERTABSAClassifier:
    """
    Aspect-Based Sentiment Analysis using FinBERT

    Approach:
    1. Split news into sentences
    2. Identify sentences mentioning each aspect
    3. Run FinBERT sentiment on relevant sentences
    4. Return -1/0/+1 per aspect
    """

    def __init__(self, confidence_threshold: float = 0.6):
        """
        Initialize FinBERT ABSA classifier

        Args:
            confidence_threshold: Minimum confidence for non-neutral (default 0.6)
        """
        logger.info("Loading FinBERT model...")

        try:
            self.model_name = "ProsusAI/finbert"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
            self.model.eval()

            # Move to GPU if available
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)

            logger.info(f"FinBERT loaded successfully on {self.device}")

        except Exception as e:
            logger.error(f"Failed to load FinBERT: {str(e)}")
            raise

        self.confidence_threshold = confidence_threshold

        # Define aspect keywords for sentence matching
        self.aspect_keywords = {
            "Earnings": [
                "earnings",
                "profit",
                "EPS",
                "net income",
                "bottom line",
                "profitability",
                "profitable",
                "losses",
                "loss",
            ],
            "Revenue": [
                "revenue",
                "sales",
                "income",
                "top line",
                "turnover",
                "receipts",
                "proceeds",
            ],
            "Market_Position": [
                "market share",
                "competition",
                "competitive",
                "leader",
                "market position",
                "industry position",
                "dominance",
                "market leader",
            ],
            "Regulatory_Risk": [
                "regulation",
                "regulatory",
                "compliance",
                "investigation",
                "lawsuit",
                "legal",
                "fine",
                "penalty",
                "scrutiny",
                "probe",
            ],
            "Management": [
                "CEO",
                "executive",
                "management",
                "board",
                "leadership",
                "director",
                "chief",
                "president",
                "chairman",
            ],
            "Acquisitions": [
                "acquisition",
                "merger",
                "buyout",
                "takeover",
                "purchase",
                "acquire",
                "M&A",
                "deal",
                "bought",
            ],
            "Product_Innovation": [
                "product",
                "innovation",
                "launch",
                "new",
                "technology",
                "R&D",
                "research",
                "development",
                "patent",
                "breakthrough",
            ],
            "Operational_Issues": [
                "operations",
                "production",
                "supply chain",
                "manufacturing",
                "efficiency",
                "operational",
                "delay",
                "disruption",
            ],
            "Market_Sentiment": [
                "sentiment",
                "outlook",
                "forecast",
                "expectation",
                "guidance",
                "confidence",
                "optimism",
                "pessimism",
                "mood",
            ],
            "Future_Guidance": [
                "guidance",
                "outlook",
                "forecast",
                "projection",
                "target",
                "expect",
                "anticipate",
                "predict",
                "estimate",
            ],
        }

    def predict_single(self, text: str) -> Dict[str, int]:
        """
        Predict sentiment for each aspect in text

        Args:
            text: News article text

        Returns:
            Dict mapping aspect names to sentiment (-1, 0, or 1)
        """
        if not text or not text.strip():
            logger.warning("Empty text provided")
            return {aspect: 0 for aspect in self.aspect_keywords.keys()}

        # Split into sentences
        sentences = self._split_sentences(text)

        results = {}

        # Analyze each aspect
        for aspect, keywords in self.aspect_keywords.items():
            # Find relevant sentences
            relevant_sentences = self._find_relevant_sentences(sentences, keywords)

            if not relevant_sentences:
                results[aspect] = 0  # Neutral if aspect not mentioned
                continue

            # Combine relevant sentences
            combined_text = " ".join(relevant_sentences)

            # Get FinBERT sentiment
            sentiment = self._get_finbert_sentiment(combined_text)

            # Convert to -1/0/+1
            results[aspect] = self._convert_to_score(sentiment)

            logger.debug(
                f"{aspect}: {sentiment['label']} ({sentiment['score']:.2f}) -> {results[aspect]}"
            )

        return results

    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences (simple regex approach)

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        # Simple sentence splitting
        sentences = re.split(r"[.!?]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def _find_relevant_sentences(
        self, sentences: List[str], keywords: List[str]
    ) -> List[str]:
        """
        Find sentences mentioning aspect keywords

        Args:
            sentences: List of sentences
            keywords: List of keywords for this aspect

        Returns:
            List of relevant sentences
        """
        relevant = []

        for sentence in sentences:
            sentence_lower = sentence.lower()

            # Check if any keyword appears in sentence
            if any(keyword.lower() in sentence_lower for keyword in keywords):
                relevant.append(sentence)

        return relevant

    def _get_finbert_sentiment(self, text: str) -> Dict[str, any]:
        """
        Get FinBERT sentiment prediction

        Args:
            text: Text to analyze

        Returns:
            Dict with 'label' and 'score'
        """
        try:
            # Tokenize
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=512, padding=True
            )

            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Inference
            with torch.no_grad():
                outputs = self.model(**inputs)

            # Get probabilities
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            probs = probs.cpu().numpy()[0]

            # FinBERT labels: [positive, negative, neutral]
            labels = ["positive", "negative", "neutral"]
            max_idx = probs.argmax()

            return {
                "label": labels[max_idx],
                "score": float(probs[max_idx]),
                "all_scores": {
                    "positive": float(probs[0]),
                    "negative": float(probs[1]),
                    "neutral": float(probs[2]),
                },
            }

        except Exception as e:
            logger.error(f"FinBERT inference failed: {str(e)}")
            return {"label": "neutral", "score": 0.5}

    def _convert_to_score(self, sentiment: Dict) -> int:
        """
        Convert FinBERT output to -1/0/+1 score

        Args:
            sentiment: Dict with 'label' and 'score'

        Returns:
            -1 (negative), 0 (neutral), or 1 (positive)
        """
        # If confidence below threshold, return neutral
        if sentiment["score"] < self.confidence_threshold:
            return 0

        # Otherwise return based on label
        mapping = {"positive": 1, "negative": -1, "neutral": 0}

        return mapping.get(sentiment["label"], 0)

    def predict_batch(self, texts: List[str]) -> List[Dict[str, int]]:
        """
        Predict sentiments for multiple texts

        Args:
            texts: List of news texts

        Returns:
            List of aspect sentiment dicts
        """
        return [self.predict_single(text) for text in texts]

    def predict(self, texts: List[str]) -> List[Dict[str, int]]:
        """Alias for predict_batch to satisfy common evaluation APIs."""
        return self.predict_batch(texts)


def main():
    """Test FinBERT ABSA classifier"""
    print("=" * 70)
    print("TESTING FINBERT ABSA CLASSIFIER")
    print("=" * 70)

    # Initialize
    print("\n📦 Loading FinBERT...")
    classifier = FinBERTABSAClassifier(confidence_threshold=0.6)
    print("✅ FinBERT loaded")

    # Test cases
    test_cases = [
        {
            "name": "Positive Earnings",
            "text": "Apple reports strong quarterly earnings with profits up 15% year-over-year, beating analyst expectations.",
        },
        {
            "name": "Negative Regulatory",
            "text": "Tesla faces regulatory investigation over safety concerns. The company denies any wrongdoing.",
        },
        {
            "name": "Mixed Sentiment",
            "text": "Microsoft announces record revenue growth but faces increased regulatory scrutiny in Europe.",
        },
        {
            "name": "Product Innovation",
            "text": "Amazon launches innovative AI-powered product line, expected to revolutionize the market.",
        },
    ]

    # Run tests
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"TEST {i}: {test['name']}")
        print(f"{'='*70}")
        print(f"Text: {test['text'][:100]}...")

        results = classifier.predict_single(test["text"])

        print(f"\n📊 Results:")
        detected_aspects = [
            (aspect, score) for aspect, score in results.items() if score != 0
        ]

        if detected_aspects:
            for aspect, score in detected_aspects:
                emoji = "📈" if score > 0 else "📉"
                sentiment = "Positive" if score > 0 else "Negative"
                print(f"  {emoji} {aspect}: {sentiment} ({score:+d})")
        else:
            print("  ⚪ No aspects detected (all neutral)")

    print(f"\n{'='*70}")
    print("✅ TESTING COMPLETE")
    print(f"{'='*70}\n")
