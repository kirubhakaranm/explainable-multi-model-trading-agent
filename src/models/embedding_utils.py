"""
Word Embedding Utilities
Load and use pre-trained word embeddings (Word2Vec, GloVe)
"""

import numpy as np
from typing import List, Dict
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class WordEmbeddings:
    """
    Word embeddings utility class
    Supports Word2Vec and GloVe
    """

    def __init__(
        self, model_name: str = "glove-wiki-gigaword-100"
    ):  # "word2vec-google-news-300"
        """
        Initialize word embeddings

        Args:
            model_name: Pre-trained model name
                Options:
                - 'word2vec-google-news-300' (3.6GB, 3M words)
                - 'glove-wiki-gigaword-300' (376MB, 400K words)
                - 'glove-twitter-200' (104MB, 1.2M words)
        """
        self.model_name = model_name
        self.model = None
        self.embedding_dim = None

        logger.info(f"Loading embeddings: {model_name}")
        self._load_model()

    def _load_model(self):
        """Load pre-trained embeddings (check cache first)"""
        import time

        try:
            # Step 1: Check for cached embeddings
            cache_dir = (
                Path(__file__).parent.parent.parent / "data" / "embeddings_cache"
            )
            cache_file = cache_dir / f"{self.model_name}.pkl"

            if cache_file.exists():
                logger.info(f"📦 Loading from cache: {cache_file}")
                logger.info(
                    f"   File size: {cache_file.stat().st_size / 1024 / 1024:.0f}MB"
                )
                logger.info("   ⏳ Loading (this may take 30-60 seconds)...")

                import pickle

                start_load = time.time()

                with open(cache_file, "rb") as f:
                    self.model = pickle.load(f)

                load_time = time.time() - start_load
                self.embedding_dim = self.model.vector_size

                logger.info(f"   ✅ Loaded in {load_time:.1f}s")
                logger.info(
                    f"✅ Loaded {self.model_name} from cache ({self.embedding_dim}d)"
                )
                return

            # Step 2: If no cache, download and save
            logger.info(f"⏳ No cache found. Downloading {self.model_name}...")
            logger.info("   This will take 5-15 minutes on first run")
            logger.info(
                "   Downloading/loading embeddings (first time, then cached for future use)..."
            )

            import gensim.downloader as api

            start_download = time.time()
            self.model = api.load(self.model_name)
            download_time = time.time() - start_download

            self.embedding_dim = self.model.vector_size

            logger.info(f"   ✅ Downloaded in {download_time:.1f}s")
            logger.info("   💾 Caching to disk (1-2 minutes)...")

            start_save = time.time()

            # Save to cache
            cache_dir.mkdir(parents=True, exist_ok=True)
            import pickle

            with open(cache_file, "wb") as f:
                pickle.dump(self.model, f)

            save_time = time.time() - start_save

            logger.info(f"   ✅ Cached in {save_time:.1f}s")
            logger.info(
                f"✅ Loaded {self.model_name} ({self.embedding_dim}d) and cached for future use"
            )

        except Exception as e:
            logger.error(f"Failed to load embeddings: {str(e)}")
            logger.info("Falling back to random embeddings")
            self.embedding_dim = 300
            self.model = None

    def get_word_vector(self, word: str) -> np.ndarray:
        """
        Get vector for a single word

        Args:
            word: Input word

        Returns:
            Vector of shape (embedding_dim,)
        """
        if self.model is None:
            # Random fallback
            return np.random.randn(self.embedding_dim)

        try:
            return self.model[word.lower()]
        except KeyError:
            # Word not in vocabulary - return zeros
            return np.zeros(self.embedding_dim)

    def get_sentence_vector(self, text: str, method: str = "mean") -> np.ndarray:
        """
        Get vector for sentence by aggregating word vectors

        Args:
            text: Input text
            method: Aggregation method ('mean', 'max', 'sum')

        Returns:
            Vector of shape (embedding_dim,)
        """
        # Tokenize
        words = text.lower().split()

        if not words:
            return np.zeros(self.embedding_dim)

        # Get vectors for all words
        vectors = []
        for word in words:
            vec = self.get_word_vector(word)
            if not np.all(vec == 0):  # Skip unknown words
                vectors.append(vec)

        if not vectors:
            return np.zeros(self.embedding_dim)

        vectors = np.array(vectors)

        # Aggregate
        if method == "mean":
            return np.mean(vectors, axis=0)
        elif method == "max":
            return np.max(vectors, axis=0)
        elif method == "sum":
            return np.sum(vectors, axis=0)
        else:
            raise ValueError(f"Unknown method: {method}")

    def get_batch_vectors(self, texts: List[str], method: str = "mean") -> np.ndarray:
        """
        Get vectors for batch of texts

        Args:
            texts: List of text strings
            method: Aggregation method

        Returns:
            Array of shape (n_texts, embedding_dim)
        """
        return np.array([self.get_sentence_vector(text, method) for text in texts])


class EmbeddingCache:
    """Cache for embedding vectors to speed up repeated access"""

    def __init__(self, embeddings: WordEmbeddings):
        self.embeddings = embeddings
        self.cache: Dict[str, np.ndarray] = {}

    def get_vector(self, text: str, method: str = "mean") -> np.ndarray:
        """Get vector with caching"""
        key = f"{text}_{method}"

        if key not in self.cache:
            self.cache[key] = self.embeddings.get_sentence_vector(text, method)

        return self.cache[key]

    def get_batch_vectors(self, texts: List[str], method: str = "mean") -> np.ndarray:
        """Get batch vectors with caching"""
        return np.array([self.get_vector(text, method) for text in texts])

    def clear_cache(self):
        """Clear the cache"""
        self.cache.clear()


def download_embeddings(model_name: str = "glove-wiki-gigaword-100"):
    """
    Pre-download embeddings for offline use

    Args:
        model_name: Model to download
    """
    print(f"\nðŸ“¦ Downloading {model_name}...")
    print("   This may take several minutes...")

    try:
        model = api.load(model_name)
        print(f"âœ… Downloaded successfully!")
        print(f"   Vocabulary size: {len(model)}")
        print(f"   Embedding dim: {model.vector_size}")

    except Exception as e:
        print(f"âŒ Download failed: {str(e)}")


def main():
    """Test word embeddings"""

    print("\n" + "=" * 70)
    print("WORD EMBEDDINGS TEST")
    print("=" * 70)

    # Test with smaller GloVe model
    print("\nðŸ“¦ Loading embeddings (GloVe 100d)...")
    embeddings = WordEmbeddings("glove-wiki-gigaword-100")

    # Test single word
    print("\nðŸ”¤ Single word test:")
    word = "earnings"
    vec = embeddings.get_word_vector(word)
    print(f"   '{word}' â†’ vector shape: {vec.shape}")
    print(f"   First 5 dims: {vec[:5]}")

    # Test sentence
    print("\nðŸ“ Sentence test:")
    text = "Apple reports strong earnings growth"
    vec = embeddings.get_sentence_vector(text, method="mean")
    print(f"   '{text}'")
    print(f"   â†’ vector shape: {vec.shape}")
    print(f"   â†’ First 5 dims: {vec[:5]}")

    # Test batch
    print("\nðŸ“š Batch test:")
    texts = [
        "Apple reports strong earnings",
        "Tesla faces production challenges",
        "Microsoft cloud revenue grows",
    ]
    vecs = embeddings.get_batch_vectors(texts)
    print(f"   {len(texts)} texts â†’ array shape: {vecs.shape}")

    # Test cache
    print("\nCache test:")
    cache = EmbeddingCache(embeddings)

    import time

    # First call (no cache)
    start = time.time()
    vec1 = cache.get_vector(text)
    time1 = time.time() - start

    # Second call (cached)
    start = time.time()
    vec2 = cache.get_vector(text)
    time2 = time.time() - start

    print(f"   First call: {time1*1000:.2f}ms")
    print(f"   Cached call: {time2*1000:.2f}ms")
    print(f"   Speedup: {time1/time2:.1f}x")
    print(f"   Cache size: {len(cache.cache)}")

    print("\n" + "=" * 70)
    print("EMBEDDINGS WORKING")
    print("=" * 70)

    print("\nAvailable models:")
    print("   - glove-wiki-gigaword-100 (376MB, recommended)")


if __name__ == "__main__":
    main()
