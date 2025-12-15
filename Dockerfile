# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (for caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm

# Copy application code
COPY . .

# Download embeddings with timeout and retry
RUN python -c "import socket; socket.setdefaulttimeout(300)" && \
    python scripts/download_embeddings.py || \
    python scripts/download_embeddings.py

# Train ABSA models (adds ~10-15 min to build time)
RUN echo "======================================" && \
    echo "Training ABSA Models in Docker" && \
    echo "======================================" && \
    python scripts/train_all_models_stratified.py && \
    echo "✅ Model training complete" || \
    echo "⚠️  Model training failed - will use neutral sentiments"

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run startup checks and launch dashboard
CMD ["sh", "-c", "python startup.py && streamlit run dashboard/app.py --server.port=8501 --server.address=0.0.0.0"]
