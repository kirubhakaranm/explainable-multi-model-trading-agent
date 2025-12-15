"""
Strategy Configuration
Tunable parameters for trade decision making
Designed for neutral-biased ABSA models (95% neutral predictions)
"""

# ============================================================================
# SENSITIVITY LEVELS
# ============================================================================
# Adjust these thresholds based on trading frequency desired
# ============================================================================

SENSITIVITY_LEVELS = {
    "conservative": {
        "buy_threshold": 0.25,
        "sell_threshold": -0.25,
        "description": "Few trades, high confidence",
    },
    "medium": {
        "buy_threshold": 0.15,
        "sell_threshold": -0.15,
        "description": "Balanced trading frequency",
    },
    "aggressive": {
        "buy_threshold": 0.05,
        "sell_threshold": -0.05,
        "description": "Many trades, lower confidence",
    },
}

# ============================================================================
# WEIGHT CONFIGURATIONS
# ============================================================================
# Default weights: 60% ABSA, 40% Technical
# ============================================================================

DEFAULT_WEIGHTS = {
    "absa_weight": 0.6,
    "technical_weight": 0.4,
}

# ============================================================================
# ASPECT WEIGHTS
# ============================================================================
# Importance of each financial aspect in decision making
# Total should sum to 1.0
# ============================================================================

ASPECT_WEIGHTS = {
    "Earnings": 0.15,  # Profitability & financial performance
    "Revenue": 0.15,  # Top-line growth
    "Market_Position": 0.10,  # Competitive standing
    "Regulatory_Risk": 0.10,  # Legal/compliance issues
    "Management": 0.08,  # Leadership quality
    "Acquisitions": 0.08,  # M&A activity
    "Product_Innovation": 0.10,  # R&D success
    "Operational_Issues": 0.08,  # Execution problems
    "Market_Sentiment": 0.08,  # Investor perception
    "Future_Guidance": 0.08,  # Forward outlook
}

# ============================================================================
# ABSA SCORE ADJUSTMENTS
# ============================================================================

ABSA_ADJUSTMENTS = {
    "non_zero_weight_boost": 1.5,  # Boost non-neutral signals by 50%
    "weak_signal_amplification": 1.2,  # Amplify weak signals by 20%
    "weak_signal_threshold": 0.3,  # Below this, apply amplification
}

# ============================================================================
# CONFIGURATIONS FOR DIFFERENT SCENARIOS
# ============================================================================

SCENARIOS = {
    "demo": {
        "description": "For demonstrations - generate more trades",
        "sensitivity": "aggressive",
        "absa_weight": 0.4,
        "technical_weight": 0.6,
    },
    "conservative_trading": {
        "description": "Real trading - minimize false signals",
        "sensitivity": "conservative",
        "absa_weight": 0.6,
        "technical_weight": 0.4,
    },
    "research": {
        "description": "Academic research - balanced approach",
        "sensitivity": "medium",
        "absa_weight": 0.6,
        "technical_weight": 0.4,
    },
    "neutral_biased_data": {
        "description": "For 95% neutral ABSA models - RECOMMENDED",
        "sensitivity": "medium",
        "absa_weight": 0.6,  # Technical adaptive boost enabled
        "technical_weight": 0.4,
        "adaptive_weighting": True,
    },
}
