"""
Session State
Helper functions for managing session state
"""

from typing import Dict, List
import pandas as pd


class SessionState:
    """Helper class for session state operations"""

    @staticmethod
    def format_decision_summary(result: Dict) -> str:
        """
        Format decision result into readable summary

        Args:
            result: Result dict from SessionManager.process_event()

        Returns:
            Formatted string
        """
        decision = result["decision"]
        trade = result["trade"]

        summary = []

        # Signal and confidence
        summary.append(f"**Signal:** {decision['signal']}")
        summary.append(f"**Confidence:** {decision['confidence']:.1%}")

        # Trade execution
        if trade["executed"]:
            summary.append(
                f"**Action:** {trade['action']} {trade['shares']} shares @ ${trade['price']:.2f}"
            )
            summary.append(f"**Cost:** ${trade['cost']:,.2f}")
        else:
            if decision["signal"] in ["BUY", "SELL"]:
                summary.append(f"**Action:** ⛔ Trade blocked (risk check)")
            else:
                summary.append(f"**Action:** No trade (HOLD signal)")

        # ABSA scores
        absa_detected = [(k, v) for k, v in decision["absa_scores"].items() if v != 0]
        if absa_detected:
            summary.append(f"\n**ABSA Aspects Detected:**")
            for aspect, score in absa_detected:
                emoji = "📈" if score > 0 else "📉"
                sentiment = "Positive" if score > 0 else "Negative"
                summary.append(f"  {emoji} {aspect}: {sentiment}")

        # Technical indicators
        tech = decision.get("technical_indicators", {})
        if tech:
            summary.append(f"\n**Technical Indicators:**")
            if "rsi" in tech:
                summary.append(f"  • RSI: {tech['rsi']:.1f}")
            if "macd" in tech:
                summary.append(f"  • MACD: {tech['macd']:.2f}")

        # Risk check
        if not decision["risk_passed"]:
            summary.append(f"\n⚠️ **Risk check failed** - Trade blocked for safety")

        return "\n".join(summary)

    @staticmethod
    def format_portfolio_summary(state: Dict) -> str:
        """
        Format session state into readable portfolio summary

        Args:
            state: State dict from SessionManager.get_session_state()

        Returns:
            Formatted string
        """
        portfolio = state.get("portfolio", {})
        stats = state.get("stats", {})

        summary = []
        summary.append(f"💰 **Cash:** ${portfolio.get('cash', 0):,.2f}")

        if portfolio.get("positions"):
            summary.append(f"📊 **Positions:**")
            for ticker, shares in portfolio["positions"].items():
                summary.append(f"  • {ticker}: {shares} shares")
        else:
            summary.append(f"📊 **Positions:** None")

        summary.append(f"💼 **Total Value:** ${portfolio.get('value', 0):,.2f}")
        summary.append(f"📈 **P&L:** ${portfolio.get('pnl', 0):,.2f} ({portfolio.get('pnl_pct', 0):.2f}%)")
        summary.append(f"🤝 **Total Trades:** {stats.get('trades_executed', 0)}")

        return "\n".join(summary)

    @staticmethod
    def get_portfolio_history_df(history: List[Dict]) -> pd.DataFrame:
        """
        Convert session history to portfolio DataFrame

        Args:
            history: List of event results

        Returns:
            DataFrame with date and portfolio value
        """
        data = []

        for event in history:
            data.append({"date": event["date"], "value": event["portfolio"]["value"]})

        return pd.DataFrame(data)

    @staticmethod
    def get_trades_df(history: List[Dict]) -> pd.DataFrame:
        """
        Convert session history to trades DataFrame

        Args:
            history: List of event results

        Returns:
            DataFrame with executed trades
        """
        trades = []

        for event in history:
            if event["trade"]["executed"]:
                trades.append(
                    {
                        "date": event["date"],
                        "ticker": event["ticker"],
                        "action": event["trade"]["action"],
                        "shares": event["trade"]["shares"],
                        "price": event["trade"]["price"],
                        "cost": event["trade"]["cost"],
                    }
                )

        return pd.DataFrame(trades)

    @staticmethod
    def get_event_log_df(history: List[Dict]) -> pd.DataFrame:
        """
        Convert session history to event log DataFrame

        Args:
            history: List of event results

        Returns:
            DataFrame with all events and decisions
        """
        events = []

        for result in history:
            events.append(
                {
                    "time": (
                        result["date"].strftime("%H:%M")
                        if hasattr(result["date"], "strftime")
                        else str(result["date"])
                    ),
                    "ticker": result["ticker"],
                    "signal": result["decision"]["signal"],
                    "confidence": f"{result['decision']['confidence']:.0%}",
                    "action": (
                        result["trade"]["action"]
                        if result["trade"]["executed"]
                        else "HOLD"
                    ),
                    "status": (
                        "✅ Executed"
                        if result["trade"]["executed"]
                        else (
                            "⛔ Blocked"
                            if result["decision"]["signal"] != "HOLD"
                            else "➖ No trade"
                        )
                    ),
                }
            )

        return pd.DataFrame(events)


def main():
    """Test session state helpers"""
    print("=" * 70)
    print("SESSION STATE TEST")
    print("=" * 70)

    # Mock result
    result = {
        "date": pd.Timestamp("2024-01-02 09:30:00"),
        "ticker": "AAPL",
        "decision": {
            "signal": "BUY",
            "confidence": 0.65,
            "absa_scores": {"Earnings": 1, "Revenue": 1, "Market_Position": 0},
            "technical_indicators": {"rsi": 45.2, "macd": -1.5},
            "risk_passed": True,
        },
        "trade": {
            "executed": True,
            "action": "BUY",
            "shares": 107,
            "price": 185.50,
            "cost": 19848.50,
        },
        "portfolio": {
            "cash": 80151.50,
            "positions": {"AAPL": 107},
            "value": 100000.00,
            "total_trades": 1,
        },
    }

    print("\n" + "=" * 70)
    print("DECISION SUMMARY")
    print("=" * 70)
    print(SessionState.format_decision_summary(result))

    print("\n" + "=" * 70)
    print("PORTFOLIO SUMMARY")
    print("=" * 70)
    print(SessionState.format_portfolio_summary(result))

    print("\n✅ Session state helpers working!")


if __name__ == "__main__":
    main()
