"""TFlow — an emotionless crypto trading bot.

The whole project is built around the RBI loop:

    Research  ->  Backtest  ->  Implement

Nothing in this package places an order unless it has been through a backtest,
a walk-forward validation and a paper-trading run. That is the point: the bot
exists so that no decision is taken emotionally.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
