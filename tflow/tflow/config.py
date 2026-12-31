"""Configuration loading, defaults and validation.

Everything the bot does is driven by a single YAML file (``config.yaml``).
Defaults live here so that a partially written config still produces a sane,
*safe* bot: dry-run on, shorts allowed, small risk per trade.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when the configuration is invalid or unsafe."""


# --------------------------------------------------------------------------- #
# defaults
# --------------------------------------------------------------------------- #

DEFAULT_PARAMS: dict[str, float] = {
    # structure / breakout
    "donchian": 20,
    "range_lookback": 20,
    "bb_period": 20,
    "bb_std": 2.0,
    "kc_period": 20,
    "kc_mult": 1.5,
    "squeeze_lookback": 6,
    # momentum filters
    "atr_period": 14,
    "adx_period": 14,
    "adx_min": 25,
    "volume_mult": 1.5,
    "volume_ma": 20,
    "atr_filter_ratio": 0.5,
    # trend filters
    "trend_ema_fast": 50,
    "trend_ema_slow": 200,
    "rsi_period": 14,
    "rsi_long_min": 50,
    "rsi_short_max": 50,
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "atr_stop_mult": 2.0,
    "tp1_range_mult": 1.5,
    "tp2_range_mult": 3.0,
    "time_exit_bars": 10,
    # funding-rate bot (perpetuals)
    "funding_lookback_days": 30,
    "funding_low_pct": 0.10,
    "funding_high_pct": 0.90,
    "funding_z_entry": 1.0,
    "funding_exit_pct": 0.55,
    "funding_prints_per_day": 3,
    "funding_shorts_enabled": 0.0,
}

DEFAULT_RISK: dict[str, Any] = {
    "start_equity": 10_000.0,
    "risk_per_trade": 0.0125,      # 1.25 % of equity at risk per trade
    "max_leverage": 3.0,
    "hard_stop_pct": 0.05,         # never risk more than 5 % on one trade
    "max_open_positions": 2,
    "min_notional": 10.0,
    "max_notional": 25_000.0,
    "max_daily_trades": 6,
    "tp1_fraction": 0.5,
    "move_stop_to_be_after_tp1": True,
}

DEFAULT_BREAKERS: dict[str, Any] = {
    "daily": 0.03,      # -3 % in a day  -> stop until tomorrow
    "weekly": 0.07,     # -7 % in a week  -> stop until Monday
    "monthly": 0.15,    # -15 % in a month -> full stop, manual reset
    "enabled": True,
}

DEFAULT_COSTS: dict[str, Any] = {
    "fee_pct": 0.0006,             # 0.06 % per side (taker)
    "slippage_pct": 0.0005,        # 0.05 % per fill
    "funding_pct_per_day": 0.0,    # set > 0 to model perp funding
}

DEFAULT_ENGINE: dict[str, Any] = {
    "fill_on": "next_open",
    "warmup_bars": 220,
    "allow_short": True,
}

DEFAULT_LIVE: dict[str, Any] = {
    "poll_seconds": 30,
    "state_dir": "state",
    "log_dir": "logs",
    "report_dir": "reports",
    "dry_run": True,
    "data_source": "ccxt",
    "max_bars_stale": 2,
}

DEFAULT_DATA: dict[str, Any] = {
    "source": "ccxt",              # ccxt | csv | synthetic
    "cache_dir": "data/cache",
    "synthetic_bars": 6_000,
    "synthetic_seed": 42,
}

DEFAULT_VALIDATION: dict[str, Any] = {
    "oos_fraction": 0.3,
    "walk_forward_windows": 4,
    "permutation_runs": 200,
    "monte_carlo_runs": 500,
    "seed": 7,
    "objective": "sharpe",
}

DEFAULT_EXCHANGE: dict[str, Any] = {
    "id": "binance",
    "market_type": "swap",
    "sandbox": False,
    "api_key_env": "TFLOW_API_KEY",
    "secret_env": "TFLOW_API_SECRET",
}

DEFAULT_ALERTS: dict[str, Any] = {
    "telegram_token_env": "TFLOW_TELEGRAM_TOKEN",
    "telegram_chat_env": "TFLOW_TELEGRAM_CHAT",
    "enabled": True,
    "heartbeat_hours": 12,
}


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #


@dataclass
class ExchangeConfig:
    id: str = "binance"
    market_type: str = "swap"
    sandbox: bool = False
    api_key_env: str = "TFLOW_API_KEY"
    secret_env: str = "TFLOW_API_SECRET"

    def credentials(self) -> tuple[str | None, str | None]:
        return os.getenv(self.api_key_env), os.getenv(self.secret_env)


@dataclass
class DataConfig:
    source: str = "ccxt"
    cache_dir: str = "data/cache"
    synthetic_bars: int = 6_000
    synthetic_seed: int = 42


@dataclass
class StrategyConfig:
    name: str = "breakout"
    params: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PARAMS))

    def merged(self, **overrides: float) -> dict[str, float]:
        params = dict(self.params)
        params.update({k: v for k, v in overrides.items() if v is not None})
        return params


@dataclass
class RiskConfig:
    start_equity: float = 10_000.0
    risk_per_trade: float = 0.0125
    max_leverage: float = 3.0
    hard_stop_pct: float = 0.05
    max_open_positions: int = 2
    min_notional: float = 10.0
    max_notional: float = 25_000.0
    max_daily_trades: int = 6
    tp1_fraction: float = 0.5
    move_stop_to_be_after_tp1: bool = True
    #: "fixed" risks the same fraction of equity in every trade; "vol_target"
    #: scales it down when the market is wild, so one position means one size of
    #: surprise. It can only reduce risk, never increase it.
    sizing_mode: str = "fixed"
    vol_target_daily: float = 0.01
    vol_min_mult: float = 0.2
    vol_max_mult: float = 1.0
    #: trailing stop in R multiples (off by default: it changes every backtest)
    trailing_enabled: bool = False
    trailing_after_r: float = 1.0
    trailing_gap_r: float = 0.75

    def validate(self) -> None:
        if not 0 < self.risk_per_trade <= 0.015:
            raise ConfigError("risk_per_trade must be in (0, 0.015] — catalog rule: 1–1.5 %")
        if not 0 < self.hard_stop_pct <= 0.2:
            raise ConfigError("hard_stop_pct must be in (0, 0.2]")
        if not 0 < self.tp1_fraction < 1:
            raise ConfigError("tp1_fraction must be in (0, 1)")
        if self.max_leverage < 1:
            raise ConfigError("max_leverage must be >= 1")
        if self.start_equity <= 0:
            raise ConfigError("start_equity must be positive")
        if self.sizing_mode not in ("fixed", "vol_target"):
            raise ConfigError("risk.sizing_mode must be 'fixed' or 'vol_target'")
        if not 0 < self.vol_target_daily <= 0.1:
            raise ConfigError("risk.vol_target_daily must be in (0, 0.1]")
        if not 0 < self.vol_min_mult <= self.vol_max_mult <= 1.0:
            raise ConfigError("risk.vol_min_mult/max_mult must satisfy 0 < min <= max <= 1")
        if self.trailing_enabled:
            if self.trailing_after_r <= 0:
                raise ConfigError("trailing_after_r must be > 0")
            if not 0 < self.trailing_gap_r < self.trailing_after_r:
                raise ConfigError("trailing_gap_r must be in (0, trailing_after_r) — otherwise the trail locks nothing")


@dataclass
class BreakerConfig:
    daily: float = 0.03
    weekly: float = 0.07
    monthly: float = 0.15
    enabled: bool = True

    def validate(self) -> None:
        if not (0 < self.daily < self.weekly < self.monthly < 1):
            raise ConfigError("circuit breakers must satisfy 0 < daily < weekly < monthly < 1")


@dataclass
class CostConfig:
    #: "market" pays taker + slippage and always fills; "limit" rests an order at
    #: the signal price, pays the maker fee when touched, and simply misses the
    #: trade when it is not. The second is cheaper *and* less honest-looking,
    #: which is exactly why it has to be measured rather than assumed.
    order_type: str = "market"
    fee_pct: float = 0.0006
    maker_fee_pct: float = 0.0002
    limit_offset_pct: float = 0.0
    limit_wait_bars: int = 1
    slippage_pct: float = 0.0005
    #: charge perpetual funding carry while a position is open (catalog-truth:
    #: a long pays when funding is positive). Off means "pretend holding is free",
    #: which is only useful for isolating the effect in an experiment.
    funding_carry: bool = True
    #: flat per-day carry used only when the frame has no funding columns at all
    funding_pct_per_day: float = 0.0

    def validate(self) -> None:
        if self.order_type not in ("market", "limit"):
            raise ConfigError("costs.order_type must be 'market' or 'limit'")
        if not 0 <= self.maker_fee_pct <= self.fee_pct <= 0.01:
            raise ConfigError("costs.maker_fee_pct must be in [0, fee_pct] — a maker fee above taker is a typo")
        if not 0 <= self.limit_offset_pct <= 0.01:
            raise ConfigError("costs.limit_offset_pct must be in [0, 0.01]")
        if not 1 <= self.limit_wait_bars <= 5:
            raise ConfigError("costs.limit_wait_bars must be in [1, 5]")
        if not 0 <= self.slippage_pct <= 0.01:
            raise ConfigError("costs.slippage_pct must be in [0, 0.01]")


@dataclass
class EngineConfig:
    fill_on: str = "next_open"
    warmup_bars: int = 220
    allow_short: bool = True

    def validate(self) -> None:
        if self.fill_on not in ("next_open", "close"):
            raise ConfigError("engine.fill_on must be 'next_open' or 'close'")


@dataclass
class LiveConfig:
    poll_seconds: int = 30
    state_dir: str = "state"
    log_dir: str = "logs"
    report_dir: str = "reports"
    dry_run: bool = True
    data_source: str = "ccxt"
    max_bars_stale: int = 2
    #: bars between checks that the exchange still holds the protective stop
    stop_check_bars: int = 12

    def paths(self, root: Path) -> dict[str, Path]:
        return {
            "state": root / self.state_dir,
            "logs": root / self.log_dir,
            "reports": root / self.report_dir,
        }


@dataclass
class AlertConfig:
    telegram_token_env: str = "TFLOW_TELEGRAM_TOKEN"
    telegram_chat_env: str = "TFLOW_TELEGRAM_CHAT"
    enabled: bool = True
    heartbeat_hours: int = 12


@dataclass
class PortfolioConfig:
    enabled: bool = True
    max_total_risk: float = 0.05
    state_file: str = "state/portfolio.json"
    stale_after_s: int = 900
    max_bots: int = 6

    def validate(self) -> None:
        if not 0 < self.max_total_risk <= 0.10:
            raise ConfigError("portfolio.max_total_risk must be in (0, 0.10] — 5 % is the catalog ceiling")
        if not 0 < self.stale_after_s <= 86_400:
            raise ConfigError("portfolio.stale_after_s must be in (0, 86400]")
        if self.max_bots < 1:
            raise ConfigError("portfolio.max_bots must be >= 1")


@dataclass
class ScalingConfig:
    """The promotion ladder of catalog step 26 (see :mod:`tflow.scaling`)."""

    enabled: bool = True
    state_file: str = "state/scaling.json"
    reports_dir: str = "reports"
    micro_multiplier: float = 0.01
    paper_days: int = 30
    live_days: int = 30
    ramp_factor: float = 1.25

    def validate(self) -> None:
        if not 0 < self.micro_multiplier <= 0.05:
            raise ConfigError("scaling.micro_multiplier must be in (0, 0.05] — 'small' means small")
        if self.paper_days < 0 or self.live_days < 1:
            raise ConfigError("scaling.paper_days must be >= 0 and scaling.live_days >= 1")
        if not 1.0 < self.ramp_factor <= 2.0:
            raise ConfigError("scaling.ramp_factor must be in (1.0, 2.0]")


@dataclass
class ValidationConfig:
    oos_fraction: float = 0.3
    #: parameter combinations tried per walk-forward window. Fixed (not derived
    #: from other budgets) so the same question always gets the same answer.
    wf_max_combos: int = 12
    walk_forward_windows: int = 4
    permutation_runs: int = 200
    monte_carlo_runs: int = 500
    seed: int = 7
    objective: str = "sharpe"


@dataclass
class Config:
    symbols: list[str] = field(default_factory=lambda: ["BTC/USDT"])
    timeframe: str = "1h"
    higher_timeframe: str = "4h"
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    circuit_breakers: BreakerConfig = field(default_factory=BreakerConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    live: LiveConfig = field(default_factory=LiveConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    scaling: ScalingConfig = field(default_factory=ScalingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    path: Path | None = None

    # -- construction ------------------------------------------------------ #

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], path: Path | None = None) -> "Config":
        known_sections = {
            "exchange": ExchangeConfig,
            "data": DataConfig,
            "strategy": StrategyConfig,
            "risk": RiskConfig,
            "circuit_breakers": BreakerConfig,
            "costs": CostConfig,
            "engine": EngineConfig,
            "live": LiveConfig,
            "alerts": AlertConfig,
            "portfolio": PortfolioConfig,
            "scaling": ScalingConfig,
            "validation": ValidationConfig,
        }
        kwargs: dict[str, Any] = {}
        for key in ("symbols", "timeframe", "higher_timeframe"):
            if key in raw:
                kwargs[key] = raw[key]

        for section, klass in known_sections.items():
            section_raw = raw.get(section) or {}
            if not isinstance(section_raw, Mapping):
                raise ConfigError(f"config section '{section}' must be a mapping")
            defaults = {f.name for f in klass.__dataclass_fields__.values()}  # type: ignore[attr-defined]
            unknown = set(section_raw) - defaults
            if unknown:
                raise ConfigError(
                    f"unknown key(s) in section '{section}': {', '.join(sorted(unknown))}"
                )
            if klass is StrategyConfig:
                params = dict(DEFAULT_PARAMS)
                params.update(section_raw.get("params") or {})
                params_unknown = set(params) - set(DEFAULT_PARAMS)
                if params_unknown:
                    raise ConfigError(
                        "unknown strategy param(s): " + ", ".join(sorted(params_unknown))
                    )
                kwargs[section] = StrategyConfig(
                    name=section_raw.get("name", "breakout"), params=params
                )
                continue
            kwargs[section] = klass(**section_raw)

        unknown_top = set(raw) - known_sections.keys() - {"symbols", "timeframe", "higher_timeframe"}
        if unknown_top:
            raise ConfigError(f"unknown top-level key(s): {', '.join(sorted(unknown_top))}")

        cfg = cls(**kwargs)
        cfg.path = path
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        if path is None:
            env_path = os.getenv("TFLOW_CONFIG")
            candidate = Path(env_path) if env_path else Path("config.yaml")
            if not candidate.exists():
                return cls()
            path = candidate
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, Mapping):
            raise ConfigError(f"config file must contain a mapping: {p}")
        return cls.from_mapping(raw, path=p)

    # -- behaviour --------------------------------------------------------- #

    def validate(self) -> None:
        self.risk.validate()
        self.circuit_breakers.validate()
        self.engine.validate()
        self.portfolio.validate()
        self.scaling.validate()
        self.costs.validate()
        if not self.symbols:
            raise ConfigError("at least one symbol is required")
        if self.risk.risk_per_trade * self.risk.max_open_positions > 0.05:
            raise ConfigError(
                "total open risk exceeds 5 % of equity — reduce risk_per_trade or max_open_positions"
            )
        if self.validation.oos_fraction and not 0.1 <= self.validation.oos_fraction <= 0.5:
            raise ConfigError("validation.oos_fraction must be in [0.1, 0.5]")
        if self.live.data_source not in ("ccxt", "csv", "synthetic"):
            raise ConfigError("live.data_source must be ccxt, csv or synthetic")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("path", None)
        return data

    def with_overrides(
        self,
        *,
        symbols: list[str] | None = None,
        timeframe: str | None = None,
        higher_timeframe: str | None = None,
    ) -> "Config":
        clone = Config.from_mapping(self.to_dict(), path=self.path)
        if symbols:
            clone.symbols = symbols
        if timeframe:
            clone.timeframe = timeframe
        if higher_timeframe:
            clone.higher_timeframe = higher_timeframe
        clone.validate()
        return clone


def load_config(path: str | Path | None = None) -> Config:
    """Load ``config.yaml`` (or ``$TFLOW_CONFIG``) and validate it."""
    return Config.load(path)
