"""Position limits, the three-tier day circuit breaker, the equity hard floor,
the profit lock and the permanent stop.

Exposure is sized by total loss: a binary long can go to zero, so a
position's exposure is what it cost.  Every limit is a fraction of equity.

The breaker's baseline is deliberately *not* raw equity:

    baseline_change = realised_today + sum(qty * (mark - min(fill_price, bid_at_fill)))

Comparing the mark with the bid that stood when we were filled means the
entry spread never shows up as a loss, so a taker fill at the ask cannot trip
the breaker by itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable

from bot.config import Config
from bot.num import D, ZERO

log = logging.getLogger("bot.risk")

BREAKER_NONE = 0
BREAKER_HALVE = 1      # <= -0.08%: new size halved
BREAKER_REDUCE_ONLY = 2  # <= -0.15%: reduce-only, stop tightens to 2.5c
BREAKER_HALT = 3       # <= -0.22%: day halt


@dataclass
class PositionView:
    symbol: str
    qty: Decimal
    avg_cost: Decimal
    baseline_price: Decimal       # sum(q_i * min(fill_i, bid_at_fill_i)) / qty
    max_mark: Decimal
    engine: str = "A"
    purpose: str = "open"
    event_key: str = ""
    cluster_key: str = ""
    mark: Decimal | None = None   # fresh best bid, else venue mark
    opened_at: str | None = None

    @property
    def exposure(self) -> Decimal:
        """Dollars at risk if the contract resolves against us."""
        return self.qty * self.avg_cost

    @property
    def deterioration(self) -> Decimal:
        """Mark versus the fill-time baseline; negative is a loss."""
        if self.mark is None:
            return ZERO
        return self.qty * (self.mark - self.baseline_price)


@dataclass
class Limits:
    per_contract: Decimal
    per_event: Decimal
    per_cluster: Decimal
    total: Decimal
    per_day_new: Decimal

    @classmethod
    def standard(cls, config: Config) -> "Limits":
        return cls(config.limit_per_contract, config.limit_per_event, config.limit_per_cluster,
                   config.limit_total, config.limit_per_day_new)

    @classmethod
    def after_tier3(cls, config: Config) -> "Limits":
        return cls(config.after_tier3_contract, config.limit_per_event, config.limit_per_cluster,
                   config.after_tier3_total, config.limit_per_day_new)


@dataclass
class RiskSnapshot:
    """Everything the breaker needs, all as plain decimals."""
    equity: Decimal
    day_open_equity: Decimal
    realized_today: Decimal
    high_equity: Decimal
    peak_equity: Decimal
    tier3_count: int
    permanent_stop: bool
    locked: bool
    breaker_level: int
    halted: bool
    new_exposure_today: Decimal

    @classmethod
    def fresh(cls, equity: Decimal, **overrides) -> "RiskSnapshot":
        base = dict(equity=equity, day_open_equity=equity, realized_today=ZERO, high_equity=equity,
                    peak_equity=equity, tier3_count=0, permanent_stop=False, locked=False,
                    breaker_level=0, halted=False, new_exposure_today=ZERO)
        base.update(overrides)
        return cls(**base)


@dataclass
class RiskDecision:
    level: int                       # ratcheted day level after this evaluation
    tier3_triggered: bool = False    # this evaluation moved the day to level 3
    hard_floor_hit: bool = False
    permanent_stop_now: bool = False
    lock_profit: bool = False
    baseline_change: Decimal = ZERO
    baseline_pct: Decimal = ZERO
    equity_pct: Decimal = ZERO
    total_drawdown: Decimal = ZERO
    reasons: list[str] = field(default_factory=list)
    stop_override: Decimal | None = None  # tightened protective stop on level 2, else None

    @property
    def new_entries_allowed(self) -> bool:
        return self.level < BREAKER_REDUCE_ONLY and not self.lock_profit and not self.permanent_stop_now

    @property
    def size_multiplier(self) -> Decimal:
        return D("0.5") if self.level == BREAKER_HALVE else (ZERO if self.level >= BREAKER_REDUCE_ONLY else D(1))


class RiskManager:
    def __init__(self, config: Config):
        self.config = config

    # ------------------------------------------------------------ limits
    def limits_for(self, tier3_count: int) -> Limits:
        return Limits.after_tier3(self.config) if tier3_count >= 1 else Limits.standard(self.config)

    def exposures(self, positions: Iterable[PositionView]) -> dict[str, Decimal]:
        per_contract: dict[str, Decimal] = {}
        per_event: dict[str, Decimal] = {}
        per_cluster: dict[str, Decimal] = {}
        total = ZERO
        for p in positions:
            if p.purpose == "micro":
                continue  # Engine C fill-quota micro orders are a few dollars
            e = p.exposure
            per_contract[p.symbol] = per_contract.get(p.symbol, ZERO) + e
            per_event[p.event_key] = per_event.get(p.event_key, ZERO) + e
            per_cluster[p.cluster_key] = per_cluster.get(p.cluster_key, ZERO) + e
            total += e
        return {"contract": per_contract, "event": per_event, "cluster": per_cluster, "total": total}

    def max_notional(self, snapshot: RiskSnapshot, positions: Iterable[PositionView], *, symbol: str,
                     event_key: str, cluster_key: str, size_multiplier: Decimal | None = None,
                     skip_day_cap: bool = False) -> tuple[Decimal, str | None]:
        """Largest allowed cost basis for a new regular position, and the binding limit's name."""
        limits = self.limits_for(snapshot.tier3_count)
        mult = snapshot_size_multiplier(snapshot) if size_multiplier is None else size_multiplier
        ex = self.exposures(positions)
        equity = snapshot.day_open_equity or snapshot.equity
        # every cap as a fraction of equity first, dollars once at the end
        caps = {
            "contract": (limits.per_contract - ex["contract"].get(symbol, ZERO) / equity) * mult,
            "event": (limits.per_event - ex["event"].get(event_key, ZERO) / equity) * mult,
            "cluster": (limits.per_cluster - ex["cluster"].get(cluster_key, ZERO) / equity) * mult,
            "total": (limits.total - ex["total"] / equity) * mult,
        }
        if not skip_day_cap:
            caps["day"] = limits.per_day_new - snapshot.new_exposure_today / equity
        dollars = {name: cap * equity for name, cap in caps.items()}
        allowed = min(dollars.values())
        binding = min(dollars, key=lambda k: (dollars[k], k))
        return (ZERO if allowed <= 0 else allowed), binding

    # ------------------------------------------------------------ breaker
    def baseline_change(self, snapshot: RiskSnapshot, positions: Iterable[PositionView]) -> Decimal:
        return snapshot.realized_today + sum((p.deterioration for p in positions), ZERO)

    @staticmethod
    def level_for(baseline_pct: Decimal) -> int:
        if baseline_pct <= D("-0.0022"):
            return BREAKER_HALT
        if baseline_pct <= D("-0.0015"):
            return BREAKER_REDUCE_ONLY
        if baseline_pct <= D("-0.0008"):
            return BREAKER_HALVE
        return BREAKER_NONE

    def evaluate(self, snapshot: RiskSnapshot, positions: Iterable[PositionView],
                 config: Config | None = None) -> RiskDecision:
        config = config or self.config
        equity = snapshot.equity
        day_open = snapshot.day_open_equity or equity
        peak = max(snapshot.peak_equity, equity)
        high = max(snapshot.high_equity, equity)

        baseline = self.baseline_change(snapshot, positions)
        baseline_pct = baseline / day_open if day_open > 0 else ZERO
        equity_pct = (equity - day_open) / day_open if day_open > 0 else ZERO
        total_dd = (equity / peak - 1) if peak > 0 else ZERO

        raw_level = self.level_for(baseline_pct)
        hard_floor = equity_pct <= -config.hard_floor
        tier3_triggered = False
        if hard_floor and raw_level < BREAKER_HALT:
            raw_level = BREAKER_HALT
        level = max(snapshot.breaker_level, raw_level)  # ratchets within the day
        if level >= BREAKER_HALT and snapshot.breaker_level < BREAKER_HALT:
            tier3_triggered = True

        permanent_now = not snapshot.permanent_stop and total_dd <= -config.permanent_stop_drawdown
        permanent_now = permanent_now or (tier3_triggered and snapshot.tier3_count + 1 >= 2)

        lock_profit = False
        if not snapshot.locked and high - day_open >= config.profit_lock_gain * day_open \
                and high - equity >= config.profit_lock_retrace * day_open:
            lock_profit = True

        reasons = []
        if raw_level >= BREAKER_HALVE:
            reasons.append(f"breaker_level_{raw_level}")
        if hard_floor:
            reasons.append("hard_floor")
        if tier3_triggered:
            reasons.append("tier3")
        if permanent_now:
            reasons.append("permanent_stop")
        if lock_profit:
            reasons.append("profit_lock")
        return RiskDecision(
            level=level, tier3_triggered=tier3_triggered, hard_floor_hit=hard_floor,
            permanent_stop_now=permanent_now, lock_profit=lock_profit, baseline_change=baseline,
            baseline_pct=baseline_pct, equity_pct=equity_pct, total_drawdown=total_dd, reasons=reasons,
            stop_override=config.breaker2_stop_cents if level == BREAKER_REDUCE_ONLY else None,
        )


def snapshot_size_multiplier(snapshot: RiskSnapshot) -> Decimal:
    """Size multiplier implied by the snapshot's ratcheted level."""
    if snapshot.breaker_level >= BREAKER_REDUCE_ONLY or snapshot.halted or snapshot.locked:
        return ZERO
    if snapshot.breaker_level == BREAKER_HALVE:
        return D("0.5")
    return D(1)
