"""Reconciliation between the bot's belief and the exchange's book.

These tests exist because the dangerous states are the ones where the two
disagree: a position the bot does not know it has, or a position it believes in
after the exchange already closed it.
"""

from __future__ import annotations

import pytest

from tflow.broker import client_order_id
from tflow.reconcile import local_exposure, reconcile_position, stop_is_gone


def pos(side: str = "long", qty: float = 1.0) -> dict:
    return {"side": side, "qty": qty, "entry": 100.0, "stop": 95.0}


def test_flat_on_both_sides_is_ok():
    res = reconcile_position(None, 0.0)
    assert res.verdict == "ok" and res.resolved_qty == 0.0


def test_matching_long_and_short_are_ok():
    assert reconcile_position(pos("long", 2.0), 2.0).verdict == "ok"
    assert reconcile_position(pos("short", 2.0), -2.0).verdict == "ok"


def test_unknown_exchange_position_halts_instead_of_guessing():
    res = reconcile_position(None, 0.5)
    assert res.verdict == "halt"
    assert res.is_emergency
    assert "knows nothing about" in res.reason
    assert res.resolved_qty == 0.5


def test_phantom_local_position_is_cleared():
    res = reconcile_position(pos("long", 1.0), 0.0)
    assert res.verdict == "clear-local"
    assert res.resolved_qty == 0.0


def test_opposite_direction_halts():
    res = reconcile_position(pos("long", 1.0), -1.0)
    assert res.verdict == "halt"
    assert "opposite" in res.reason


def test_partial_close_adopts_exchange_size():
    res = reconcile_position(pos("long", 3.0), 1.5)
    assert res.verdict == "adopt"
    assert res.resolved_qty == 1.5


def test_tolerance_swallows_float_noise():
    assert reconcile_position(pos("long", 1.0), 1.0 + 1e-12).verdict == "ok"


def test_local_exposure_signs_positions():
    assert local_exposure(pos("long", 2)) == 2
    assert local_exposure(pos("short", 2)) == -2
    assert local_exposure(None) == 0


@pytest.mark.parametrize("status", ["open", "new", "pending", "triggered", "partially_filled"])
def test_live_stop_statuses_are_alive(status):
    assert stop_is_gone(status) is False


@pytest.mark.parametrize("status", ["closed", "canceled", "cancelled", "expired", "rejected"])
def test_dead_stop_statuses_are_gone(status):
    assert stop_is_gone(status) is True


def test_unknown_status_is_treated_as_gone_for_live():
    # an unprotected position is worse than a redundant stop order
    assert stop_is_gone(None) is True
    assert stop_is_gone(None, missing_means_gone=False) is False


def test_client_order_id_is_deterministic_and_exchange_safe():
    a = client_order_id("entry", "BTC/USDT", "buy", "2026-01-01T00:00:00Z")
    b = client_order_id("entry", "BTC/USDT", "buy", "2026-01-01T00:00:00Z")
    assert a == b
    assert a.startswith("tfentry")
    assert 8 <= len(a) <= 36
    assert a.replace("-", "").isalnum()
    # a different intent can never collide with the same id
    assert client_order_id("entry", "ETH/USDT", "buy", "2026-01-01T00:00:00Z") != a
    assert client_order_id("stop", "BTC/USDT", "buy", "2026-01-01T00:00:00Z") != a
