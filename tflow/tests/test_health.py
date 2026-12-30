"""Clock and API-key checks: 'unknown' must never masquerade as 'safe'."""

from __future__ import annotations

import subprocess
import time

import pytest

from tflow.health import (
    CLOCK_TOLERANCE_S,
    check_clock,
    check_key_permissions,
    exchange_offset,
    system_ntp_synchronized,
)


class FakeClock:
    def __init__(self, server_ms):
        self.server_ms = server_ms

    def fetch_time(self):
        if isinstance(self.server_ms, Exception):
            raise self.server_ms
        return self.server_ms


def test_offset_measures_local_lag_in_seconds():
    client = FakeClock(int((time.time() + 5) * 1000))
    assert exchange_offset(client) == pytest.approx(5.0, abs=0.2)


def test_offset_is_none_when_the_exchange_is_unreachable():
    assert exchange_offset(FakeClock(RuntimeError("timeout"))) is None
    assert exchange_offset(FakeClock(None)) is None


def test_synchronized_clock_passes_and_drift_fails():
    good = check_clock(FakeClock(int(time.time() * 1000)))
    assert good.synchronized is True
    assert good.source == "exchange"

    bad = check_clock(FakeClock(int((time.time() + 30) * 1000)))
    assert bad.synchronized is False
    assert bad.offset_s is not None and bad.offset_s > CLOCK_TOLERANCE_S


def test_system_ntp_is_used_when_there_is_no_exchange(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/timedatectl")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="yes\n", stderr=""),
    )
    assert system_ntp_synchronized() is True
    status = check_clock(None)
    assert status.synchronized is True and status.source == "systemd"


def test_no_clock_source_is_unknown_not_ok(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: None)
    status = check_clock(None)
    assert status.synchronized is None
    assert status.source == "unknown"


class FakeKey:
    def __init__(self, payload=None, exc=None):
        self.payload = payload
        self.exc = exc
        self.id = "binance"

    def sapi_get_account_apirestrictions(self):
        if self.exc:
            raise self.exc
        return self.payload


def test_withdrawal_permission_is_read_and_flagged():
    perms = check_key_permissions(
        FakeKey({"enableWithdrawals": True, "enableFutures": True}), "binance"
    )
    assert perms.safe is False
    assert perms.withdrawals_enabled is True


def test_trade_only_key_is_safe():
    perms = check_key_permissions(
        FakeKey({"data": {"enableWithdrawals": False, "enableSpotAndMarginTrading": True}}), "binance"
    )
    assert perms.safe is True
    assert perms.withdrawals_enabled is False


def test_unreadable_permissions_are_unknown():
    perms = check_key_permissions(FakeKey(exc=RuntimeError("403")), "binance")
    assert perms.safe is None
    other = check_key_permissions(FakeKey({}), "kraken")
    assert other.safe is None
