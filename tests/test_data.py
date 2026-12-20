import numpy as np
import pandas as pd
import pytest

from portopt import data


def _fake_prices(tickers, start):
    idx = pd.bdate_range(start, periods=50)
    return pd.DataFrame(
        {t: 100 * np.cumprod(1 + np.full(50, 0.001 * (i + 1))) for i, t in enumerate(tickers)},
        index=idx,
    )


def test_load_prices_downloads_once_then_uses_cache(tmp_path, monkeypatch):
    calls = []

    def fake_download(tickers, start):
        calls.append(tickers)
        return _fake_prices(tickers, start)

    monkeypatch.setattr(data, "download_prices", fake_download)

    first = data.load_prices(["spy", "TLT"], start="2020-01-01", cache_dir=tmp_path)
    second = data.load_prices(["TLT", "SPY"], start="2020-01-01", cache_dir=tmp_path)

    assert len(calls) == 1  # second call was served from the cache
    assert list(first.columns) == ["SPY", "TLT"]
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_force_refresh_downloads_again(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        data, "download_prices", lambda t, s: calls.append(1) or _fake_prices(t, s)
    )
    data.load_prices(["SPY"], start="2020-01-01", cache_dir=tmp_path)
    data.load_prices(["SPY"], start="2020-01-01", cache_dir=tmp_path, force_refresh=True)
    assert len(calls) == 2


def test_falls_back_to_stale_cache_when_download_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "download_prices", _fake_prices)
    data.load_prices(["SPY"], start="2020-01-01", cache_dir=tmp_path)

    def broken(tickers, start):
        raise ConnectionError("offline")

    monkeypatch.setattr(data, "download_prices", broken)
    with pytest.warns(UserWarning):
        prices = data.load_prices(["SPY"], start="2020-01-01", cache_dir=tmp_path, force_refresh=True)
    assert not prices.empty


def test_to_returns():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]})
    rets = data.to_returns(prices)
    np.testing.assert_allclose(rets["A"].to_numpy(), [0.10, -0.10])
