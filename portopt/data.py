"""Download daily prices from Yahoo Finance and cache them on disk.

The first call downloads the data and saves it to ``data/cache``. Later calls
read the saved file, so the dashboard and the tests stay fast. The cache is
refreshed automatically once it is older than ``max_age_hours``, so you always
work with data up to the latest close.
"""

from __future__ import annotations

import hashlib
import time
import warnings
from pathlib import Path
from typing import Iterable

import pandas as pd

# A diversified set of liquid ETFs: US stocks, international stocks,
# bonds, gold and real estate. Mixing asset classes gives the optimizers
# something real to choose between.
DEFAULT_TICKERS = [
    "SPY",  # US large cap stocks
    "QQQ",  # US tech / Nasdaq 100
    "IWM",  # US small cap stocks
    "EFA",  # Developed markets ex-US
    "EEM",  # Emerging markets
    "TLT",  # Long-term US Treasuries
    "IEF",  # Intermediate US Treasuries
    "LQD",  # Investment grade corporate bonds
    "GLD",  # Gold
    "VNQ",  # US real estate (REITs)
]

DEFAULT_START = "2010-01-01"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"


def _normalize(tickers: Iterable[str] | None) -> list[str]:
    tickers = DEFAULT_TICKERS if tickers is None else tickers
    cleaned = sorted({t.strip().upper() for t in tickers if t and t.strip()})
    if not cleaned:
        raise ValueError("Give at least one ticker.")
    return cleaned


def cache_path(tickers: list[str], start: str, cache_dir: Path = CACHE_DIR) -> Path:
    """File name is a short hash of the ticker list and start date."""
    key = ",".join(tickers) + "|" + start
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    return Path(cache_dir) / f"prices_{digest}.parquet"


def download_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """Download split- and dividend-adjusted closing prices."""
    import yfinance as yf  # imported here so tests can run without network

    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {tickers}.")

    close = raw["Close"]
    if isinstance(close, pd.Series):  # a single ticker comes back as a Series
        close = close.to_frame(tickers[0])

    missing = [t for t in tickers if t not in close.columns or close[t].isna().all()]
    if missing:
        raise ValueError(f"No price data for: {', '.join(missing)}")

    close = close[tickers].dropna()  # keep only days where every asset traded
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "Date"
    return close


def load_prices(
    tickers: Iterable[str] | None = None,
    start: str = DEFAULT_START,
    end: str | None = None,
    cache_dir: Path = CACHE_DIR,
    max_age_hours: float = 12.0,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return a DataFrame of daily prices (rows = dates, columns = tickers).

    Uses the on-disk cache when it is fresh, otherwise downloads again. If the
    download fails but an older cache exists, the older data is used with a
    warning instead of crashing.
    """
    tickers = _normalize(tickers)
    path = cache_path(tickers, start, cache_dir)
    is_fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600

    if is_fresh and not force_refresh:
        prices = pd.read_parquet(path)
    else:
        try:
            prices = download_prices(tickers, start)
            path.parent.mkdir(parents=True, exist_ok=True)
            prices.to_parquet(path)
        except Exception as exc:  # network problems, rate limits, ...
            if not path.exists():
                raise
            warnings.warn(f"Download failed ({exc}); using cached data from {path}.")
            prices = pd.read_parquet(path)

    if end is not None:
        prices = prices.loc[:end]
    return prices


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns: (P_t / P_{t-1}) - 1."""
    return prices.pct_change().dropna(how="any")
