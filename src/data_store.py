"""
Sales Analysis & Prediction System - Thread-Safe In-Memory Cached Data Store

Eliminates redundant disk reads and date parsing on every API request.
Automatically invalidates entries whenever the underlying file's mtime changes.
"""

import os
import json
import threading
from typing import Any, Dict, Optional, Tuple
import pandas as pd

try:
    from src import config
except ImportError:
    import config


class _MtimeCache:
    """Thread-safe file cache keyed by absolute path with mtime invalidation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: Dict[str, Tuple[float, Any]] = {}
        self._hits = 0
        self._misses = 0

    def get_or_load(self, path: str, loader) -> Any:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")

        mtime = os.path.getmtime(path)
        with self._lock:
            entry = self._entries.get(path)
            if entry is not None and entry[0] == mtime:
                self._hits += 1
                return entry[1]

            data = loader(path)
            self._entries[path] = (mtime, data)
            self._misses += 1
            return data

    def invalidate(self, path: Optional[str] = None) -> None:
        with self._lock:
            if path is None:
                self._entries.clear()
            else:
                self._entries.pop(path, None)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round((self._hits / total) * 100, 2) if total > 0 else 0.0
            return {
                "cached_files": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_pct": hit_rate,
            }


_cache = _MtimeCache()


def _load_cleaned_sales(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Order Date"] = pd.to_datetime(df["Order Date"])
    df["Ship Date"] = pd.to_datetime(df["Ship Date"])
    df["Year"] = df["Order Date"].dt.year
    df["Month_Num"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter
    df["Month"] = df["Order Date"].dt.to_period("M").astype(str)
    df["Ship_Days"] = (df["Ship Date"] - df["Order Date"]).dt.days.clip(lower=0)
    df["Is_Loss"] = df["Profit"] < 0
    return df


def _load_daily_sales(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.sort_values(by="Date", ascending=True).reset_index(drop=True)
    return df


def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_cleaned_sales() -> pd.DataFrame:
    return _cache.get_or_load(config.CLEANED_DATA_PATH, _load_cleaned_sales)


def get_daily_sales() -> pd.DataFrame:
    return _cache.get_or_load(config.DAILY_SALES_PATH, _load_daily_sales)


def get_monthly_sales() -> pd.DataFrame:
    return _cache.get_or_load(config.MONTHLY_SALES_PATH, _load_csv)


def get_future_forecast() -> pd.DataFrame:
    return _cache.get_or_load(config.FUTURE_FORECAST_PATH, _load_csv)


def get_extended_timeline() -> pd.DataFrame:
    return _cache.get_or_load(config.EXTENDED_TIMELINE_PATH, _load_csv)


def get_prediction_results() -> pd.DataFrame:
    return _cache.get_or_load(config.PREDICTION_RESULTS_PATH, _load_csv)


def get_model_metadata() -> Dict[str, Any]:
    return _cache.get_or_load(config.MODEL_METADATA_PATH, _load_json)


def filter_sales(
    df: pd.DataFrame,
    region: Optional[str] = None,
    category: Optional[str] = None,
    sub_category: Optional[str] = None,
    segment: Optional[str] = None,
    state: Optional[str] = None,
    year: Optional[int] = None,
) -> pd.DataFrame:
    """Apply vectorized filters without copying unless at least one filter is active."""
    mask = None

    def _and(cond):
        nonlocal mask
        mask = cond if mask is None else (mask & cond)

    if region:
        _and(df["Region"] == region)
    if category:
        _and(df["Category"] == category)
    if sub_category:
        _and(df["Sub-Category"] == sub_category)
    if segment:
        _and(df["Segment"] == segment)
    if state:
        _and(df["State"] == state)
    if year is not None:
        _and(df["Year"] == year)

    return df if mask is None else df.loc[mask]


def invalidate_all() -> None:
    _cache.invalidate()


def get_cache_stats() -> Dict[str, Any]:
    return _cache.stats()
