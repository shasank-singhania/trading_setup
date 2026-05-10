from __future__ import annotations

import argparse
import io
import hashlib
import json
import math
import os
import subprocess
import gc
import sys
import tempfile
import time
import uuid
import urllib.request
import warnings

from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, time as dt_time
from enum import Enum
from getpass import getpass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
try:
    from kiteconnect import KiteConnect
except ImportError as exc:
    raise SystemExit("Missing dependency `kiteconnect`. Install it with `python -m pip install kiteconnect`.") from exc



ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DATA_DIR = ARTIFACTS / "market_data"
STRATEGY_DIR = ARTIFACTS / "strategy"
META_DIR = ARTIFACTS / "metadata"
SECRETS_DIR = ARTIFACTS / "secrets"

for folder in [ROOT, ARTIFACTS, DATA_DIR, STRATEGY_DIR, META_DIR, SECRETS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

TRADING_MINUTES_PER_DAY = 375
SIGNAL_LABELS = ["SELL", "HOLD", "BUY"]
FEATURE_COLUMNS = [
    "return_1",
    "atr_14",
    "rsi_14",
    "vwap_deviation",
    "rolling_vol_30",
    "volume_spike",
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "turnover_pct",
    "illiquidity_pct",
    "low_liquidity_flag",
    "ret_5d_x_turnover_pct",
    "ret_20d_x_low_liquidity",
    "shock_ret_1m",
    "shock_ret_5m",
    "shock_abs_1m_pct95_flag",
    "shock_abs_5m_pct95_flag",
    "shock_distance_from_high_30",
    "shock_distance_from_low_30",
    "time_since_shock_1m",
    "shock_sign_x_liquidity",
    "shock_follow_through_volume",
    "monthly_max_daily_return",
    "monthly_min_daily_return",
    "tail_event_fraction_21d",
    "daily_downside_semivariance_21d",
    "daily_realized_skew_21d",
    "sector_relative_return_1m",
    "sector_lag_return_1m",
    "sector_lag_return_3m",
    "sector_lag_return_5m",
    "sector_breadth_above_vwap",
    "sector_breadth_above_prev_day_high",
    "sector_rank_change",
    "india_vix_close",
    "india_vix_change_1d",
    "india_vix_change_5d",
    "vix_realized_vol_ratio",
    "vix_percentile_252",
    "ret_5d_x_vix_change_1d",
    "bid_ask_spread",
    "total_qty_imbalance",
    "depth_imbalance_l1",
    "depth_imbalance_l2",
    "depth_imbalance_l3",
    "depth_imbalance_l4",
    "depth_imbalance_l5",
    "depth_imbalance_top5",
    "depth_slope",
    "nifty_option_smirk",
    "nifty_option_smirk_change",
    "pcr_volume",
    "pcr_oi",
    "pcr_volume_z",
    "pcr_oi_z",
    "smirk_x_vix_change",
    "fpi_flow_1d",
    "fpi_flow_shock_5d",
    "fpi_flow_shock_20d",
    "bm",
    "ep",
    "dy",
    "dp",
    "realized_vol_60",
    "momentum_60",
    "trailing_trend_tstat_60",
    "range_ratio_30",
    "drawdown_depth_20",
    "drawdown_depth_60",
    "drawdown_duration_20",
    "drawdown_duration_60",
    "time_since_last_peak_20",
    "time_since_last_peak_60",
    "sign_flip_rate_20",
    "sign_flip_rate_60",
    "current_signed_run_length",
    "longest_up_run_20",
    "longest_down_run_20",
    "longest_up_run_60",
    "longest_down_run_60",
    "efficiency_ratio_20",
    "efficiency_ratio_60",
    "variance_ratio_20",
    "variance_ratio_60",
    "realized_variance_20",
    "realized_variance_60",
    "upside_semivariance_20",
    "upside_semivariance_60",
    "downside_semivariance_20",
    "downside_semivariance_60",
    "semivariance_ratio_20",
    "semivariance_ratio_60",
    "bipower_variation_20",
    "bipower_variation_60",
    "jump_share_20",
    "jump_share_60",
    "tail_count_up_20",
    "tail_count_down_20",
    "tail_count_up_60",
    "tail_count_down_60",
    "ordinal_entropy_20",
    "ordinal_entropy_60",
    "monotonic_pattern_share_20",
    "monotonic_pattern_share_60",
    "acf_ret1_20",
    "acf_ret1_60",
    "acf_absret1_20",
    "acf_absret1_60",
]
REGIME_FEATURES = ["return_1", "rolling_vol_30", "atr_14"]
REGIME_CLASSIFIER_FEATURES = [
    "return_1",
    "atr_14",
    "rolling_vol_30",
    "realized_vol_60",
    "momentum_60",
    "trailing_trend_tstat_60",
    "range_ratio_30",
    "volume_spike",
    "vwap_deviation",
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "india_vix_change_1d",
    "india_vix_change_5d",
    "vix_realized_vol_ratio",
    "sector_breadth_above_vwap",
    "sector_breadth_above_prev_day_high",
    "drawdown_depth_20",
    "drawdown_duration_20",
    "sign_flip_rate_20",
    "efficiency_ratio_20",
    "variance_ratio_20",
    "semivariance_ratio_20",
    "jump_share_20",
    "tail_count_down_20",
    "ordinal_entropy_20",
    "acf_absret1_20",
]
HMM_CONDA_PYTHON = Path.home() / "Miniconda3" / "envs" / "trading_hmm" / "python.exe"
CONDA_EXE = Path.home() / "Miniconda3" / "Scripts" / "conda.exe"
DEFAULT_CREDENTIALS_JSON = SECRETS_DIR / "kite_credentials.json"
DEFAULT_CREDENTIALS_TXT = SECRETS_DIR / "kite_credentials.txt"
MANIFEST_PATH = META_DIR / "cache_manifest.json"
SUBSCRIPTION_STATUS_PATH = META_DIR / "subscription_status.json"
NETWORK_STATUS_PATH = META_DIR / "network_status.json"
TIMING_HISTORY_PATH = META_DIR / "timing_history.json"
NIFTY50_CONSTITUENTS_CACHE_PATH = DATA_DIR / "nifty50_constituents.csv"
NIFTY50_CONSTITUENTS_STATUS_PATH = META_DIR / "nifty50_constituents_status.json"
HISTORICAL_DATA_SOURCES = {
    "docs": "https://kite.trade/docs/connect/v3/historical/",
    "forum_latest_candle": "https://kite.trade/forum/discussion/3828/last-minute-historical-data",
    "forum_current_vs_historical": "https://kite.trade/forum/discussion/7143/historical-data-vs-current-data",
}
NIFTY50_CONSTITUENT_SOURCES = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
]
HISTORICAL_DATA_CAPABILITIES = [
    {"data_type": "minute candles", "details": "OHLCV historical candles at 1-minute interval", "downloaded_now": True},
    {"data_type": "3/5/10/15/30/60 minute candles", "details": "Higher intraday candle intervals supported by Historical Data API", "downloaded_now": False},
    {"data_type": "day candles", "details": "Daily OHLCV historical candles", "downloaded_now": False},
    {"data_type": "open interest", "details": "Optional OI field by requesting historical candles with oi=1 where supported", "downloaded_now": False},
    {"data_type": "continuous futures day candles", "details": "Continuous day candles for supported futures by requesting continuous=1", "downloaded_now": False},
]
CHARGE_SOURCES = {
    "charges_page": "https://zerodha.com/charges/",
    "stt_support": "https://support.zerodha.com/category/account-opening/charges-at-zerodha/statutory-and-exchange/articles/how-is-the-securities-transaction-tax-stt-calculated",
    "transaction_support": "https://support.zerodha.com/category/account-opening/resident-individual/ri-charges/articles/exchange-transaction-charges",
    "ipft_support": "https://support.zerodha.com/category/account-opening/resident-individual/ri-charges/articles/ipft-charges",
}
LIVE_MARKET_STATE_DIR = ARTIFACTS / "market_state"
LIVE_MARKET_STATE_DIR.mkdir(parents=True, exist_ok=True)
TEMP_FEATURE_DIR = ARTIFACTS / "temp_feature_cache"
TEMP_FEATURE_DIR.mkdir(parents=True, exist_ok=True)
NIFTY50_SECTOR_MAP = {
    "ADANIENT": "NIFTY INFRA",
    "ADANIPORTS": "NIFTY INFRA",
    "APOLLOHOSP": "NIFTY HEALTHCARE",
    "ASIANPAINT": "NIFTY CONSUMPTION",
    "AXISBANK": "NIFTY FIN SERVICE",
    "BAJAJ-AUTO": "NIFTY AUTO",
    "BAJFINANCE": "NIFTY FIN SERVICE",
    "BAJAJFINSV": "NIFTY FIN SERVICE",
    "BEL": "NIFTY INFRA",
    "BHARTIARTL": "NIFTY SERV SECTOR",
    "CIPLA": "NIFTY PHARMA",
    "COALINDIA": "NIFTY ENERGY",
    "DRREDDY": "NIFTY PHARMA",
    "EICHERMOT": "NIFTY AUTO",
    "ETERNAL": "NIFTY CONSUMPTION",
    "GRASIM": "NIFTY INFRA",
    "HCLTECH": "NIFTY IT",
    "HDFCBANK": "NIFTY FIN SERVICE",
    "HDFCLIFE": "NIFTY FIN SERVICE",
    "HINDALCO": "NIFTY METAL",
    "HINDUNILVR": "NIFTY FMCG",
    "ICICIBANK": "NIFTY FIN SERVICE",
    "INDIGO": "NIFTY SERV SECTOR",
    "INFY": "NIFTY IT",
    "ITC": "NIFTY FMCG",
    "JIOFIN": "NIFTY FIN SERVICE",
    "JSWSTEEL": "NIFTY METAL",
    "KOTAKBANK": "NIFTY FIN SERVICE",
    "LT": "NIFTY INFRA",
    "M&M": "NIFTY AUTO",
    "MARUTI": "NIFTY AUTO",
    "MAXHEALTH": "NIFTY HEALTHCARE",
    "NESTLEIND": "NIFTY FMCG",
    "NTPC": "NIFTY ENERGY",
    "ONGC": "NIFTY OIL AND GAS",
    "POWERGRID": "NIFTY ENERGY",
    "RELIANCE": "NIFTY OIL AND GAS",
    "SBILIFE": "NIFTY FIN SERVICE",
    "SHRIRAMFIN": "NIFTY FIN SERVICE",
    "SBIN": "NIFTY FIN SERVICE",
    "SUNPHARMA": "NIFTY PHARMA",
    "TCS": "NIFTY IT",
    "TATACONSUM": "NIFTY FMCG",
    "TMCV": "NIFTY AUTO",
    "TATASTEEL": "NIFTY METAL",
    "TECHM": "NIFTY IT",
    "TITAN": "NIFTY CONSR DURBL",
    "TRENT": "NIFTY CONSUMPTION",
    "ULTRACEMCO": "NIFTY INFRA",
    "WIPRO": "NIFTY IT",
}
OPTIONAL_EXTERNAL_DATASETS = {
    "fpi_flows": LIVE_MARKET_STATE_DIR / "fpi_flows.csv",
    "fundamentals": LIVE_MARKET_STATE_DIR / "fundamentals_monthly.csv",
}
DEFAULT_NIFTY50_SYMBOLS = [
    "ADANIENT",
    "ADANIPORTS",
    "APOLLOHOSP",
    "ASIANPAINT",
    "AXISBANK",
    "BAJAJ-AUTO",
    "BAJFINANCE",
    "BAJAJFINSV",
    "BEL",
    "BHARTIARTL",
    "CIPLA",
    "COALINDIA",
    "DRREDDY",
    "EICHERMOT",
    "ETERNAL",
    "GRASIM",
    "HCLTECH",
    "HDFCBANK",
    "HDFCLIFE",
    "HINDALCO",
    "HINDUNILVR",
    "ICICIBANK",
    "INDIGO",
    "INFY",
    "ITC",
    "JIOFIN",
    "JSWSTEEL",
    "KOTAKBANK",
    "LT",
    "M&M",
    "MARUTI",
    "MAXHEALTH",
    "NESTLEIND",
    "NTPC",
    "ONGC",
    "POWERGRID",
    "RELIANCE",
    "SBILIFE",
    "SHRIRAMFIN",
    "SBIN",
    "SUNPHARMA",
    "TCS",
    "TATACONSUM",
    "TMCV",
    "TATASTEEL",
    "TECHM",
    "TITAN",
    "TRENT",
    "ULTRACEMCO",
    "WIPRO",
]
FIXED_TRADING_BASKET_SYMBOLS = ["ICICIBANK", "RELIANCE", "HDFCBANK", "BHARTIARTL", "LT"]


@dataclass
class SystemConfig:
    mode: str = "BACKTEST"
    broker_mode: str = "PAPER"
    exchange: str = "NSE"
    interval: str = "minute"
    months_of_history: int = 6
    universe_size: int = 50
    top_n: int = 5
    capital: float = 1_000_000.0
    risk_per_trade_fraction: float = 0.002
    atr_stop_multiple: float = 1.0
    take_profit_multiple: float = 3.0
    max_daily_loss_fraction: float = 0.02
    max_trades_per_day: int = 25
    max_position_fraction: float = 0.10
    slippage_bps: float = 2.5
    slippage_alpha: float = 0.75
    historical_pause_seconds: float = 0.35
    order_rate_limit_per_second: int = 5
    retry_attempts: int = 4
    retry_backoff_seconds: float = 1.5
    historical_timeout_attempts: int = 6
    historical_timeout_backoff_seconds: float = 3.0
    minute_batch_days: int = 55
    random_state: int = 42
    use_parquet: bool = True
    refresh_existing_data: bool = False
    rebuild_historical_cache: bool = False
    enable_auxiliary_market_downloads: bool = True
    recompute_feature_screening: bool = False
    autofill_missing_data: bool = False
    autofill_max_gap_bars: int = 2
    live_poll_seconds: float = 60.0
    live_cycles: int = 5
    manual_squareoff_time: dt_time = dt_time(15, 10)
    auto_squareoff_time: dt_time = dt_time(15, 15)
    auto_squareoff_charge: float = 59.0
    take_profit_cost_multiple: float = 3.0
    minimum_directional_probability: float = 0.35
    minimum_expected_edge_fraction_of_cost: float = 0.05
    meta_filter_min_probability: float = 0.45
    fixed_stop_multiple: float = 1.25

    @property
    def data_is_live(self) -> bool:
        return self.mode.upper() == "LIVE"

    @property
    def data_is_backtest(self) -> bool:
        return self.mode.upper() == "BACKTEST"

    @property
    def broker_is_paper(self) -> bool:
        return self.broker_mode.upper() == "PAPER"

    @property
    def broker_is_live(self) -> bool:
        return self.broker_mode.upper() == "LIVE"


@dataclass
class KiteCredentials:
    api_key: str
    api_secret: str
    expected_client_id: Optional[str] = None


@dataclass
class KiteSession:
    access_token: str
    user_id: str
    user_name: str
    login_time: str
    public_token: Optional[str] = None


@dataclass
class StrategySignal:
    symbol: str
    timestamp: pd.Timestamp
    signal: str
    confidence: float
    reason: str = "placeholder"
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

@dataclass
class ChargeBreakdown:
    buy_turnover: float
    sell_turnover: float
    brokerage_buy: float
    brokerage_sell: float
    stt_sell: float
    exchange_transaction_charges: float
    sebi_turnover_charges: float
    stamp_duty_buy: float
    ipft_charges: float
    gst: float
    total: float
    exchange: str
    security_type: str


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}")


def load_timing_history() -> Dict[str, Any]:
    if TIMING_HISTORY_PATH.exists():
        return json.loads(TIMING_HISTORY_PATH.read_text(encoding="utf-8"))
    return {}


def save_timing_history(history: Dict[str, Any]) -> None:
    TIMING_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")


def record_step_timing(step_name: str, elapsed_seconds: float, success: bool) -> None:
    history = load_timing_history()
    entry = history.get(step_name, {})
    entry["last_duration_seconds"] = round(elapsed_seconds, 4)
    entry["last_finished_at"] = datetime.now().isoformat()
    entry["last_status"] = "success" if success else "failed"
    history[step_name] = entry
    save_timing_history(history)


def get_last_step_timing(step_name: str) -> Optional[Dict[str, Any]]:
    return load_timing_history().get(step_name)


@contextmanager
def timed_step(name: str, expected_output: Optional[str] = None):
    start = time.perf_counter()
    log(f"STEP START: {name}")
    last_timing = get_last_step_timing(name)
    if last_timing:
        log(
            "Previous run: "
            f"{last_timing.get('last_duration_seconds')}s "
            f"({last_timing.get('last_status')}) at {last_timing.get('last_finished_at')}"
        )
    if expected_output:
        log(f"Expected output: {expected_output}")
    try:
        yield
    except Exception as exc:
        elapsed = time.perf_counter() - start
        record_step_timing(name, elapsed, success=False)
        log(f"STEP FAILED: {name} after {elapsed:.2f}s with {type(exc).__name__}: {exc}")
        raise
    elapsed = time.perf_counter() - start
    record_step_timing(name, elapsed, success=True)
    log(f"STEP END: {name} completed in {elapsed:.2f}s")


def prompt_choice(prompt: str, choices: List[str], default: str) -> str:
    options = "/".join(choices)
    normalized = {choice.upper(): choice.upper() for choice in choices}
    while True:
        answer = input(f"{prompt} [{options}] (default {default}): ").strip().upper()
        if not answer:
            return default.upper()
        if answer in normalized:
            return answer
        print(f"Please enter one of: {', '.join(choices)}")


def prompt_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = "Y/n" if default else "y/N"
    answer = input(f"{prompt} [{suffix}]: ").strip().lower()
    if not answer:
        return default
    return answer in {"y", "yes"}


def prompt_run_profile() -> str:
    print("\nChoose run profile")
    print("1. Use saved data for backtesting")
    print("2. Update data and then use it for backtesting")
    print("3. Use saved and trained model with live data and paper broker")
    print("4. Use saved and trained model with live data and live broker")
    while True:
        answer = input("Enter 1, 2, 3, or 4: ").strip()
        if answer in {"1", "2", "3", "4"}:
            return answer
        print("Please enter one of: 1, 2, 3, 4")


def prompt_instrument_dump_choice(default_refresh: bool) -> bool:
    print("\nInstrument dump handling")
    print("1. Use the saved Zerodha instrument dump")
    print("2. Download a fresh Zerodha instrument dump now")
    default_choice = "2" if default_refresh else "1"
    while True:
        answer = input(f"Enter 1 or 2 (default {default_choice}): ").strip()
        if not answer:
            return default_choice == "2"
        if answer in {"1", "2"}:
            return answer == "2"
        print("Please enter one of: 1, 2")


def prompt_stage_artifact_choice(stage_label: str, trained_at_text: str) -> bool:
    print(f"\n{stage_label} artifact")
    print(f"Last trained: {trained_at_text}")
    print(f"1. Use the saved {stage_label.lower()} artifact")
    print(f"2. Retrain the {stage_label.lower()}")
    while True:
        answer = input("Enter 1 or 2 (default 2): ").strip()
        if not answer:
            return False
        if answer == "1":
            return True
        if answer == "2":
            return False
        print("Please enter one of: 1, 2")


def prompt_historical_data_mode(default_refresh: bool) -> Tuple[bool, bool]:
    print("\nHistorical backtest data handling")
    print("1. Use the saved historical data cache as-is")
    print("2. Incrementally update only missing or newer bars, then use the cache")
    print("3. Rebuild the historical data cache completely for the selected symbols")
    default_choice = "2" if default_refresh else "1"
    while True:
        answer = input(f"Enter 1, 2, or 3 (default {default_choice}): ").strip()
        if not answer:
            answer = default_choice
        if answer == "1":
            return False, False
        if answer == "2":
            return True, False
        if answer == "3":
            return True, True
        print("Please enter one of: 1, 2, 3")


def prompt_missing_data_fill_choice() -> str:
    print("\nMissing intraday bar handling")
    print("1. Leave missing bars unfilled and only flag them")
    print("2. Autofill short same-session gaps with the documented previous-tick rule")
    while True:
        answer = input("Enter 1 or 2 (default 1): ").strip()
        if not answer:
            return "1"
        if answer in {"1", "2"}:
            return answer
        print("Please enter one of: 1, 2")


def print_missing_data_fill_policy(autofill_missing_data: bool) -> None:
    print("\nMissing data policy for this run")
    if autofill_missing_data:
        print("- Shared minute calendar alignment is enabled across symbols inside the common overlapping history window.")
        print("- Every aligned row gets `bar_missing_flag`.")
        print("- Autofill uses same-session previous-tick regularization only for short missing runs.")
        print("- For a short missing run with a prior observed close earlier that same trading day:")
        print("  close=previous observed close, open=high=low=that imputed close, volume=0, `imputed_bar_flag`=1.")
        print("- Session-opening gaps and longer missing runs are left missing and only flagged.")
    else:
        print("- Shared minute calendar alignment is enabled across symbols inside the common overlapping history window.")
        print("- Every aligned row gets `bar_missing_flag`.")
        print("- Missing bars are left unfilled with NaNs and `imputed_bar_flag` stays 0.")
        print("- The script will warn when missing bars are detected.")


def prompt_runtime_configuration(args: argparse.Namespace) -> argparse.Namespace:
    # Strategy template mode keeps startup deterministic; strategy-specific prompts can be added later.
    if args.mode.upper() != "BACKTEST":
        log("LIVE mode is not wired for this strategy template yet; switching to BACKTEST.")
        args.mode = "BACKTEST"
    return args

def confirm_next_step(step_name: str, expected_output: str) -> None:
    print(f"\nNext step: {step_name}")
    print(f"Expected output: {expected_output}")
    if not prompt_yes_no("Should I proceed to this step now?", default=True):
        raise SystemExit(f"Stopped before step: {step_name}")


def explain_historical_data_scope() -> None:
    print("\nZerodha historical data scope")
    print("Expected output: a short note on what the API can provide for backtesting and how fresh the latest candle can be.")
    print("Available from Kite historical data API:")
    print("- OHLCV candles for supported intervals including minute and day.")
    print("- Open interest when available by requesting OI along with candles.")
    print("- Continuous day candles for futures when the instrument and endpoint support it.")
    print("Practical freshness note:")
    print("- Historical data is available up to the time of access, but the newest minute candle may appear with a delay after the minute closes.")
    print("- For backtesting, treat the latest fully available candle as conservative coverage rather than assuming the current minute is always ready.")
    print("Sources:")
    print(f"- Docs: {HISTORICAL_DATA_SOURCES['docs']}")
    print(f"- Forum: {HISTORICAL_DATA_SOURCES['forum_latest_candle']}")
    print(f"- Forum: {HISTORICAL_DATA_SOURCES['forum_current_vs_historical']}")


def explain_intraday_charge_model(config: SystemConfig) -> None:
    params = get_equity_intraday_charge_parameters(exchange=config.exchange, security_type="EQ")
    print("\nIntraday charge model")
    print("Expected output: the cost assumptions used in trade sizing, take-profit setting, and net PnL.")
    print(f"- Exchange: {config.exchange}")
    print("- Brokerage: 0.03% or Rs. 20 per executed order, whichever is lower, on both buy and sell.")
    print("- STT: 0.025% on the sell side for equity intraday.")
    print(f"- Exchange transaction charges: {params['exchange_transaction_rate'] * 100:.6f}% of turnover.")
    print("- SEBI turnover charges: Rs. 10 per crore.")
    print("- Stamp duty: 0.003% on the buy side.")
    print("- IPFT charges: Rs. 10 per crore of turnover.")
    print("- GST: 18% on brokerage plus transaction, SEBI, and IPFT charges.")
    print(f"- Model note: {params['rate_note']}")
    print("Sources:")
    print(f"- Charges: {CHARGE_SOURCES['charges_page']}")
    print(f"- STT method: {CHARGE_SOURCES['stt_support']}")
    print(f"- Transaction charges: {CHARGE_SOURCES['transaction_support']}")
    print(f"- IPFT charges: {CHARGE_SOURCES['ipft_support']}")


def validate_charge_model_for_nifty50(reference_price: float = 100.0, reference_exit_price: float = 105.0, quantity: int = 500) -> pd.DataFrame:
    model = calculate_equity_intraday_charges(
        buy_price=reference_price,
        sell_price=reference_exit_price,
        quantity=quantity,
        exchange="NSE",
        security_type="EQ",
    )
    buy_turnover = reference_price * quantity
    sell_turnover = reference_exit_price * quantity
    turnover = buy_turnover + sell_turnover
    reference = {
        "brokerage_buy": min(0.0003 * buy_turnover, 20.0),
        "brokerage_sell": min(0.0003 * sell_turnover, 20.0),
        "stt_sell": round_stt_to_rupee(0.00025 * sell_turnover),
        "exchange_transaction_charges": turnover * 0.0000297,
        "sebi_turnover_charges": turnover * (10.0 / 10_000_000.0),
        "stamp_duty_buy": buy_turnover * 0.00003,
        "ipft_charges": turnover * (10.0 / 10_000_000.0),
    }
    reference["gst"] = 0.18 * (
        reference["brokerage_buy"]
        + reference["brokerage_sell"]
        + reference["exchange_transaction_charges"]
        + reference["sebi_turnover_charges"]
        + reference["ipft_charges"]
    )
    reference["total"] = sum(reference.values())
    rows = []
    for key, reference_value in reference.items():
        model_value = float(getattr(model, key))
        diff = model_value - reference_value
        diff_pct_of_turnover = (diff / turnover) * 100 if turnover else 0.0
        rows.append(
            {
                "component": key,
                "model_value": model_value,
                "reference_value": reference_value,
                "absolute_diff": diff,
                "diff_pct_of_turnover": diff_pct_of_turnover,
            }
        )
    validation = pd.DataFrame(rows)
    validation.attrs["reference_security_note"] = (
        "For NIFTY 50 names traded as NSE equity intraday, Zerodha charges are turnover-based and do not vary by symbol. "
        "So a validated NSE EQ formula should generalize across the basket, aside from security-specific exceptions outside standard cash equities."
    )
    return validation


def compare_charge_model_across_nifty50(instruments: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    available_symbols = [symbol for symbol in DEFAULT_NIFTY50_SYMBOLS if symbol in set(instruments["tradingsymbol"].astype(str))]
    for idx, symbol in enumerate(available_symbols, start=1):
        reference_price = 100.0 + idx
        reference_exit_price = reference_price * 1.01
        quantity = 100
        model = calculate_equity_intraday_charges(
            buy_price=reference_price,
            sell_price=reference_exit_price,
            quantity=quantity,
            exchange="NSE",
            security_type="EQ",
        )
        turnover = (reference_price + reference_exit_price) * quantity
        reference_total = (
            min(0.0003 * reference_price * quantity, 20.0)
            + min(0.0003 * reference_exit_price * quantity, 20.0)
            + round_stt_to_rupee(0.00025 * reference_exit_price * quantity)
            + turnover * 0.0000297
            + turnover * (10.0 / 10_000_000.0)
            + reference_price * quantity * 0.00003
            + turnover * (10.0 / 10_000_000.0)
        )
        gst_base = (
            min(0.0003 * reference_price * quantity, 20.0)
            + min(0.0003 * reference_exit_price * quantity, 20.0)
            + turnover * 0.0000297
            + turnover * (10.0 / 10_000_000.0)
            + turnover * (10.0 / 10_000_000.0)
        )
        reference_total += 0.18 * gst_base
        absolute_diff = float(model.total - reference_total)
        diff_pct_of_turnover = (absolute_diff / turnover) * 100 if turnover else 0.0
        rows.append(
            {
                "symbol": symbol,
                "model_total_cost": float(model.total),
                "reference_total_cost": float(reference_total),
                "absolute_diff": absolute_diff,
                "diff_pct_of_turnover": diff_pct_of_turnover,
                "within_0_01pct": abs(diff_pct_of_turnover) < 0.01,
            }
        )
    report = pd.DataFrame(rows)
    if not report.empty:
        report.attrs["summary"] = {
            "symbols_checked": int(len(report)),
            "max_abs_diff_pct_of_turnover": float(report["diff_pct_of_turnover"].abs().max()),
            "all_within_threshold": bool(report["within_0_01pct"].all()),
        }
    else:
        report.attrs["summary"] = {"symbols_checked": 0, "max_abs_diff_pct_of_turnover": np.nan, "all_within_threshold": False}
    return report


def load_manifest() -> Dict[str, Any]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"symbols": {}, "last_instruments_update": None}


def load_json_file(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default.copy()
    return default.copy()


def save_json_file(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_manifest(manifest: Dict[str, Any]) -> None:
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def to_naive_datetime(value: Any) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.to_pydatetime()


def normalize_datetime_series(values: Any) -> pd.Series:
    series = pd.to_datetime(values)
    if getattr(series.dt, "tz", None) is not None:
        series = series.dt.tz_localize(None)
    return series


def optimize_dataframe_memory(df: pd.DataFrame, category_threshold: float = 0.5) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    float64_cols = df.select_dtypes(include=["float64"]).columns
    if len(float64_cols) > 0:
        df[float64_cols] = df[float64_cols].astype("float32")
    int64_cols = df.select_dtypes(include=["int64"]).columns
    for column in int64_cols:
        try:
            df[column] = pd.to_numeric(df[column], downcast="integer")
        except Exception:
            pass
    bool_cols = df.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype("int8")
    object_cols = [
        column
        for column, dtype in df.dtypes.items()
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
    ]
    row_count = max(len(df), 1)
    for column in object_cols:
        non_null = df[column].dropna()
        if non_null.empty:
            continue
        unique_ratio = float(non_null.nunique(dropna=True)) / float(row_count)
        if unique_ratio <= category_threshold:
            try:
                df[column] = df[column].astype("category")
            except Exception:
                pass
    return df


def rolling_trend_tstat(series: pd.Series, window: int) -> pd.Series:
    values = pd.Series(series, dtype=float).to_numpy()
    output = np.full(len(values), np.nan)
    x = np.arange(window, dtype=float)
    x_centered = x - x.mean()
    denom = float(np.sum(x_centered**2))
    if window < 3 or denom <= 0:
        return pd.Series(output, index=series.index)
    for end in range(window - 1, len(values)):
        sample = values[end - window + 1 : end + 1]
        if np.isnan(sample).any():
            continue
        y = np.log(np.maximum(sample, 1e-9))
        slope = float(np.dot(x_centered, y - y.mean()) / denom)
        fitted = y.mean() + slope * x_centered
        resid = y - fitted
        sigma2 = float(np.sum(resid**2) / max(window - 2, 1))
        if sigma2 <= 0:
            continue
        slope_se = math.sqrt(sigma2 / denom)
        if slope_se > 0:
            output[end] = slope / slope_se
    return pd.Series(output, index=series.index)


def forward_trend_tstat(series: pd.Series, horizon: int) -> pd.Series:
    values = pd.Series(series, dtype=float).to_numpy()
    output = np.full(len(values), np.nan)
    x = np.arange(horizon, dtype=float)
    x_centered = x - x.mean()
    denom = float(np.sum(x_centered**2))
    if horizon < 3 or denom <= 0:
        return pd.Series(output, index=series.index)
    for start in range(0, len(values) - horizon):
        sample = values[start + 1 : start + 1 + horizon]
        if np.isnan(sample).any():
            continue
        y = np.log(np.maximum(sample, 1e-9))
        slope = float(np.dot(x_centered, y - y.mean()) / denom)
        fitted = y.mean() + slope * x_centered
        resid = y - fitted
        sigma2 = float(np.sum(resid**2) / max(horizon - 2, 1))
        if sigma2 <= 0:
            continue
        slope_se = math.sqrt(sigma2 / denom)
        if slope_se > 0:
            output[start] = slope / slope_se
    return pd.Series(output, index=series.index)


def load_subscription_status() -> Dict[str, Any]:
    if SUBSCRIPTION_STATUS_PATH.exists():
        return json.loads(SUBSCRIPTION_STATUS_PATH.read_text(encoding="utf-8"))
    return {
        "plan_name": "Kite Connect data plan",
        "active": None,
        "expiry_date": None,
        "last_confirmed_at": None,
        "notes": (
            "No official Zerodha API was found for subscription expiry lookup. "
            "Update this from the Kite developer billing/subscription page."
        ),
    }


def save_subscription_status(status: Dict[str, Any]) -> None:
    SUBSCRIPTION_STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")


def ensure_subscription_confirmed(interactive: bool = True) -> Dict[str, Any]:
    status = load_subscription_status()
    expiry = status.get("expiry_date")
    today = datetime.now().date()
    days_left = None
    if expiry:
        try:
            days_left = (datetime.fromisoformat(expiry).date() - today).days
        except ValueError:
            days_left = None

    log("Subscription status check")
    log(f"Stored status: active={status.get('active')}, expiry_date={status.get('expiry_date')}, last_confirmed_at={status.get('last_confirmed_at')}")
    if days_left is not None:
        if days_left < 0:
            log(f"Stored subscription expiry is past due by {-days_left} day(s).")
        else:
            log(f"Stored subscription expires in {days_left} day(s).")

    if not interactive:
        return status

    confirm = input("Have you checked that the Kite Connect market-data subscription is active for this app? [y/N]: ").strip().lower()
    status["active"] = confirm in {"y", "yes"}
    status["last_confirmed_at"] = datetime.now().isoformat()

    expiry_input = input(
        "Enter subscription expiry date as YYYY-MM-DD to store/update locally, or press Enter to keep current value: "
    ).strip()
    if expiry_input:
        status["expiry_date"] = expiry_input

    if not status["active"]:
        log("Subscription not confirmed as active. Data requests may fail until you renew/activate the plan.")
    save_subscription_status(status)
    return status


def load_network_status() -> Dict[str, Any]:
    if NETWORK_STATUS_PATH.exists():
        return json.loads(NETWORK_STATUS_PATH.read_text(encoding="utf-8"))
    return {
        "whitelisted_ipv4": None,
        "whitelisted_ipv6": None,
        "last_seen_ipv4": None,
        "last_seen_ipv6": None,
        "last_checked_at": None,
    }


def save_network_status(status: Dict[str, Any]) -> None:
    NETWORK_STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")


def fetch_public_ip(url: str) -> Optional[str]:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.read().decode("utf-8").strip() or None
    except Exception:
        return None


def current_public_ips() -> Dict[str, Optional[str]]:
    return {
        "ipv4": fetch_public_ip("https://api.ipify.org"),
        "ipv6": fetch_public_ip("https://api64.ipify.org"),
    }


def initialize_whitelisted_ips(ipv4: Optional[str], ipv6: Optional[str]) -> Dict[str, Any]:
    status = load_network_status()
    if ipv4:
        status["whitelisted_ipv4"] = ipv4
    if ipv6:
        status["whitelisted_ipv6"] = ipv6
    save_network_status(status)
    return status


def check_live_ip_whitelist(enforce: bool = True) -> Dict[str, Any]:
    status = load_network_status()
    current = current_public_ips()
    status["last_seen_ipv4"] = current["ipv4"]
    status["last_seen_ipv6"] = current["ipv6"]
    status["last_checked_at"] = datetime.now().isoformat()
    save_network_status(status)

    expected_v4 = status.get("whitelisted_ipv4")
    expected_v6 = status.get("whitelisted_ipv6")
    matches_v4 = bool(expected_v4 and current["ipv4"] == expected_v4)
    matches_v6 = bool(expected_v6 and current["ipv6"] == expected_v6)
    ok = matches_v4 or matches_v6

    if enforce and not ok:
        raise RuntimeError(
            "Current public IP does not match the saved Zerodha whitelist.\n"
            f"Current IPv4={current['ipv4']} Expected IPv4={expected_v4}\n"
            f"Current IPv6={current['ipv6']} Expected IPv6={expected_v6}\n"
            "Update the Zerodha whitelist or update the saved network_status.json before placing live orders."
        )

    return {
        "current_ipv4": current["ipv4"],
        "current_ipv6": current["ipv6"],
        "expected_ipv4": expected_v4,
        "expected_ipv6": expected_v6,
        "matches": ok,
        "matched_protocol": "IPv4" if matches_v4 else ("IPv6" if matches_v6 else None),
    }


def credentials_example_text() -> str:
    return (
        "# One-line legacy format matching your attached examples:\n"
        "# api_key api_secret [expected_client_id]\n"
        "your_api_key your_api_secret your_user_id\n"
    )


def write_credentials_templates() -> None:
    example_path = SECRETS_DIR / "kite_credentials.example.txt"
    if not example_path.exists():
        example_path.write_text(credentials_example_text(), encoding="utf-8")


def load_credentials_from_json(path: Path) -> KiteCredentials:
    return KiteCredentials(**json.loads(path.read_text(encoding="utf-8")))


def load_credentials_from_txt(path: Path) -> KiteCredentials:
    parts = path.read_text(encoding="utf-8").split()
    if len(parts) < 2:
        raise ValueError("Legacy text credentials file needs at least: api_key api_secret")
    expected_client_id = parts[2] if len(parts) > 2 else None
    return KiteCredentials(
        api_key=parts[0],
        api_secret=parts[1],
        expected_client_id=expected_client_id,
    )


def prompt_for_credentials() -> KiteCredentials:
    log("No credentials file found. Prompting for Kite Connect credentials.")
    creds = KiteCredentials(
        api_key=input("Kite API key: ").strip(),
        api_secret=getpass("Kite API secret: ").strip(),
        expected_client_id=input("Expected client id linked to the app (optional): ").strip() or None,
    )
    save_answer = input(f"Save credentials to {DEFAULT_CREDENTIALS_JSON}? [y/N]: ").strip().lower()
    if save_answer in {"y", "yes"}:
        DEFAULT_CREDENTIALS_JSON.write_text(json.dumps(asdict(creds), indent=2), encoding="utf-8")
        log(f"Saved credentials to {DEFAULT_CREDENTIALS_JSON}")
    return creds


def load_credentials(path: Optional[str] = None) -> KiteCredentials:
    write_credentials_templates()
    candidates = [Path(path)] if path else [DEFAULT_CREDENTIALS_JSON, DEFAULT_CREDENTIALS_TXT]
    for candidate in candidates:
        if candidate and candidate.exists():
            log(f"Loading credentials from {candidate}")
            return load_credentials_from_json(candidate) if candidate.suffix.lower() == ".json" else load_credentials_from_txt(candidate)
    return prompt_for_credentials()


def manual_request_token(api_key: str) -> str:
    kite = KiteConnect(api_key=api_key)
    print("\nManual Zerodha login")
    print("Expected output: a browser login succeeds, the redirect URL contains request_token, and you paste only that token below.")
    print()
    print("Open the Zerodha login URL below in your browser, complete login, and paste only the request_token.")
    print()
    print(kite.login_url())
    print()
    token = input("request_token: ").strip()
    if token.startswith("http"):
        raise ValueError("Paste only the request_token value, not the whole URL.")
    return token


def create_session(creds: KiteCredentials, request_token: str) -> Tuple[Any, KiteSession]:
    kite = KiteConnect(api_key=creds.api_key)
    data = kite.generate_session(request_token, api_secret=creds.api_secret)
    kite.set_access_token(data["access_token"])
    session = KiteSession(
        access_token=data["access_token"],
        user_id=data.get("user_id", ""),
        user_name=data.get("user_name", ""),
        login_time=data.get("login_time", ""),
        public_token=data.get("public_token"),
    )
    expected = creds.expected_client_id
    if expected and session.user_id != expected:
        raise RuntimeError(
            f"Logged in as {session.user_id}, expected {expected}. "
            "This matches the Zerodha forum 'user is not enabled for the app' failure mode when app/account pairing is wrong."
        )
    return kite, session


def authenticate(creds: KiteCredentials) -> Tuple[Any, KiteSession]:
    with timed_step(
        "Authenticate with Zerodha",
        "A valid access token is saved and the authenticated profile can be fetched.",
    ):
        request_token = manual_request_token(creds.api_key)
        kite, session = create_session(creds, request_token)
        session_payload = asdict(session)
        if session_payload.get("login_time") is not None:
            session_payload["login_time"] = str(session_payload["login_time"])
        (SECRETS_DIR / "access_token.json").write_text(json.dumps(session_payload, indent=2), encoding="utf-8")
        log(f"Authenticated as {session.user_name} ({session.user_id})")
        return kite, session


def safe_kite_call(func: Callable[..., Any], *args: Any, config: SystemConfig, endpoint_name: str, **kwargs: Any) -> Any:
    attempts = config.historical_timeout_attempts if endpoint_name == "historical_data" else config.retry_attempts
    backoff_seconds = (
        config.historical_timeout_backoff_seconds
        if endpoint_name == "historical_data"
        else config.retry_backoff_seconds
    )
    for attempt in range(1, attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            message = str(exc)
            name = exc.__class__.__name__
            if name == "TokenException":
                raise RuntimeError("Kite session expired. Re-run login.") from exc
            if name == "InputException":
                raise
            lowered = message.lower()
            retryable_timeout = any(token in lowered for token in ["timed out", "read timeout", "connection aborted", "temporarily unavailable"])
            if "Too many requests" in message or "429" in message or name in {"NetworkException", "DataException", "GeneralException", "ConnectionError", "ReadTimeout"} or retryable_timeout:
                sleep_for = max(backoff_seconds * attempt, 1.0)
                log(f"[{endpoint_name}] retryable error attempt {attempt}/{attempts}: {message}")
                if attempt == attempts:
                    raise
                time.sleep(sleep_for)
                continue
            raise


def verify_data_entitlement(kite: Any, config: SystemConfig) -> None:
    instruments = safe_kite_call(kite.instruments, "NSE", config=config, endpoint_name="instruments")
    if not instruments:
        raise RuntimeError("Instrument list returned empty. Confirm the Kite Connect data entitlement is active.")
    log("Kite instrument access verified.")


def instruments_path(run_date: Optional[date] = None) -> Path:
    run_date = run_date or datetime.now().date()
    return DATA_DIR / f"instruments_{run_date.isoformat()}.csv"


def load_instruments(kite: Any, config: SystemConfig, refresh: bool = False) -> pd.DataFrame:
    manifest = load_manifest()
    path = instruments_path()
    if path.exists() and not refresh:
        return pd.read_csv(path)
    df = pd.DataFrame(safe_kite_call(kite.instruments, config.exchange, config=config, endpoint_name="instruments"))
    df.to_csv(path, index=False)
    manifest["last_instruments_update"] = datetime.now().isoformat()
    save_manifest(manifest)
    return df


def resolve_equities(instruments: pd.DataFrame) -> pd.DataFrame:
    df = instruments.copy()
    df["symbol_key"] = df["exchange"].astype(str) + ":" + df["tradingsymbol"].astype(str)
    return df[(df["exchange"] == "NSE") & (df["segment"] == "NSE") & (df["instrument_type"] == "EQ")].reset_index(drop=True)


def extract_constituent_symbols(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return []
    candidate_columns = [column for column in df.columns if "symbol" in str(column).lower()]
    if not candidate_columns:
        candidate_columns = [df.columns[0]]
    series = df[candidate_columns[0]].astype(str).str.strip().str.upper()
    symbols = [value for value in series.tolist() if value and value != "NAN"]
    return list(dict.fromkeys(symbols))


def fetch_official_nifty50_constituents() -> pd.DataFrame:
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,application/octet-stream,text/plain,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    last_error: Optional[Exception] = None
    for url in NIFTY50_CONSTITUENT_SOURCES:
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as response:
                content = response.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(content))
            if not df.empty:
                return df
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Unable to fetch the official NIFTY 50 constituents feed. Last error: {last_error}")


def load_cached_nifty50_constituents() -> pd.DataFrame:
    if NIFTY50_CONSTITUENTS_CACHE_PATH.exists():
        return pd.read_csv(NIFTY50_CONSTITUENTS_CACHE_PATH)
    return pd.DataFrame()


def save_nifty50_constituents_status(status: Dict[str, Any]) -> None:
    save_json_file(NIFTY50_CONSTITUENTS_STATUS_PATH, status)


def load_nifty50_constituents_status() -> Dict[str, Any]:
    return load_json_file(
        NIFTY50_CONSTITUENTS_STATUS_PATH,
        {
            "last_checked_at": None,
            "last_source_url": None,
            "last_symbols": [],
        },
    )


def load_current_nifty50_constituents(instruments: pd.DataFrame) -> pd.DataFrame:
    log(
        "Universe source check: Zerodha's instrument dump does not contain authoritative NIFTY 50 membership, "
        "so the script checks the official NIFTY constituent feed on every run and then intersects it with Zerodha tradables."
    )
    previous_status = load_nifty50_constituents_status()
    previous_symbols = [str(value).upper() for value in previous_status.get("last_symbols", [])]
    cached = load_cached_nifty50_constituents()
    fetched_df = pd.DataFrame()
    source_url = None
    fetch_error = None
    for url in NIFTY50_CONSTITUENT_SOURCES:
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "text/csv,application/octet-stream,text/plain,*/*",
                    "Referer": "https://www.nseindia.com/",
                },
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                content = response.read().decode("utf-8", errors="ignore")
            candidate = pd.read_csv(io.StringIO(content))
            if not candidate.empty:
                fetched_df = candidate
                source_url = url
                break
        except Exception as exc:
            fetch_error = exc
    if not fetched_df.empty:
        fetched_df.to_csv(NIFTY50_CONSTITUENTS_CACHE_PATH, index=False)
        current_symbols = extract_constituent_symbols(fetched_df)
        added = sorted(set(current_symbols) - set(previous_symbols))
        removed = sorted(set(previous_symbols) - set(current_symbols))
        log(
            f"Universe source check: fetched {len(current_symbols)} current NIFTY 50 constituents from the official feed."
        )
        if added or removed:
            log(
                "Universe source update detected: "
                f"added={added if added else []}, removed={removed if removed else []}"
            )
        else:
            log("Universe source check: no constituent changes were detected versus the previously saved list.")
        save_nifty50_constituents_status(
            {
                "last_checked_at": datetime.now().isoformat(),
                "last_source_url": source_url,
                "last_symbols": current_symbols,
            }
        )
        source_df = fetched_df.copy()
    elif not cached.empty:
        source_df = cached.copy()
        current_symbols = extract_constituent_symbols(source_df)
        log(
            "Universe source check: the official constituent feed could not be refreshed in this run, "
            f"so the script is using the saved constituent cache instead. Last fetch error: {fetch_error}"
        )
    else:
        source_df = pd.DataFrame({"Symbol": DEFAULT_NIFTY50_SYMBOLS})
        current_symbols = list(DEFAULT_NIFTY50_SYMBOLS)
        log(
            "Universe source check: no official or cached constituent file was available, "
            "so the script is falling back to the built-in backup list."
        )

    available = set(instruments["tradingsymbol"].astype(str).str.upper())
    current_symbols = [symbol for symbol in current_symbols if symbol in available]
    missing_from_zerodha = sorted(set(extract_constituent_symbols(source_df)) - available)
    if missing_from_zerodha:
        log(
            "Universe source check: the official constituent list includes symbols not currently tradable in the Zerodha dump: "
            f"{missing_from_zerodha}"
        )
    log(
        f"Universe source check: {len(current_symbols)} official NIFTY 50 constituents are currently available in the Zerodha instrument dump."
    )
    return source_df


def default_universe_symbols(instruments: pd.DataFrame) -> List[str]:
    source_df = load_current_nifty50_constituents(instruments)
    source_symbols = extract_constituent_symbols(source_df)
    available = set(instruments["tradingsymbol"].astype(str).str.upper())
    selected = [symbol for symbol in source_symbols if symbol in available]
    missing = [symbol for symbol in source_symbols if symbol not in available]
    log(f"Default universe source: current official NIFTY 50 constituent set with {len(selected)} symbols available in the current Zerodha instrument dump.")
    if missing:
        log(f"Current official NIFTY 50 symbols missing from the current instrument dump: {missing}")
    return selected


def symbol_data_path(symbol: str, use_parquet: bool = True) -> Path:
    return DATA_DIR / f"{symbol}{'.parquet' if use_parquet else '.csv'}"


def load_symbol_cache(symbol: str, config: SystemConfig) -> Optional[pd.DataFrame]:
    parquet_path = symbol_data_path(symbol, True)
    csv_path = symbol_data_path(symbol, False)
    if parquet_path.exists():
        cached = pd.read_parquet(parquet_path)
        if "date" in cached.columns:
            cached["date"] = normalize_datetime_series(cached["date"])
        return cached
    if csv_path.exists():
        cached = pd.read_csv(csv_path, parse_dates=["date"])
        if "date" in cached.columns:
            cached["date"] = normalize_datetime_series(cached["date"])
        return cached
    return None


def cache_last_updated(symbol: str) -> Optional[str]:
    manifest = load_manifest()
    details = manifest.get("symbols", {}).get(symbol, {})
    return details.get("last_updated")


def summarize_local_cache(symbols: List[str], config: SystemConfig) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for symbol in symbols:
        cached = load_symbol_cache(symbol, config)
        last_updated = cache_last_updated(symbol)
        if cached is None or cached.empty:
            rows.append(
                {
                    "symbol": symbol,
                    "cached_rows": 0,
                    "start": pd.NaT,
                    "end": pd.NaT,
                    "last_updated": last_updated,
                    "status": "missing",
                }
            )
            continue
        rows.append(
            {
                "symbol": symbol,
                "cached_rows": int(len(cached)),
                "start": pd.to_datetime(cached["date"]).min(),
                "end": pd.to_datetime(cached["date"]).max(),
                "last_updated": last_updated,
                "status": "cached",
            }
        )
    return pd.DataFrame(rows)


def describe_historical_download_status(cache_summary: pd.DataFrame, config: SystemConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    downloaded_from = pd.to_datetime(cache_summary["start"], errors="coerce").min() if not cache_summary.empty else pd.NaT
    downloaded_to = pd.to_datetime(cache_summary["end"], errors="coerce").max() if not cache_summary.empty else pd.NaT
    downloaded_rows = []
    for capability in HISTORICAL_DATA_CAPABILITIES:
        if capability["downloaded_now"]:
            downloaded_rows.append(
                {
                    "data_type": capability["data_type"],
                    "details": capability["details"],
                    "from_date": downloaded_from,
                    "to_date": downloaded_to,
                    "status": "downloaded",
                }
            )
    not_downloaded_rows = []
    for capability in HISTORICAL_DATA_CAPABILITIES:
        if not capability["downloaded_now"]:
            not_downloaded_rows.append(
                {
                    "data_type": capability["data_type"],
                    "details": capability["details"],
                    "status": "available_from_zerodha_not_downloaded",
                }
            )
    return pd.DataFrame(downloaded_rows), pd.DataFrame(not_downloaded_rows)


def save_symbol_cache(symbol: str, df: pd.DataFrame, config: SystemConfig) -> Path:
    try:
        if config.use_parquet:
            path = symbol_data_path(symbol, True)
            df.to_parquet(path, index=False)
            return path
    except Exception:
        pass
    path = symbol_data_path(symbol, False)
    df.to_csv(path, index=False)
    return path


def maybe_update_symbol_history(kite: Any, symbol: str, instrument_row: pd.Series, config: SystemConfig) -> pd.DataFrame:
    cached = load_symbol_cache(symbol, config)
    if cached is not None and not cached.empty and not config.refresh_existing_data and not config.rebuild_historical_cache:
        last_updated = cache_last_updated(symbol)
        log(
            f"{symbol}: using existing local cache with {len(cached)} rows "
            f"from {pd.to_datetime(cached['date']).min()} to {pd.to_datetime(cached['date']).max()} "
            f"(last updated: {last_updated})."
        )
        return cached
    try:
        return update_symbol_history(kite, symbol, instrument_row, config)
    except Exception as exc:
        if cached is not None and not cached.empty:
            log(
                f"{symbol}: update path failed with {type(exc).__name__}: {exc}. "
                "The script will keep using the saved cache for this symbol in the current run."
            )
            return cached
        raise


def fetch_historical_batched(kite: Any, instrument_token: int, start_dt: datetime, end_dt: datetime, config: SystemConfig) -> pd.DataFrame:
    cursor = to_naive_datetime(start_dt)
    end_dt = to_naive_datetime(end_dt)
    frames: List[pd.DataFrame] = []
    while cursor < end_dt:
        batch_end = min(cursor + timedelta(days=config.minute_batch_days), end_dt)
        rows = safe_kite_call(
            kite.historical_data,
            instrument_token,
            cursor,
            batch_end,
            config.interval,
            config=config,
            endpoint_name="historical_data",
        )
        batch = pd.DataFrame(rows)
        if not batch.empty:
            frames.append(batch)
        cursor = batch_end + timedelta(minutes=1)
        time.sleep(config.historical_pause_seconds)
    if not frames:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date"]).sort_values("date")
    out["date"] = normalize_datetime_series(out["date"])
    return out.reset_index(drop=True)


def update_symbol_history(kite: Any, symbol: str, instrument_row: pd.Series, config: SystemConfig) -> pd.DataFrame:
    with timed_step(
        f"Update history for {symbol}",
        f"Local cache for {symbol} is refreshed with minute OHLCV data and row count is updated.",
    ):
        token = int(instrument_row["instrument_token"])
        existing = load_symbol_cache(symbol, config)
        end_dt = datetime.now()
        if config.rebuild_historical_cache:
            start_dt = end_dt - timedelta(days=int(config.months_of_history * 30.5))
            existing = None
            log(f"{symbol}: full historical cache rebuild requested, fetching a fresh history from {start_dt} to {end_dt}.")
        elif existing is not None and not existing.empty:
            existing["date"] = normalize_datetime_series(existing["date"])
            start_dt = to_naive_datetime(existing["date"].max()) - timedelta(days=1)
            log(f"{symbol}: found {len(existing)} cached rows, fetching incremental update from {start_dt} to {end_dt}.")
        else:
            start_dt = end_dt - timedelta(days=int(config.months_of_history * 30.5))
            log(f"{symbol}: no local cache found, fetching full history from {start_dt} to {end_dt}.")
        try:
            fresh = fetch_historical_batched(kite, token, start_dt, end_dt, config)
        except Exception as exc:
            if existing is not None and not existing.empty:
                log(
                    f"{symbol}: historical download failed with {type(exc).__name__}: {exc}. "
                    "Falling back to the last good local cache so the run can continue."
                )
                return existing
            raise
        if existing is not None and not existing.empty:
            fresh = pd.concat([existing, fresh], ignore_index=True)
        fresh = fresh.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        fresh["symbol"] = symbol
        fresh["exchange"] = instrument_row["exchange"]
        fresh["instrument_token"] = token
        save_symbol_cache(symbol, fresh, config)
        manifest = load_manifest()
        manifest["symbols"][symbol] = {"last_updated": datetime.now().isoformat(), "rows": int(len(fresh))}
        save_manifest(manifest)
        log(f"{symbol}: cache refresh completed with {len(fresh)} total rows.")
        return fresh


def summarize_history(history: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for symbol, df in history.items():
        if df.empty:
            continue
        rows.append(
            {
                "symbol": symbol,
                "rows": len(df),
                "start": pd.to_datetime(df["date"]).min(),
                "end": pd.to_datetime(df["date"]).max(),
                "avg_volume": df["volume"].mean(),
                "avg_turnover": (df["close"] * df["volume"]).mean(),
                "volatility": df["close"].pct_change().std() * math.sqrt(375),
            }
        )
    return pd.DataFrame(rows).sort_values("symbol").reset_index(drop=True)


def load_cached_sector_reference_history(
    instruments: pd.DataFrame,
    config: SystemConfig,
    required_symbols: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    universe_symbols = default_universe_symbols(instruments)
    if required_symbols:
        required_set = set(required_symbols)
        universe_symbols = [symbol for symbol in universe_symbols if symbol in required_set or symbol not in required_set]
    history: Dict[str, pd.DataFrame] = {}
    missing_cache_symbols: List[str] = []
    for symbol in universe_symbols:
        cached = load_symbol_cache(symbol, config)
        if cached is None or cached.empty:
            missing_cache_symbols.append(symbol)
            continue
        cached = cached.copy()
        cached["date"] = normalize_datetime_series(cached["date"])
        history[symbol] = cached
    if missing_cache_symbols:
        log(
            "Sector reference universe: "
            f"{len(missing_cache_symbols)} official NIFTY 50 symbols had no local cache and were skipped for sector context."
        )
    log(
        "Sector reference universe: loaded "
        f"{len(history)} cached symbols to compute broader sector features."
    )
    return history


def rank_universe(history: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    ranked = summarize_history(history).rename(columns={"avg_volume": "average_volume", "avg_turnover": "turnover"})
    if ranked.empty:
        return ranked
    for col in ["average_volume", "turnover", "volatility"]:
        ranked[f"{col}_rank"] = ranked[col].rank(ascending=False, method="average")
    ranked["composite_rank"] = ranked[[c for c in ranked.columns if c.endswith("_rank")]].mean(axis=1)
    return ranked.sort_values("composite_rank").reset_index(drop=True)


def run_length_by_group(mask: np.ndarray) -> np.ndarray:
    lengths = np.zeros(len(mask), dtype=np.int32)
    start = 0
    while start < len(mask):
        if not mask[start]:
            start += 1
            continue
        end = start
        while end < len(mask) and mask[end]:
            end += 1
        lengths[start:end] = end - start
        start = end
    return lengths


def align_history_to_shared_calendar(
    history: Dict[str, pd.DataFrame],
    config: SystemConfig,
    context_label: str,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    usable_history: Dict[str, pd.DataFrame] = {}
    bounds_rows: List[Dict[str, Any]] = []
    for symbol, df in history.items():
        if df is None or df.empty or "date" not in df.columns:
            continue
        ordered = df.sort_values("date").drop_duplicates(subset=["date"]).copy()
        ordered["date"] = normalize_datetime_series(ordered["date"])
        usable_history[symbol] = ordered
        bounds_rows.append(
            {
                "symbol": symbol,
                "start": pd.to_datetime(ordered["date"]).min(),
                "end": pd.to_datetime(ordered["date"]).max(),
                "rows": int(len(ordered)),
            }
        )
    if not usable_history:
        return history, pd.DataFrame()

    bounds = pd.DataFrame(bounds_rows)
    common_start = pd.to_datetime(bounds["start"]).max()
    common_end = pd.to_datetime(bounds["end"]).min()
    if pd.isna(common_start) or pd.isna(common_end) or common_start > common_end:
        log(f"{context_label}: unable to build a shared minute calendar because the symbol coverage windows do not overlap.")
        return usable_history, pd.DataFrame()

    shared_calendar = pd.DatetimeIndex([])
    for df in usable_history.values():
        mask = (pd.to_datetime(df["date"]) >= common_start) & (pd.to_datetime(df["date"]) <= common_end)
        shared_calendar = shared_calendar.union(pd.DatetimeIndex(pd.to_datetime(df.loc[mask, "date"])))
    shared_calendar = shared_calendar.sort_values()
    log(
        f"{context_label}: shared minute calendar built from {common_start} to {common_end} "
        f"with {len(shared_calendar)} timestamps across {len(usable_history)} symbols."
    )

    aligned_history: Dict[str, pd.DataFrame] = {}
    summary_rows: List[Dict[str, Any]] = []
    for symbol, df in usable_history.items():
        windowed = df[(pd.to_datetime(df["date"]) >= common_start) & (pd.to_datetime(df["date"]) <= common_end)].copy()
        original_index = pd.DatetimeIndex(pd.to_datetime(windowed["date"]))
        aligned = windowed.set_index("date").reindex(shared_calendar)
        missing_mask = ~aligned.index.isin(original_index)
        aligned["bar_missing_flag"] = missing_mask.astype("int8")
        aligned["imputed_bar_flag"] = np.zeros(len(aligned), dtype=np.int8)
        aligned["symbol"] = symbol
        if "exchange" in df.columns:
            exchange_value = df["exchange"].dropna().iloc[0] if not df["exchange"].dropna().empty else config.exchange
            aligned["exchange"] = exchange_value
        if "instrument_token" in df.columns:
            token_series = df["instrument_token"].dropna()
            if not token_series.empty:
                aligned["instrument_token"] = token_series.iloc[0]

        imputed_count = 0
        if missing_mask.any() and config.autofill_missing_data:
            session_dates = pd.Series(pd.DatetimeIndex(aligned.index).date, index=aligned.index)
            missing_series = pd.Series(missing_mask, index=aligned.index)
            filled_close = aligned.groupby(session_dates, sort=False)["close"].ffill()
            gap_run_lengths = pd.Series(np.zeros(len(aligned), dtype=np.int32), index=aligned.index)
            for _, session_mask in session_dates.groupby(session_dates, sort=False):
                idx = session_mask.index
                session_missing = missing_series.loc[idx].to_numpy(dtype=bool, copy=False)
                gap_run_lengths.loc[idx] = run_length_by_group(session_missing)
            fillable_mask = missing_mask & filled_close.notna() & (gap_run_lengths <= int(config.autofill_max_gap_bars))
            if fillable_mask.any():
                fill_values = filled_close.loc[fillable_mask]
                for column in ["open", "high", "low", "close"]:
                    if column in aligned.columns:
                        aligned.loc[fillable_mask, column] = fill_values.to_numpy(copy=False)
                if "volume" in aligned.columns:
                    aligned.loc[fillable_mask, "volume"] = 0.0
                aligned.loc[fillable_mask, "imputed_bar_flag"] = 1
                imputed_count = int(fillable_mask.sum())
        remaining_missing = int(((aligned["bar_missing_flag"] == 1) & (aligned["imputed_bar_flag"] == 0)).sum())
        summary_rows.append(
            {
                "symbol": symbol,
                "rows_on_shared_calendar": int(len(aligned)),
                "missing_bars_detected": int(missing_mask.sum()),
                "bars_autofilled": int(imputed_count),
                "bars_left_missing": remaining_missing,
                "shared_start": common_start,
                "shared_end": common_end,
            }
        )
        aligned = aligned.reset_index().rename(columns={"index": "date"})
        float64_cols = aligned.select_dtypes(include=["float64"]).columns
        if len(float64_cols) > 0:
            aligned[float64_cols] = aligned[float64_cols].astype("float32")
        aligned_history[symbol] = aligned

    summary = pd.DataFrame(summary_rows).sort_values("symbol").reset_index(drop=True)
    total_missing = int(summary["missing_bars_detected"].sum()) if not summary.empty else 0
    total_filled = int(summary["bars_autofilled"].sum()) if not summary.empty else 0
    total_left = int(summary["bars_left_missing"].sum()) if not summary.empty else 0
    if total_missing > 0:
        log(
            f"{context_label}: detected {total_missing} missing bars across the shared calendar. "
            f"Autofilled={total_filled}, left missing={total_left}."
        )
        if config.autofill_missing_data:
            log(
                f"{context_label}: autofill rule applied only to same-session missing runs of at most "
                f"{config.autofill_max_gap_bars} bar(s) when a prior observed close existed earlier that day; "
                "those bars were filled with previous-tick prices and volume=0, while longer or session-opening gaps were left missing."
            )
        else:
            log(
                f"{context_label}: autofill is disabled, so missing bars remain NaN with bar_missing_flag=1 and imputed_bar_flag=0."
            )
    else:
        log(f"{context_label}: no missing bars were detected on the shared calendar.")
    return aligned_history, summary


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([(df["high"] - df["low"]), (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def intraday_vwap(df: pd.DataFrame) -> pd.Series:
    session = pd.to_datetime(df["date"]).dt.date
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical_price * df["volume"]
    return pv.groupby(session).cumsum() / df["volume"].groupby(session).cumsum().replace(0, np.nan)


def rolling_percentile(series: pd.Series, window: int, quantile: float) -> pd.Series:
    return series.rolling(window, min_periods=max(20, window // 5)).quantile(quantile)


def rolling_last_value_percentile(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(30, window // 5)).apply(
        lambda x: float(pd.Series(x).rank(pct=True).iloc[-1]),
        raw=False,
    )


def bars_for_days(days: int) -> int:
    return days * TRADING_MINUTES_PER_DAY


def time_since_last_event(mask: pd.Series) -> pd.Series:
    counter = np.arange(len(mask))
    last_seen = np.where(mask.fillna(False), counter, np.nan)
    last_seen = pd.Series(last_seen, index=mask.index).ffill()
    return pd.Series(counter, index=mask.index) - last_seen


def load_optional_external_dataset(name: str) -> pd.DataFrame:
    path = OPTIONAL_EXTERNAL_DATASETS[name]
    if not path.exists():
        log(f"Optional external dataset not found for {name}: expected {path}")
        return pd.DataFrame()
    log(f"Loading optional external dataset for {name} from {path}")
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def market_state_path(label: str) -> Path:
    safe = label.replace(" ", "_").replace("/", "_")
    return LIVE_MARKET_STATE_DIR / f"{safe}.parquet"


def load_exchange_instruments(kite: Any, exchange: str, config: SystemConfig, refresh: bool = False) -> pd.DataFrame:
    manifest = load_manifest()
    path = DATA_DIR / f"instruments_{exchange}_{datetime.now().date().isoformat()}.csv"
    if path.exists() and not refresh:
        log(f"Using cached {exchange} instrument dump from {path}")
        return pd.read_csv(path)
    log(f"Downloading fresh {exchange} instrument dump from Zerodha.")
    df = pd.DataFrame(safe_kite_call(kite.instruments, exchange, config=config, endpoint_name=f"instruments_{exchange.lower()}"))
    df.to_csv(path, index=False)
    manifest[f"last_{exchange.lower()}_instruments_update"] = datetime.now().isoformat()
    save_manifest(manifest)
    log(f"Saved {exchange} instrument dump to {path}")
    return df


def fetch_cached_market_history(
    kite: Any,
    instruments: pd.DataFrame,
    tradingsymbol: str,
    start_dt: datetime,
    end_dt: datetime,
    config: SystemConfig,
    interval: str = "day",
    refresh: bool = False,
) -> pd.DataFrame:
    path = market_state_path(f"{tradingsymbol}_{interval}")
    if path.exists() and not refresh:
        log(f"Using cached market-state history for {tradingsymbol} [{interval}] from {path}")
        cached = pd.read_parquet(path)
        if "date" in cached.columns:
            cached["date"] = normalize_datetime_series(cached["date"])
        return cached
    rows = instruments[(instruments["tradingsymbol"].astype(str) == tradingsymbol) & (instruments["exchange"].astype(str) == "NSE")]
    if rows.empty:
        log(f"Market-state history for {tradingsymbol} [{interval}] is unavailable in the current instrument universe.")
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    token = int(rows.iloc[0]["instrument_token"])
    log(f"Downloading market-state history for {tradingsymbol} [{interval}] from {start_dt} to {end_dt}.")
    history = fetch_historical_batched(kite, token, start_dt, end_dt, SystemConfig(**{**asdict(config), "interval": interval}))
    if not history.empty:
        history.to_parquet(path, index=False)
        log(f"Saved market-state history for {tradingsymbol} [{interval}] to {path}")
    return history


def build_daily_tail_features(group: pd.DataFrame) -> pd.DataFrame:
    daily = (
        group.set_index("date")
        .resample("1D")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
        .reset_index()
    )
    daily["daily_return"] = daily["close"].pct_change()
    daily["monthly_max_daily_return"] = daily["daily_return"].rolling(21, min_periods=10).max()
    daily["monthly_min_daily_return"] = daily["daily_return"].rolling(21, min_periods=10).min()
    daily["tail_event_fraction_21d"] = daily["daily_return"].rolling(21, min_periods=10).apply(
        lambda x: float(np.mean(np.abs(x - np.nanmean(x)) > 2 * np.nanstd(x))) if np.nanstd(x) > 0 else 0.0,
        raw=False,
    )
    daily["daily_downside_semivariance_21d"] = daily["daily_return"].rolling(21, min_periods=10).apply(
        lambda x: float(np.mean(np.square(np.minimum(x, 0.0)))),
        raw=False,
    )
    daily["daily_realized_skew_21d"] = daily["daily_return"].rolling(21, min_periods=10).skew()
    daily["trade_date"] = daily["date"].dt.date
    return daily[
        [
            "trade_date",
            "monthly_max_daily_return",
            "monthly_min_daily_return",
            "tail_event_fraction_21d",
            "daily_downside_semivariance_21d",
            "daily_realized_skew_21d",
        ]
    ]


def compute_drawdown_depth(close: pd.Series, window: int) -> pd.Series:
    rolling_peak = close.rolling(window, min_periods=max(5, window // 3)).max()
    return (close / rolling_peak) - 1.0


def rolling_time_since_peak(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=max(5, window // 3)).apply(
        lambda x: float(len(x) - 1 - int(np.argmax(x))),
        raw=True,
    )


def consecutive_drawdown_duration(close: pd.Series, window: int) -> pd.Series:
    peak = close.rolling(window, min_periods=max(5, window // 3)).max()
    below_peak = (close < peak).astype(int)
    duration = np.zeros(len(close), dtype=np.float32)
    run = 0.0
    for idx, flag in enumerate(below_peak.to_numpy()):
        run = run + 1.0 if flag else 0.0
        duration[idx] = run
    return pd.Series(duration, index=close.index)


def signed_run_length(returns: pd.Series) -> pd.Series:
    signs = np.sign(returns.fillna(0.0).to_numpy())
    out = np.zeros(len(signs), dtype=np.float32)
    run_sign = 0.0
    run_len = 0.0
    for idx, sign in enumerate(signs):
        if sign == 0:
            run_sign = 0.0
            run_len = 0.0
            out[idx] = 0.0
            continue
        if sign == run_sign:
            run_len += 1.0
        else:
            run_sign = sign
            run_len = 1.0
        out[idx] = run_len * run_sign
    return pd.Series(out, index=returns.index)


def rolling_longest_run(signs: pd.Series, window: int, positive: bool = True) -> pd.Series:
    target = 1 if positive else -1
    def _longest(arr: np.ndarray) -> float:
        longest = 0
        current = 0
        for value in arr:
            if int(value) == target:
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        return float(longest)
    return signs.rolling(window, min_periods=max(5, window // 3)).apply(_longest, raw=True)


def efficiency_ratio(close: pd.Series, window: int) -> pd.Series:
    displacement = close.diff(window).abs()
    path_length = close.diff().abs().rolling(window, min_periods=max(5, window // 3)).sum()
    return displacement / path_length.replace(0, np.nan)


def variance_ratio(returns: pd.Series, window: int, horizon: int = 5) -> pd.Series:
    one_var = returns.rolling(window, min_periods=max(horizon + 2, window // 3)).var()
    k_ret = returns.rolling(horizon, min_periods=horizon).sum()
    k_var = k_ret.rolling(window, min_periods=max(horizon + 2, window // 3)).var()
    return k_var / (horizon * one_var.replace(0, np.nan))


def bipower_variation(returns: pd.Series, window: int) -> pd.Series:
    abs_r = returns.abs()
    bipower = (math.pi / 2.0) * (abs_r * abs_r.shift(1)).rolling(window, min_periods=max(5, window // 3)).sum()
    return bipower


def rolling_tail_counts(returns: pd.Series, window: int, positive: bool = True) -> pd.Series:
    rolling_std = returns.rolling(window, min_periods=max(5, window // 3)).std()
    threshold = 2.0 * rolling_std
    if positive:
        events = (returns > threshold).astype(float)
    else:
        events = (returns < -threshold).astype(float)
    return events.rolling(window, min_periods=max(5, window // 3)).sum()


def ordinal_pattern_code(close: pd.Series) -> pd.Series:
    values = close.to_numpy()
    codes = np.full(len(values), np.nan, dtype=np.float32)
    for idx in range(2, len(values)):
        triple = values[idx - 2 : idx + 1]
        order = tuple(np.argsort(np.argsort(triple)))
        mapping = {
            (0, 1, 2): 0,
            (2, 1, 0): 1,
            (0, 2, 1): 2,
            (1, 0, 2): 3,
            (1, 2, 0): 4,
            (2, 0, 1): 5,
        }
        codes[idx] = float(mapping.get(order, np.nan))
    return pd.Series(codes, index=close.index)


def rolling_ordinal_entropy(codes: pd.Series, window: int) -> pd.Series:
    def _entropy(arr: np.ndarray) -> float:
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return np.nan
        counts = np.bincount(arr.astype(int), minlength=6).astype(float)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        return float(-(probs * np.log(probs)).sum() / np.log(6.0))
    return codes.rolling(window, min_periods=max(5, window // 3)).apply(_entropy, raw=True)


def rolling_monotonic_share(codes: pd.Series, window: int) -> pd.Series:
    monotonic = codes.isin([0.0, 1.0]).astype(float)
    return monotonic.rolling(window, min_periods=max(5, window // 3)).mean()


def rolling_autocorrelation(series: pd.Series, window: int) -> pd.Series:
    def _acf(arr: np.ndarray) -> float:
        if len(arr) < 3:
            return np.nan
        x = arr[:-1]
        y = arr[1:]
        if np.std(x) == 0 or np.std(y) == 0:
            return np.nan
        return float(np.corrcoef(x, y)[0, 1])
    return series.rolling(window, min_periods=max(5, window // 3)).apply(_acf, raw=True)


def fetch_live_quote_microstructure(kite: Any, symbols: List[str], config: SystemConfig) -> pd.DataFrame:
    instrument_keys = [f"NSE:{symbol}" for symbol in symbols]
    if not instrument_keys:
        return pd.DataFrame()
    log(f"Pulling live top-5 quote depth snapshots for {len(instrument_keys)} NSE symbols.")
    snapshot = safe_kite_call(kite.quote, *instrument_keys, config=config, endpoint_name="quote")
    rows: List[Dict[str, Any]] = []
    timestamp = pd.Timestamp(datetime.now())
    for key, payload in snapshot.items():
        symbol = key.split(":", 1)[1]
        depth = payload.get("depth", {})
        buy_levels = depth.get("buy", [])[:5]
        sell_levels = depth.get("sell", [])[:5]
        bid = float(buy_levels[0].get("price", np.nan)) if buy_levels else np.nan
        ask = float(sell_levels[0].get("price", np.nan)) if sell_levels else np.nan
        row = {
            "date": timestamp,
            "symbol": symbol,
            "bid_ask_spread": ask - bid if not np.isnan(ask) and not np.isnan(bid) else np.nan,
            "total_qty_imbalance": np.nan,
            "total_depth_quantity": np.nan,
            "depth_slope": np.nan,
        }
        buy_total_qty = float(payload.get("total_buy_quantity", np.nan))
        sell_total_qty = float(payload.get("total_sell_quantity", np.nan))
        denom = buy_total_qty + sell_total_qty
        row["total_qty_imbalance"] = (buy_total_qty - sell_total_qty) / denom if denom and not np.isnan(denom) else np.nan
        row["total_depth_quantity"] = denom if denom and not np.isnan(denom) else np.nan
        level_imbalances = []
        for level in range(5):
            bid_qty = float(buy_levels[level].get("quantity", 0.0)) if level < len(buy_levels) else 0.0
            ask_qty = float(sell_levels[level].get("quantity", 0.0)) if level < len(sell_levels) else 0.0
            denom = bid_qty + ask_qty
            imbalance = (bid_qty - ask_qty) / denom if denom else np.nan
            row[f"depth_imbalance_l{level + 1}"] = imbalance
            level_imbalances.append(imbalance)
        valid_imbalances = [x for x in level_imbalances if not np.isnan(x)]
        row["depth_imbalance_top5"] = float(np.nanmean(valid_imbalances)) if valid_imbalances else np.nan
        if len(valid_imbalances) >= 2:
            row["depth_slope"] = float(valid_imbalances[0] - valid_imbalances[-1])
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    snapshot_path = LIVE_MARKET_STATE_DIR / "live_microstructure_snapshots.parquet"
    if snapshot_path.exists():
        old = pd.read_parquet(snapshot_path)
        out = pd.concat([old, out], ignore_index=True).tail(5000)
    out.to_parquet(snapshot_path, index=False)
    log(f"Saved live microstructure snapshot history to {snapshot_path}")
    return out.groupby("symbol").tail(1).reset_index(drop=True)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_price(spot: float, strike: float, time_to_expiry: float, rate: float, vol: float, option_type: str) -> float:
    if vol <= 0 or time_to_expiry <= 0 or spot <= 0 or strike <= 0:
        return 0.0
    sqrt_t = math.sqrt(time_to_expiry)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * time_to_expiry) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    if option_type.upper() == "CE":
        return spot * normal_cdf(d1) - strike * math.exp(-rate * time_to_expiry) * normal_cdf(d2)
    return strike * math.exp(-rate * time_to_expiry) * normal_cdf(-d2) - spot * normal_cdf(-d1)


def implied_volatility(spot: float, strike: float, time_to_expiry: float, rate: float, market_price: float, option_type: str) -> float:
    low, high = 1e-4, 3.0
    if market_price <= 0 or time_to_expiry <= 0:
        return np.nan
    for _ in range(60):
        mid = 0.5 * (low + high)
        model_price = black_scholes_price(spot, strike, time_to_expiry, rate, mid, option_type)
        if abs(model_price - market_price) < 1e-5:
            return mid
        if model_price > market_price:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)


def compute_option_state_features(kite: Any, _: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    log("Preparing Nifty option-state snapshot features from current Zerodha NFO quotes.")
    try:
        nfo_instruments = load_exchange_instruments(kite, "NFO", config, refresh=config.refresh_existing_data)
    except Exception as exc:
        log(f"Option-state pull skipped because NFO instruments could not be loaded: {exc}")
        return pd.DataFrame()
    if nfo_instruments.empty:
        log("Option-state pull skipped because the NFO instrument dump is empty.")
        return pd.DataFrame()
    options = nfo_instruments[
        nfo_instruments["tradingsymbol"].astype(str).str.contains("NIFTY", case=False, na=False)
        & nfo_instruments["instrument_type"].astype(str).isin(["CE", "PE"])
    ].copy()
    if options.empty:
        log("Option-state pull skipped because no NIFTY options were found in the NFO instrument dump.")
        return pd.DataFrame()
    options["expiry"] = pd.to_datetime(options["expiry"], errors="coerce")
    today = pd.Timestamp(datetime.now().date())
    valid_expiries = options.loc[options["expiry"] >= today, "expiry"].dropna().sort_values().unique()
    if len(valid_expiries) == 0:
        log("Option-state pull skipped because no valid future NIFTY expiry was available.")
        return pd.DataFrame()
    nearest_expiry = pd.Timestamp(valid_expiries[0])
    option_slice = options[options["expiry"] == nearest_expiry].copy()
    if option_slice.empty:
        log("Option-state pull skipped because the nearest NIFTY expiry returned no option rows.")
        return pd.DataFrame()
    underlying_quote = safe_kite_call(kite.quote, "NSE:NIFTY 50", config=config, endpoint_name="quote")
    spot = float(underlying_quote.get("NSE:NIFTY 50", {}).get("last_price", np.nan))
    if np.isnan(spot):
        log("Option-state pull skipped because the live NIFTY 50 spot quote was unavailable.")
        return pd.DataFrame()
    option_slice["strike_distance"] = (option_slice["strike"].astype(float) - spot).abs()
    strike_window = option_slice.sort_values("strike_distance")["strike"].drop_duplicates().head(40).tolist()
    option_slice = option_slice[option_slice["strike"].isin(strike_window)]
    quote_keys = [f"NFO:{symbol}" for symbol in option_slice["tradingsymbol"].astype(str).tolist()]
    if not quote_keys:
        log("Option-state pull skipped because there were no option quote keys after strike filtering.")
        return pd.DataFrame()
    option_quotes = safe_kite_call(kite.quote, *quote_keys, config=config, endpoint_name="quote")
    option_slice["quote_key"] = "NFO:" + option_slice["tradingsymbol"].astype(str)
    option_slice["last_price"] = option_slice["quote_key"].map(lambda k: option_quotes.get(k, {}).get("last_price", np.nan))
    option_slice["oi"] = option_slice["quote_key"].map(lambda k: option_quotes.get(k, {}).get("oi", np.nan))
    option_slice["volume"] = option_slice["quote_key"].map(lambda k: option_quotes.get(k, {}).get("volume", np.nan))
    option_slice = option_slice.dropna(subset=["last_price"])
    if option_slice.empty:
        log("Option-state pull skipped because option last prices were unavailable from the quote response.")
        return pd.DataFrame()
    time_to_expiry = max((nearest_expiry + pd.Timedelta(hours=15, minutes=30) - pd.Timestamp(datetime.now())).total_seconds(), 1.0) / (365.0 * 24.0 * 3600.0)
    atm_strike = min(strike_window, key=lambda x: abs(float(x) - spot))
    atm_call = option_slice[(option_slice["instrument_type"] == "CE") & (option_slice["strike"].astype(float) == float(atm_strike))]
    otm_put_candidates = option_slice[(option_slice["instrument_type"] == "PE") & (option_slice["strike"].astype(float) <= spot)]
    otm_put = otm_put_candidates.sort_values("strike", ascending=False).head(1)
    iv_call = np.nan
    iv_put = np.nan
    if not atm_call.empty:
        atm_call_row = atm_call.iloc[0]
        iv_call = implied_volatility(spot, float(atm_call_row["strike"]), time_to_expiry, 0.065, float(atm_call_row["last_price"]), "CE")
    if not otm_put.empty:
        otm_put_row = otm_put.iloc[0]
        iv_put = implied_volatility(spot, float(otm_put_row["strike"]), time_to_expiry, 0.065, float(otm_put_row["last_price"]), "PE")
    puts = option_slice[option_slice["instrument_type"] == "PE"]
    calls = option_slice[option_slice["instrument_type"] == "CE"]
    call_oi_sum = float(calls["oi"].fillna(0.0).sum())
    put_oi_sum = float(puts["oi"].fillna(0.0).sum())
    call_volume_sum = float(calls["volume"].fillna(0.0).sum())
    put_volume_sum = float(puts["volume"].fillna(0.0).sum())
    pcr_oi = float(put_oi_sum / call_oi_sum) if call_oi_sum > 0 else np.nan
    pcr_volume = float(put_volume_sum / call_volume_sum) if call_volume_sum > 0 else np.nan
    row = pd.DataFrame(
        [
            {
                "trade_date": pd.Timestamp(datetime.now().date()).date(),
                "nifty_option_smirk": iv_put - iv_call if not np.isnan(iv_put) and not np.isnan(iv_call) else np.nan,
                "pcr_volume": pcr_volume,
                "pcr_oi": pcr_oi,
            }
        ]
    )
    snapshot_path = LIVE_MARKET_STATE_DIR / "nifty_option_state.parquet"
    history = pd.read_parquet(snapshot_path) if snapshot_path.exists() else pd.DataFrame()
    history = pd.concat([history, row], ignore_index=True).drop_duplicates(subset=["trade_date"], keep="last")
    history["nifty_option_smirk_change"] = history["nifty_option_smirk"].diff()
    history["pcr_volume_z"] = (history["pcr_volume"] - history["pcr_volume"].rolling(20, min_periods=5).mean()) / history["pcr_volume"].rolling(20, min_periods=5).std()
    history["pcr_oi_z"] = (history["pcr_oi"] - history["pcr_oi"].rolling(20, min_periods=5).mean()) / history["pcr_oi"].rolling(20, min_periods=5).std()
    history.to_parquet(snapshot_path, index=False)
    log(f"Saved Nifty option-state snapshot history to {snapshot_path}")
    return history.tail(1)


def build_sector_context_features(df: pd.DataFrame, sector_reference_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    out = df
    reference = sector_reference_df if sector_reference_df is not None and not sector_reference_df.empty else out
    sector = out["symbol"].map(NIFTY50_SECTOR_MAP).fillna("NIFTY 50")
    reference_sector = reference["symbol"].map(NIFTY50_SECTOR_MAP).fillna("NIFTY 50")
    out["sector"] = sector

    sector_return_base = pd.DataFrame(
        {
            "date": reference["date"].to_numpy(copy=False),
            "sector": reference_sector.to_numpy(copy=False),
            "return_1": reference["return_1"].to_numpy(copy=False),
        }
    )
    sector_return = sector_return_base.groupby(["date", "sector"], sort=False)["return_1"].mean().astype("float32")
    sector_return_map = sector_return.reset_index().rename(columns={"return_1": "sector_return_1m"})
    row_key_df = pd.DataFrame({"date": out["date"].to_numpy(copy=False), "sector": sector.to_numpy(copy=False)})
    out = out.merge(sector_return_map, on=["date", "sector"], how="left")
    sector_return_series = pd.to_numeric(out["sector_return_1m"], errors="coerce").astype("float32")
    out["sector_relative_return_1m"] = (out["return_1"] - sector_return_series).astype("float32")

    sector_base = pd.DataFrame(
        {
            "date": sector_return_map["date"].to_numpy(copy=False),
            "sector": sector_return_map["sector"].to_numpy(copy=False),
            "sector_return_1m": sector_return_map["sector_return_1m"].to_numpy(copy=False),
        }
    ).sort_values(["sector", "date"]).reset_index(drop=True)
    sector_base["sector_lag_return_1m"] = sector_base.groupby("sector", sort=False)["sector_return_1m"].shift(1).astype("float32")
    sector_base["sector_lag_return_3m"] = sector_base.groupby("sector", sort=False)["sector_return_1m"].shift(3).astype("float32")
    sector_base["sector_lag_return_5m"] = sector_base.groupby("sector", sort=False)["sector_return_1m"].shift(5).astype("float32")
    sector_rank = sector_base.groupby("date", sort=False)["sector_return_1m"].rank(ascending=False, method="dense").astype("float32")
    sector_base["sector_rank_change"] = sector_rank.groupby(sector_base["sector"], sort=False).diff().astype("float32")

    sector_key = pd.MultiIndex.from_frame(sector_base[["date", "sector"]])
    row_key = pd.MultiIndex.from_arrays([out["date"].to_numpy(copy=False), sector.to_numpy(copy=False)])
    for column in ["sector_lag_return_1m", "sector_lag_return_3m", "sector_lag_return_5m", "sector_rank_change"]:
        mapping = pd.Series(sector_base[column].to_numpy(copy=False), index=sector_key)
        out[column] = mapping.reindex(row_key).to_numpy()

    breadth_vwap = (
        pd.DataFrame(
            {
                "date": reference["date"].to_numpy(copy=False),
                "sector": reference_sector.to_numpy(copy=False),
                "above_vwap": (pd.to_numeric(reference["vwap_deviation"], errors="coerce") > 0).astype("float32"),
            }
        )
        .groupby(["date", "sector"], sort=False)["above_vwap"]
        .mean()
        .reset_index()
        .rename(columns={"above_vwap": "sector_breadth_above_vwap"})
    )
    out = out.merge(breadth_vwap, on=["date", "sector"], how="left")
    ref_prev_day_high = reference.groupby("symbol", sort=False)["high"].transform(
        lambda s: s.rolling(TRADING_MINUTES_PER_DAY, min_periods=50).max().shift(1)
    )
    breadth_prev_high = (
        pd.DataFrame(
            {
                "date": reference["date"].to_numpy(copy=False),
                "sector": reference_sector.to_numpy(copy=False),
                "above_prev_day_high": (pd.to_numeric(reference["close"], errors="coerce") > ref_prev_day_high).astype("float32"),
            }
        )
        .groupby(["date", "sector"], sort=False)["above_prev_day_high"]
        .mean()
        .reset_index()
        .rename(columns={"above_prev_day_high": "sector_breadth_above_prev_day_high"})
    )
    out = out.merge(breadth_prev_high, on=["date", "sector"], how="left")
    return out


def merge_market_context_features(
    df: pd.DataFrame,
    kite: Any,
    nse_instruments: pd.DataFrame,
    config: SystemConfig,
    enable_live_snapshots: bool = False,
) -> pd.DataFrame:
    out = df
    if out.empty:
        return out
    if not config.enable_auxiliary_market_downloads:
        log("Auxiliary market-state downloads are disabled. Using only bar-derived features already present in the dataset.")
        return out
    log("Auxiliary market-state feature pass starting.")
    log("Expected data pulls: India VIX history, optional live quote depth snapshots, Nifty options state snapshots, and optional external FPI/fundamental files.")
    start_dt = to_naive_datetime(pd.to_datetime(out["date"]).min() - pd.Timedelta(days=400))
    end_dt = to_naive_datetime(pd.to_datetime(out["date"]).max() + pd.Timedelta(days=2))
    vix_history = fetch_cached_market_history(kite, nse_instruments, "INDIA VIX", start_dt, end_dt, config, interval="day", refresh=config.refresh_existing_data)
    if not vix_history.empty:
        vix_history["trade_date"] = pd.to_datetime(vix_history["date"]).dt.date
        vix_history["india_vix_close"] = vix_history["close"]
        vix_history["india_vix_change_1d"] = vix_history["close"].pct_change()
        vix_history["india_vix_change_5d"] = vix_history["close"].pct_change(5)
        vix_history["vix_percentile_252"] = rolling_last_value_percentile(vix_history["close"], 252)
        out["trade_date"] = pd.to_datetime(out["date"]).dt.date
        out = out.merge(
            vix_history[["trade_date", "india_vix_close", "india_vix_change_1d", "india_vix_change_5d", "vix_percentile_252"]],
            on="trade_date",
            how="left",
        )
        out["vix_realized_vol_ratio"] = out["india_vix_close"] / out["rolling_vol_30"].replace(0, np.nan)
        out["ret_5d_x_vix_change_1d"] = out["ret_5d"] * out["india_vix_change_1d"]
        log("India VIX context features merged into the feature set.")
    else:
        log("India VIX context features were not added because no usable VIX history was available.")
    if enable_live_snapshots:
        live_micro = fetch_live_quote_microstructure(kite, sorted(out["symbol"].dropna().unique().tolist()), config)
        if not live_micro.empty:
            out = out.merge(live_micro.drop(columns=["date"], errors="ignore"), on="symbol", how="left")
            log("Live microstructure features merged into the feature set.")
        else:
            log("Live microstructure snapshot pull returned no usable rows.")
    option_state = compute_option_state_features(kite, nse_instruments, config)
    if not option_state.empty:
        out["trade_date"] = pd.to_datetime(out["date"]).dt.date
        out = out.merge(option_state, on="trade_date", how="left")
        if "india_vix_change_1d" in out.columns:
            out["smirk_x_vix_change"] = out["nifty_option_smirk"] * out["india_vix_change_1d"]
        log("Nifty options-state features merged into the feature set.")
    else:
        log("Nifty options-state features were not added in this run.")
    fpi = load_optional_external_dataset("fpi_flows")
    if not fpi.empty:
        fpi["trade_date"] = pd.to_datetime(fpi["date"]).dt.date
        out["trade_date"] = pd.to_datetime(out["date"]).dt.date
        out = out.merge(fpi.drop(columns=["date"], errors="ignore"), on="trade_date", how="left")
        log("External FPI flow features merged into the feature set.")
    fundamentals = load_optional_external_dataset("fundamentals")
    if not fundamentals.empty:
        fundamentals["trade_date"] = pd.to_datetime(fundamentals["date"]).dt.date
        out["trade_date"] = pd.to_datetime(out["date"]).dt.date
        out = out.merge(fundamentals.drop(columns=["date"], errors="ignore"), on=["trade_date", "symbol"], how="left")
        log("External fundamentals features merged into the feature set.")
    out = optimize_dataframe_memory(out)
    log("Auxiliary market-state feature pass completed.")
    return out


def build_sector_reference_feature_frame(history: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    for symbol, group in history.items():
        if group is None or group.empty:
            continue
        g = group.sort_values("date").copy()
        g["return_1"] = g["close"].pct_change().shift(1)
        g["vwap"] = intraday_vwap(g)
        g["vwap_deviation"] = ((g["close"] / g["vwap"]) - 1.0).shift(1)
        g = g[["date", "symbol", "high", "close", "return_1", "vwap_deviation"]].copy()
        float64_cols = g.select_dtypes(include=["float64"]).columns
        if len(float64_cols) > 0:
            g[float64_cols] = g[float64_cols].astype("float32")
        parts.append(g)
    if not parts:
        return pd.DataFrame(columns=["date", "symbol", "high", "close", "return_1", "vwap_deviation"])
    return optimize_dataframe_memory(pd.concat(parts, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True))


def add_features(df: pd.DataFrame, sector_reference_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    log(
        "Feature engineering start: "
        f"{len(df)} rows across {df['symbol'].nunique() if 'symbol' in df.columns else 0} symbols."
    )
    parts: List[Path] = []
    grouped = list(df.groupby("symbol", sort=False))
    session_dir = TEMP_FEATURE_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session_dir.mkdir(parents=True, exist_ok=True)
    for idx, (symbol_name, group) in enumerate(grouped, start=1):
        log(f"Feature engineering progress {idx}/{len(grouped)}: building bar-derived features for {symbol_name} on {len(group)} rows.")
        g = group.sort_values("date").copy()
        lag_feature_columns: List[str] = []
        g["return_1"] = g["close"].pct_change()
        lag_feature_columns.append("return_1")
        g["atr_14"] = compute_atr(g)
        lag_feature_columns.append("atr_14")
        g["rsi_14"] = compute_rsi(g["close"])
        lag_feature_columns.append("rsi_14")
        g["vwap"] = intraday_vwap(g)
        g["vwap_deviation"] = (g["close"] / g["vwap"]) - 1.0
        lag_feature_columns.append("vwap_deviation")
        g["rolling_vol_30"] = g["return_1"].rolling(30, min_periods=30).std() * math.sqrt(30)
        lag_feature_columns.append("rolling_vol_30")
        g["realized_vol_60"] = g["return_1"].rolling(60, min_periods=60).std() * math.sqrt(60)
        lag_feature_columns.append("realized_vol_60")
        g["volume_spike"] = g["volume"] / g["volume"].rolling(30, min_periods=30).mean()
        lag_feature_columns.append("volume_spike")
        g["turnover_value"] = g["close"] * g["volume"]
        g["momentum_60"] = g["close"].pct_change(60)
        lag_feature_columns.append("momentum_60")
        g["trailing_trend_tstat_60"] = rolling_trend_tstat(g["close"], 60)
        lag_feature_columns.append("trailing_trend_tstat_60")
        g["range_ratio_30"] = (
            g["high"].rolling(30, min_periods=10).max() - g["low"].rolling(30, min_periods=10).min()
        ) / g["close"].replace(0, np.nan)
        lag_feature_columns.append("range_ratio_30")
        sign_1 = np.sign(g["return_1"].fillna(0.0))
        g["current_signed_run_length"] = signed_run_length(g["return_1"])
        lag_feature_columns.append("current_signed_run_length")
        ordinal_codes = ordinal_pattern_code(g["close"])
        for days in [1, 3, 5, 20, 60]:
            g[f"ret_{days}d"] = g["close"].pct_change(bars_for_days(days))
            lag_feature_columns.append(f"ret_{days}d")
        g["shock_ret_1m"] = g["close"].pct_change(1)
        g["shock_ret_5m"] = g["close"].pct_change(5)
        lag_feature_columns.extend(["shock_ret_1m", "shock_ret_5m"])
        g["shock_abs_1m_pct95_flag"] = (
            g["shock_ret_1m"].abs() >= rolling_percentile(g["shock_ret_1m"].abs(), bars_for_days(5), 0.95)
        ).astype(float)
        g["shock_abs_5m_pct95_flag"] = (
            g["shock_ret_5m"].abs() >= rolling_percentile(g["shock_ret_5m"].abs(), bars_for_days(10), 0.95)
        ).astype(float)
        lag_feature_columns.extend(["shock_abs_1m_pct95_flag", "shock_abs_5m_pct95_flag"])
        g["shock_distance_from_high_30"] = g["close"] / g["high"].rolling(30, min_periods=10).max() - 1.0
        g["shock_distance_from_low_30"] = g["close"] / g["low"].rolling(30, min_periods=10).min() - 1.0
        g["time_since_shock_1m"] = time_since_last_event(g["shock_abs_1m_pct95_flag"] > 0)
        g["shock_follow_through_volume"] = g["volume_spike"] * np.sign(g["shock_ret_1m"]).replace(0, np.nan)
        lag_feature_columns.extend(
            [
                "shock_distance_from_high_30",
                "shock_distance_from_low_30",
                "time_since_shock_1m",
                "shock_follow_through_volume",
            ]
        )
        for window in [20, 60]:
            g[f"drawdown_depth_{window}"] = compute_drawdown_depth(g["close"], window)
            g[f"drawdown_duration_{window}"] = consecutive_drawdown_duration(g["close"], window)
            g[f"time_since_last_peak_{window}"] = rolling_time_since_peak(g["close"], window)
            g[f"sign_flip_rate_{window}"] = (sign_1 != sign_1.shift(1)).astype(float).rolling(window, min_periods=max(5, window // 3)).mean()
            g[f"longest_up_run_{window}"] = rolling_longest_run(sign_1, window, positive=True)
            g[f"longest_down_run_{window}"] = rolling_longest_run(sign_1, window, positive=False)
            g[f"efficiency_ratio_{window}"] = efficiency_ratio(g["close"], window)
            g[f"variance_ratio_{window}"] = variance_ratio(g["return_1"], window)
            g[f"realized_variance_{window}"] = g["return_1"].pow(2).rolling(window, min_periods=max(5, window // 3)).sum()
            positive_ret = g["return_1"].clip(lower=0.0)
            negative_ret = g["return_1"].clip(upper=0.0).abs()
            g[f"upside_semivariance_{window}"] = positive_ret.pow(2).rolling(window, min_periods=max(5, window // 3)).sum()
            g[f"downside_semivariance_{window}"] = negative_ret.pow(2).rolling(window, min_periods=max(5, window // 3)).sum()
            g[f"semivariance_ratio_{window}"] = g[f"downside_semivariance_{window}"] / g[f"upside_semivariance_{window}"].replace(0, np.nan)
            g[f"bipower_variation_{window}"] = bipower_variation(g["return_1"], window)
            g[f"jump_share_{window}"] = (
                (g[f"realized_variance_{window}"] - g[f"bipower_variation_{window}"]).clip(lower=0.0)
                / g[f"realized_variance_{window}"].replace(0, np.nan)
            )
            g[f"tail_count_up_{window}"] = rolling_tail_counts(g["return_1"], window, positive=True)
            g[f"tail_count_down_{window}"] = rolling_tail_counts(g["return_1"], window, positive=False)
            g[f"ordinal_entropy_{window}"] = rolling_ordinal_entropy(ordinal_codes, window)
            g[f"monotonic_pattern_share_{window}"] = rolling_monotonic_share(ordinal_codes, window)
            g[f"acf_ret1_{window}"] = rolling_autocorrelation(g["return_1"], window)
            g[f"acf_absret1_{window}"] = rolling_autocorrelation(g["return_1"].abs(), window)
            lag_feature_columns.extend(
                [
                    f"drawdown_depth_{window}",
                    f"drawdown_duration_{window}",
                    f"time_since_last_peak_{window}",
                    f"sign_flip_rate_{window}",
                    f"longest_up_run_{window}",
                    f"longest_down_run_{window}",
                    f"efficiency_ratio_{window}",
                    f"variance_ratio_{window}",
                    f"realized_variance_{window}",
                    f"upside_semivariance_{window}",
                    f"downside_semivariance_{window}",
                    f"semivariance_ratio_{window}",
                    f"bipower_variation_{window}",
                    f"jump_share_{window}",
                    f"tail_count_up_{window}",
                    f"tail_count_down_{window}",
                    f"ordinal_entropy_{window}",
                    f"monotonic_pattern_share_{window}",
                    f"acf_ret1_{window}",
                    f"acf_absret1_{window}",
                ]
            )
        tail_features = build_daily_tail_features(g)
        g["trade_date"] = pd.to_datetime(g["date"]).dt.date
        g = g.merge(tail_features, on="trade_date", how="left")
        lag_feature_columns.extend(
            [
                "monthly_max_daily_return",
                "monthly_min_daily_return",
                "tail_event_fraction_21d",
                "daily_downside_semivariance_21d",
                "daily_realized_skew_21d",
            ]
        )
        g[lag_feature_columns] = g[lag_feature_columns].shift(1)
        g["future_return_1"] = g["close"].shift(-1) / g["close"] - 1.0
        g = g.drop(columns=["vwap", "trade_date"], errors="ignore")
        float64_cols = g.select_dtypes(include=["float64"]).columns
        if len(float64_cols) > 0:
            g[float64_cols] = g[float64_cols].astype("float32")
        int64_cols = g.select_dtypes(include=["int64"]).columns
        if len(int64_cols) > 0:
            g[int64_cols] = g[int64_cols].astype("int32")
        feature_path = session_dir / f"{idx:03d}_{symbol_name}.parquet"
        g.to_parquet(feature_path, index=False)
        parts.append(feature_path)
        del g
        gc.collect()
        log(f"Feature engineering progress {idx}/{len(grouped)}: completed {symbol_name}.")
    log("Feature engineering: reloading per-symbol feature files from disk in batches to avoid a large in-memory concat spike.")
    batch_paths: List[Path] = []
    batch_size = 5
    for batch_idx in range(0, len(parts), batch_size):
        chunk = [pd.read_parquet(path) for path in parts[batch_idx : batch_idx + batch_size]]
        batch_df = pd.concat(chunk, ignore_index=True)
        batch_path = session_dir / f"batch_{batch_idx // batch_size:03d}.parquet"
        batch_df.to_parquet(batch_path, index=False)
        batch_paths.append(batch_path)
        del chunk
        del batch_df
        gc.collect()
    log(
        "Feature engineering: incrementally rebuilding the working frame from batch files "
        "to avoid a second full-memory concat spike."
    )
    out = pd.DataFrame()
    for batch_number, batch_path in enumerate(batch_paths, start=1):
        batch_frame = pd.read_parquet(batch_path)
        if out.empty:
            out = batch_frame
        else:
            out = pd.concat([out, batch_frame], ignore_index=True)
        del batch_frame
        gc.collect()
        log(
            "Feature engineering: rebuilt batch "
            f"{batch_number}/{len(batch_paths)} into the working frame ({len(out)} rows so far)."
        )
    log("Feature engineering: combining symbol-level feature frames and computing cross-sectional liquidity interactions.")
    out["turnover_pct"] = out.groupby("date")["turnover_value"].rank(pct=True)
    out["illiquidity_pct"] = 1.0 - out["turnover_pct"]
    out["low_liquidity_flag"] = (out["turnover_pct"] <= 0.30).astype(float)
    out["ret_5d_x_turnover_pct"] = out["ret_5d"] * out["turnover_pct"]
    out["ret_20d_x_low_liquidity"] = out["ret_20d"] * out["low_liquidity_flag"]
    out["shock_sign_x_liquidity"] = np.sign(out["shock_ret_1m"]) * out["illiquidity_pct"]
    log("Feature engineering: computing sector-relative context features.")
    out = build_sector_context_features(out, sector_reference_df=sector_reference_df)
    out = optimize_dataframe_memory(out)
    log(f"Feature engineering complete: produced {len(out)} rows with {len(out.columns)} columns before market-state merges.")
    return out


def compute_cost_aware_label_thresholds(df: pd.DataFrame, config: SystemConfig) -> pd.Series:
    prices = pd.to_numeric(df["close"], errors="coerce").astype("float32")
    max_notional = float(config.capital * config.max_position_fraction)
    quantity_probe = np.floor(max_notional / prices.clip(lower=1.0)).astype("float32")
    quantity_probe = np.maximum(quantity_probe, 1.0)
    threshold_values = np.full(len(df), np.nan, dtype=np.float32)
    exchanges = df["exchange"].astype(str) if "exchange" in df.columns else pd.Series(config.exchange, index=df.index)
    security_types = (
        df["instrument_type"].fillna("EQ").astype(str)
        if "instrument_type" in df.columns
        else pd.Series("EQ", index=df.index)
    )
    for idx, (price, qty, exchange, security_type) in enumerate(
        zip(prices.to_numpy(), quantity_probe, exchanges.to_numpy(), security_types.to_numpy(), strict=False)
    ):
        if not np.isfinite(price) or price <= 0:
            continue
        min_change = minimum_profitable_price_change(
            float(price),
            int(max(1, qty)),
            exchange=str(exchange or config.exchange),
            security_type=str(security_type or "EQ"),
        )
        if not np.isfinite(min_change):
            continue
        threshold_values[idx] = float(max(0.0001, min_change / max(float(price), 1e-6)))
    threshold = pd.Series(threshold_values, index=df.index, name="target_threshold_return")
    return threshold.fillna(0.0008).astype("float32")


def label_targets(df: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    df["target_threshold_return"] = compute_cost_aware_label_thresholds(df, config)
    df["target"] = np.select(
        [df["future_return_1"] > df["target_threshold_return"], df["future_return_1"] < -df["target_threshold_return"]],
        ["BUY", "SELL"],
        default="HOLD",
    )
    return optimize_dataframe_memory(df)


def split_windows(df: pd.DataFrame, train_frac: float, test_frac: float, walk_frac: float) -> Dict[str, pd.DataFrame]:
    ordered = df.sort_values("date").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    test_end = train_end + int(n * test_frac)
    splits = {
        "train": optimize_dataframe_memory(ordered.iloc[:train_end].copy()),
        "test": optimize_dataframe_memory(ordered.iloc[train_end:test_end].copy()),
        "walk_forward": optimize_dataframe_memory(ordered.iloc[test_end:].copy()),
    }
    del ordered
    gc.collect()
    return splits


def build_strategy_indicators(df: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    """Prepare generic intraday features and strategy placeholders.

    The next implementation pass should replace this placeholder with the actual
    strategy indicators/rules. Keep any output columns stable once a strategy
    starts using them so the backtest, paper broker, risk checks, slippage, and
    reporting can stay unchanged.
    """
    out = df.sort_values(["symbol", "date"]).copy()
    return optimize_dataframe_memory(out)


def apply_strategy_placeholders(df: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    """Attach placeholder strategy outputs expected by the replay engine.

    For now every row is HOLD. In the next run, replace only this function (or
    call strategy-specific helpers from it) to emit BUY/SELL/HOLD, confidence,
    and optional row-level stop/target prices.
    """
    out = build_strategy_indicators(df, config)
    out["chosen_signal"] = "HOLD"
    out["strategy_signal"] = "HOLD"
    out["strategy_confidence"] = 0.0
    out["strategy_reason"] = "placeholder_waiting_for_strategy_rules"
    out["prob_buy"] = 0.0
    out["prob_sell"] = 0.0
    out["prob_hold"] = 1.0
    out["expected_net_edge_best"] = np.nan
    out["minimum_edge_required"] = np.nan
    return optimize_dataframe_memory(out)

@dataclass
class TradeDecision:
    symbol: str
    side: str
    score: float
    quantity: int
    entry_price: float
    stop_loss: float
    take_profit: float
    estimated_cost: float
    expected_net_edge: float
    action_probability: float
    strategy_name: str
    timestamp: pd.Timestamp


@dataclass
class OrderRecord:
    order_id: str
    symbol: str
    side: str
    quantity: int
    requested_price: float
    timestamp: pd.Timestamp
    state: "OrderState"
    filled_price: Optional[float] = None
    fill_timestamp: Optional[pd.Timestamp] = None
    reason: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class Position:
    symbol: str
    side: str
    quantity: int
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: pd.Timestamp
    exchange: str = "NSE"
    estimated_cost: float = 0.0


@dataclass
class RiskState:
    current_day: Optional[date] = None
    daily_realized_pnl: float = 0.0
    daily_trade_count: int = 0


class OrderState(str, Enum):
    NEW = "NEW"
    QUEUED = "QUEUED"
    SENT = "SENT"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


def round_stt_to_rupee(value: float) -> float:
    return float(np.round(value))


def get_equity_intraday_charge_parameters(exchange: str = "NSE", security_type: str = "EQ") -> Dict[str, Any]:
    exchange_code = str(exchange).upper()
    security_code = str(security_type).upper()
    params = {
        "brokerage_rate": 0.0003,
        "brokerage_cap_per_order": 20.0,
        "stt_sell_rate": 0.00025,
        "sebi_rate": 10.0 / 10_000_000.0,
        "stamp_duty_buy_rate": 0.00003,
        "gst_rate": 0.18,
        "ipft_rate": 10.0 / 10_000_000.0,
        "exchange_transaction_rate": 0.0000297,
        "rate_note": "Exact Zerodha/NSE equity intraday rates.",
    }
    if exchange_code == "BSE":
        params["exchange_transaction_rate"] = 0.0000375
        params["rate_note"] = (
            "BSE transaction charges can vary by security group. "
            "Using the published BSE equity intraday headline rate as an average fallback."
        )
    if security_code != "EQ":
        params["rate_note"] += " Non-EQ cash instruments can have different statutory treatment; this model assumes cash equity intraday."
    return params


def calculate_equity_intraday_charges(
    buy_price: float,
    sell_price: float,
    quantity: int,
    exchange: str = "NSE",
    security_type: str = "EQ",
) -> ChargeBreakdown:
    params = get_equity_intraday_charge_parameters(exchange=exchange, security_type=security_type)
    buy_turnover = max(0.0, float(buy_price) * int(quantity))
    sell_turnover = max(0.0, float(sell_price) * int(quantity))
    brokerage_buy = min(params["brokerage_rate"] * buy_turnover, params["brokerage_cap_per_order"])
    brokerage_sell = min(params["brokerage_rate"] * sell_turnover, params["brokerage_cap_per_order"])
    transaction_charges = (buy_turnover + sell_turnover) * params["exchange_transaction_rate"]
    sebi_charges = (buy_turnover + sell_turnover) * params["sebi_rate"]
    stamp_duty = buy_turnover * params["stamp_duty_buy_rate"]
    ipft_charges = (buy_turnover + sell_turnover) * params["ipft_rate"]
    gst = params["gst_rate"] * (brokerage_buy + brokerage_sell + transaction_charges + sebi_charges + ipft_charges)
    stt_sell = round_stt_to_rupee(sell_turnover * params["stt_sell_rate"])
    total = brokerage_buy + brokerage_sell + transaction_charges + sebi_charges + stamp_duty + ipft_charges + gst + stt_sell
    return ChargeBreakdown(
        buy_turnover=buy_turnover,
        sell_turnover=sell_turnover,
        brokerage_buy=brokerage_buy,
        brokerage_sell=brokerage_sell,
        stt_sell=stt_sell,
        exchange_transaction_charges=transaction_charges,
        sebi_turnover_charges=sebi_charges,
        stamp_duty_buy=stamp_duty,
        ipft_charges=ipft_charges,
        gst=gst,
        total=total,
        exchange=exchange,
        security_type=security_type,
    )


def estimate_round_trip_cost(
    entry_price: float,
    quantity: int,
    exit_price: Optional[float] = None,
    exchange: str = "NSE",
    security_type: str = "EQ",
) -> float:
    exit_price = entry_price if exit_price is None else exit_price
    return calculate_equity_intraday_charges(
        buy_price=entry_price,
        sell_price=exit_price,
        quantity=quantity,
        exchange=exchange,
        security_type=security_type,
    ).total


def solve_take_profit_price(
    side: str,
    entry_price: float,
    quantity: int,
    gross_reward_distance: float,
    exchange: str = "NSE",
    security_type: str = "EQ",
    max_iterations: int = 8,
) -> float:
    direction = 1.0 if side == "BUY" else -1.0
    target_price = entry_price + (direction * gross_reward_distance)
    for _ in range(max_iterations):
        if side == "BUY":
            breakdown = calculate_equity_intraday_charges(entry_price, target_price, quantity, exchange=exchange, security_type=security_type)
            required = entry_price + ((gross_reward_distance * quantity) + breakdown.total) / quantity
        else:
            breakdown = calculate_equity_intraday_charges(target_price, entry_price, quantity, exchange=exchange, security_type=security_type)
            required = entry_price - ((gross_reward_distance * quantity) + breakdown.total) / quantity
        if abs(required - target_price) < 1e-5:
            break
        target_price = required
    return float(target_price)


def minimum_profitable_price_change(entry_price: float, quantity: int, exchange: str = "NSE", security_type: str = "EQ") -> float:
    break_even_cost = estimate_round_trip_cost(entry_price, quantity, exit_price=entry_price, exchange=exchange, security_type=security_type)
    if quantity <= 0:
        return np.nan
    return float(break_even_cost / quantity)


def simulate_exit_reward(
    path_df: pd.DataFrame,
    side: str,
    entry_price: float,
    quantity: int,
    stop_distance: float,
    take_profit_distance: float,
    exchange: str = "NSE",
    security_type: str = "EQ",
) -> float:
    if path_df.empty:
        return 0.0
    if side == "BUY":
        stop_price = entry_price - stop_distance
        target_price = entry_price + take_profit_distance
        exit_price = float(path_df.iloc[-1]["close"])
        for _, row in path_df.iterrows():
            if float(row["low"]) <= stop_price:
                exit_price = stop_price
                break
            if float(row["high"]) >= target_price:
                exit_price = target_price
                break
        charges = calculate_equity_intraday_charges(entry_price, exit_price, quantity, exchange=exchange, security_type=security_type)
        return (exit_price - entry_price) * quantity - charges.total
    stop_price = entry_price + stop_distance
    target_price = entry_price - take_profit_distance
    exit_price = float(path_df.iloc[-1]["close"])
    for _, row in path_df.iterrows():
        if float(row["high"]) >= stop_price:
            exit_price = stop_price
            break
        if float(row["low"]) <= target_price:
            exit_price = target_price
            break
    charges = calculate_equity_intraday_charges(exit_price, entry_price, quantity, exchange=exchange, security_type=security_type)
    return (entry_price - exit_price) * quantity - charges.total


def choose_signal(row: pd.Series, threshold: float = 0.45) -> str:
    precomputed = row.get("chosen_signal", row.get("strategy_signal", "HOLD"))
    if isinstance(precomputed, str) and precomputed in {"BUY", "SELL", "HOLD"}:
        return precomputed
    return "HOLD"


def compute_trade_setup(row: pd.Series, side: str, capital: float, config: SystemConfig) -> Optional[Dict[str, float]]:
    if side not in {"BUY", "SELL"}:
        return None
    price = float(row["close"])
    if not np.isfinite(price) or price <= 0:
        return None
    exchange = str(row.get("exchange", config.exchange))
    security_type = str(row.get("instrument_type", "EQ") or "EQ")
    risk_budget = capital * config.risk_per_trade_fraction
    max_notional = capital * config.max_position_fraction
    quantity_probe = max(1, int(math.floor(max_notional / max(price, 1.0))))
    min_change = max(0.05, minimum_profitable_price_change(price, quantity_probe, exchange=exchange, security_type=security_type))
    stop_distance = max(0.05, config.fixed_stop_multiple * min_change)
    take_profit_distance = max(0.05, config.take_profit_cost_multiple * min_change)
    row_stop = row.get("strategy_stop_loss", np.nan)
    row_target = row.get("strategy_take_profit", np.nan)
    stop_loss = float(row_stop) if np.isfinite(row_stop) else (price - stop_distance if side == "BUY" else price + stop_distance)
    take_profit = float(row_target) if np.isfinite(row_target) else (price + take_profit_distance if side == "BUY" else price - take_profit_distance)
    qty_by_risk = math.floor(risk_budget / max(abs(price - stop_loss) + min_change, 1e-6))
    qty_by_notional = math.floor(max_notional / price)
    quantity = int(max(0, min(qty_by_risk, qty_by_notional)))
    if quantity <= 0:
        return None
    probability_key = "prob_buy" if side == "BUY" else "prob_sell"
    action_probability = float(row.get(probability_key, row.get("strategy_confidence", 0.0)))
    if not np.isfinite(action_probability):
        action_probability = 0.0
    estimated_cost = estimate_round_trip_cost(entry_price=price, quantity=quantity, exit_price=take_profit, exchange=exchange, security_type=security_type)
    gross_upside = abs(take_profit - price) * quantity
    gross_downside = abs(price - stop_loss) * quantity
    impact_cost = estimate_impact_cost_for_decision(
        row,
        TradeDecision(
            symbol=str(row["symbol"]),
            side=side,
            score=action_probability,
            quantity=quantity,
            entry_price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            estimated_cost=estimated_cost,
            expected_net_edge=np.nan,
            action_probability=action_probability,
            strategy_name="strategy_placeholder",
            timestamp=pd.Timestamp(row["date"]),
        ),
    )
    expected_gross_edge = (action_probability * gross_upside) - ((1.0 - action_probability) * gross_downside)
    expected_net_edge = expected_gross_edge - estimated_cost - (0.0 if np.isnan(impact_cost) else float(impact_cost))
    minimum_edge_required = config.minimum_expected_edge_fraction_of_cost * max(estimated_cost, 1.0)
    return {
        "price": price,
        "quantity": float(quantity),
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "estimated_cost": estimated_cost,
        "impact_cost": impact_cost,
        "gross_upside": gross_upside,
        "gross_downside": gross_downside,
        "expected_net_edge": expected_net_edge,
        "action_probability": action_probability,
        "minimum_edge_required": minimum_edge_required,
    }


def decorate_trade_expectancy(df: pd.DataFrame, capital: float, config: SystemConfig) -> pd.DataFrame:
    out = df.copy()
    best_edges: List[float] = []
    min_required_edges: List[float] = []
    for _, row in out.iterrows():
        side = choose_signal(row)
        setup = compute_trade_setup(row, side, capital, config) if side in {"BUY", "SELL"} else None
        best_edges.append(float(setup["expected_net_edge"]) if setup is not None else np.nan)
        min_required_edges.append(float(setup["minimum_edge_required"]) if setup is not None else np.nan)
    out["expected_net_edge_best"] = pd.Series(best_edges, index=out.index, dtype="float32")
    out["minimum_edge_required"] = pd.Series(min_required_edges, index=out.index, dtype="float32")
    return optimize_dataframe_memory(out)


def build_trade_decision(row: pd.Series, capital: float, config: SystemConfig) -> Optional[TradeDecision]:
    side = choose_signal(row)
    if side == "HOLD":
        return None
    setup = compute_trade_setup(row, side, capital, config)
    if setup is None:
        return None
    return TradeDecision(
        symbol=row["symbol"],
        side=side,
        score=float(setup["action_probability"]),
        quantity=int(setup["quantity"]),
        entry_price=float(setup["price"]),
        stop_loss=float(setup["stop_loss"]),
        take_profit=float(setup["take_profit"]),
        estimated_cost=float(setup["estimated_cost"]),
        expected_net_edge=float(setup["expected_net_edge"]),
        action_probability=float(setup["action_probability"]),
        strategy_name="strategy_placeholder",
        timestamp=pd.Timestamp(row["date"]),
    )


def build_candidate_ranking_table(scored_df: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    latest = scored_df.sort_values(["symbol", "date"]).groupby("symbol", as_index=False).tail(1).copy()
    if latest.empty:
        return pd.DataFrame()
    latest["chosen_signal"] = latest.apply(choose_signal, axis=1)
    latest["candidate_score"] = latest["expected_net_edge_best"].fillna(-np.inf)
    latest = latest.sort_values(["candidate_score", "strategy_confidence"], ascending=[False, False]).reset_index(drop=True)
    latest["final_rank"] = np.arange(1, len(latest) + 1)
    columns = ["symbol", "date", "chosen_signal", "strategy_confidence", "strategy_reason", "expected_net_edge_best", "minimum_edge_required", "final_rank"]
    return latest[[column for column in columns if column in latest.columns]]

def reset_risk_day(risk_state: RiskState, timestamp: pd.Timestamp) -> None:
    current = pd.Timestamp(timestamp).date()
    if risk_state.current_day != current:
        risk_state.current_day = current
        risk_state.daily_realized_pnl = 0.0
        risk_state.daily_trade_count = 0


def risk_allows(decision: TradeDecision, risk_state: RiskState, capital: float, config: SystemConfig) -> Tuple[bool, str]:
    reset_risk_day(risk_state, decision.timestamp)
    if risk_state.daily_realized_pnl <= -(capital * config.max_daily_loss_fraction):
        return False, "max_daily_loss_hit"
    if risk_state.daily_trade_count >= config.max_trades_per_day:
        return False, "max_trades_hit"
    if decision.entry_price * decision.quantity > capital * config.max_position_fraction:
        return False, "position_limit_hit"
    return True, "ok"


def transition_state(order: OrderRecord, new_state: OrderState, reason: Optional[str] = None) -> OrderRecord:
    valid = {
        OrderState.NEW: {OrderState.QUEUED, OrderState.CANCELLED, OrderState.REJECTED},
        OrderState.QUEUED: {OrderState.SENT, OrderState.CANCELLED, OrderState.REJECTED},
        OrderState.SENT: {OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED},
        OrderState.FILLED: set(),
        OrderState.REJECTED: set(),
        OrderState.CANCELLED: set(),
    }
    if new_state not in valid[order.state]:
        raise ValueError(f"Invalid transition {order.state} -> {new_state}")
    order.state = new_state
    if reason:
        order.reason = reason
    return order


class SimpleRateLimiter:
    def __init__(self, max_calls: int, period_seconds: float = 1.0):
        self.max_calls = max_calls
        self.period_seconds = period_seconds
        self.calls: Deque[float] = deque()

    def wait(self) -> None:
        now = time.time()
        while self.calls and now - self.calls[0] > self.period_seconds:
            self.calls.popleft()
        if len(self.calls) >= self.max_calls:
            pause = self.period_seconds - (now - self.calls[0])
            if pause > 0:
                time.sleep(pause)
        self.calls.append(time.time())


class OrderQueue:
    def __init__(self):
        self._queue: Deque[OrderRecord] = deque()

    def enqueue(self, order: OrderRecord) -> None:
        self._queue.append(order)

    def dequeue(self) -> Optional[OrderRecord]:
        return self._queue.popleft() if self._queue else None


class PaperBroker:
    def __init__(self, config: SystemConfig):
        self.config = config
        self.orders: List[OrderRecord] = []

    def place(self, order: OrderRecord) -> OrderRecord:
        ip_status = check_live_ip_whitelist(enforce=False)
        if ip_status.get("matches"):
            log(
                "Paper broker IP readiness check: "
                f"current network matches the saved Zerodha whitelist via {ip_status.get('matched_protocol')}."
            )
        else:
            log(
                "Paper broker IP readiness check: "
                "current network does not match the saved Zerodha whitelist. "
                "Paper trading will continue, but live Zerodha order placement would be rejected from this IP."
            )
        order.filled_price = estimate_execution_slippage_price(
            requested_price=order.requested_price,
            quantity=order.quantity,
            side=order.side,
            metadata=order.metadata,
            config=self.config,
        )
        order.fill_timestamp = order.timestamp
        transition_state(order, OrderState.FILLED)
        self.orders.append(order)
        return order


class LiveBroker:
    def __init__(self, kite: Any, config: SystemConfig):
        self.kite = kite
        self.config = config
        self.orders: List[OrderRecord] = []

    def place(self, order: OrderRecord) -> OrderRecord:
        try:
            check_live_ip_whitelist(enforce=True)
            transition_state(order, OrderState.SENT)
            order_id = safe_kite_call(
                self.kite.place_order,
                variety=self.kite.VARIETY_REGULAR,
                exchange=self.kite.EXCHANGE_NSE,
                tradingsymbol=order.symbol,
                transaction_type=self.kite.TRANSACTION_TYPE_BUY if order.side == "BUY" else self.kite.TRANSACTION_TYPE_SELL,
                quantity=order.quantity,
                product=self.kite.PRODUCT_MIS,
                order_type=self.kite.ORDER_TYPE_MARKET,
                config=self.config,
                endpoint_name="place_order",
            )
            order.order_id = str(order_id)
            self.orders.append(order)
            return order
        except Exception as exc:
            transition_state(order, OrderState.REJECTED, reason=str(exc))
            self.orders.append(order)
            return order


def choose_broker(kite: Optional[Any], config: SystemConfig) -> Any:
    return PaperBroker(config) if config.broker_mode.upper() == "PAPER" else LiveBroker(kite, config)


def submit_order(broker: Any, queue: OrderQueue, limiter: SimpleRateLimiter, order: OrderRecord) -> OrderRecord:
    transition_state(order, OrderState.QUEUED)
    queue.enqueue(order)
    next_order = queue.dequeue()
    if next_order is None:
        raise RuntimeError("Order queue unexpectedly empty.")
    limiter.wait()
    transition_state(next_order, OrderState.SENT)
    return broker.place(next_order)


def should_exit_position(position: Position, bar: pd.Series) -> Tuple[bool, float, str]:
    high, low, close = float(bar["high"]), float(bar["low"]), float(bar["close"])
    if position.side == "BUY":
        if low <= position.stop_loss:
            return True, position.stop_loss, "stop_loss"
        if high >= position.take_profit:
            return True, position.take_profit, "take_profit"
    else:
        if high >= position.stop_loss:
            return True, position.stop_loss, "stop_loss"
        if low <= position.take_profit:
            return True, position.take_profit, "take_profit"
    return False, close, "hold"


def close_position(position: Position, exit_price: float, exit_time: pd.Timestamp) -> Dict[str, Any]:
    gross = (exit_price - position.entry_price) * position.quantity if position.side == "BUY" else (position.entry_price - exit_price) * position.quantity
    if position.side == "BUY":
        charge_breakdown = calculate_equity_intraday_charges(
            buy_price=position.entry_price,
            sell_price=exit_price,
            quantity=position.quantity,
            exchange=position.exchange,
            security_type="EQ",
        )
    else:
        charge_breakdown = calculate_equity_intraday_charges(
            buy_price=exit_price,
            sell_price=position.entry_price,
            quantity=position.quantity,
            exchange=position.exchange,
            security_type="EQ",
        )
    net = gross - charge_breakdown.total
    return {
        "symbol": position.symbol,
        "side": position.side,
        "entry_time": position.entry_time,
        "exit_time": exit_time,
        "entry_price": position.entry_price,
        "exit_price": exit_price,
        "quantity": position.quantity,
        "gross_pnl": gross,
        "net_pnl": net,
        "cost": charge_breakdown.total,
        "brokerage_buy": charge_breakdown.brokerage_buy,
        "brokerage_sell": charge_breakdown.brokerage_sell,
        "stt_sell": charge_breakdown.stt_sell,
        "exchange_transaction_charges": charge_breakdown.exchange_transaction_charges,
        "sebi_turnover_charges": charge_breakdown.sebi_turnover_charges,
        "stamp_duty_buy": charge_breakdown.stamp_duty_buy,
        "ipft_charges": charge_breakdown.ipft_charges,
        "gst": charge_breakdown.gst,
    }


def apply_forced_squareoff_penalty(trade: Dict[str, Any], config: SystemConfig) -> Dict[str, Any]:
    trade["auto_squareoff_penalty"] = float(config.auto_squareoff_charge)
    trade["cost"] = float(trade.get("cost", 0.0)) + float(config.auto_squareoff_charge)
    trade["net_pnl"] = float(trade.get("net_pnl", 0.0)) - float(config.auto_squareoff_charge)
    return trade


def compute_metrics(trades: pd.DataFrame) -> Dict[str, float]:
    if trades.empty:
        return {"PnL": 0.0, "Win Rate": np.nan, "Drawdown": 0.0, "Sharpe Ratio": np.nan}
    pnl = float(trades["net_pnl"].sum())
    win_rate = float((trades["net_pnl"] > 0).mean())
    equity = trades["net_pnl"].cumsum()
    drawdown = float((equity - equity.cummax()).min())
    sharpe = np.nan
    if trades["net_pnl"].std(ddof=0) > 0:
        sharpe = float((trades["net_pnl"].mean() / trades["net_pnl"].std(ddof=0)) * math.sqrt(252))
    return {"PnL": pnl, "Win Rate": win_rate, "Drawdown": drawdown, "Sharpe Ratio": sharpe}


def replay_bars(
    replay_df: pd.DataFrame,
    capital: float,
    kite: Optional[Any],
    config: SystemConfig,
) -> Dict[str, Any]:
    replay = replay_df.sort_values(["date", "symbol"]).reset_index(drop=True)
    broker = choose_broker(kite, config)
    queue = OrderQueue()
    limiter = SimpleRateLimiter(config.order_rate_limit_per_second)
    risk_state = RiskState()
    open_positions: Dict[str, Position] = {}
    trades: List[Dict[str, Any]] = []
    orders: List[OrderRecord] = []

    for _, row in replay.iterrows():
        symbol = row["symbol"]
        ts = pd.Timestamp(row["date"])
        current_time = ts.time()
        if symbol in open_positions:
            position = open_positions[symbol]
            if current_time >= config.manual_squareoff_time:
                exit_price = float(row["close"])
                reason = "manual_day_end_squareoff"
                closed = close_position(open_positions.pop(symbol), exit_price, ts)
                if current_time >= config.auto_squareoff_time:
                    closed = apply_forced_squareoff_penalty(closed, config)
                    reason = "auto_squareoff_penalty"
                closed["exit_reason"] = reason
                trades.append(closed)
                risk_state.daily_realized_pnl += closed["net_pnl"]
            else:
                exit_now, exit_price, reason = should_exit_position(position, row)
                if exit_now and reason != "hold":
                    closed = close_position(open_positions.pop(symbol), exit_price, ts)
                    closed["exit_reason"] = reason
                    trades.append(closed)
                    risk_state.daily_realized_pnl += closed["net_pnl"]
        if symbol in open_positions:
            continue
        if current_time >= config.manual_squareoff_time:
            continue
        decision = build_trade_decision(row, capital, config)
        if decision is None:
            continue
        allowed, reason = risk_allows(decision, risk_state, capital, config)
        if not allowed:
            orders.append(OrderRecord(order_id=f"REJECT-{uuid.uuid4().hex[:8]}", symbol=decision.symbol, side=decision.side, quantity=decision.quantity, requested_price=decision.entry_price, timestamp=decision.timestamp, state=OrderState.REJECTED, reason=reason))
            continue
        order = OrderRecord(order_id=f"ORD-{uuid.uuid4().hex[:8]}", symbol=decision.symbol, side=decision.side, quantity=decision.quantity, requested_price=decision.entry_price, timestamp=decision.timestamp, state=OrderState.NEW)
        order.metadata = {
            "bid_ask_spread": float(row.get("bid_ask_spread", np.nan)),
            "total_depth_quantity": float(row.get("total_depth_quantity", np.nan)),
            "realized_vol_60": float(row.get("realized_vol_60", np.nan)),
        }
        filled = submit_order(broker, queue, limiter, order)
        orders.append(filled)
        if filled.state == OrderState.FILLED and filled.filled_price is not None:
            open_positions[symbol] = Position(
                symbol=filled.symbol,
                side=filled.side,
                quantity=filled.quantity,
                entry_price=float(filled.filled_price),
                stop_loss=decision.stop_loss,
                take_profit=decision.take_profit,
                entry_time=filled.fill_timestamp or ts,
                exchange=config.exchange,
                estimated_cost=decision.estimated_cost,
            )
            reset_risk_day(risk_state, ts)
            risk_state.daily_trade_count += 1

    if open_positions:
        last_rows = replay.groupby("symbol").tail(1).set_index("symbol")
        for symbol, position in list(open_positions.items()):
            if symbol in last_rows.index:
                row = last_rows.loc[symbol]
                closed = close_position(position, float(row["close"]), pd.Timestamp(row["date"]))
                if pd.Timestamp(row["date"]).time() >= config.auto_squareoff_time:
                    closed = apply_forced_squareoff_penalty(closed, config)
                    closed["exit_reason"] = "auto_squareoff_penalty_final_bar"
                elif pd.Timestamp(row["date"]).time() >= config.manual_squareoff_time:
                    closed["exit_reason"] = "manual_day_end_squareoff_final_bar"
                else:
                    closed["exit_reason"] = "final_bar"
                trades.append(closed)

    trades_df = pd.DataFrame(trades)
    orders_df = pd.DataFrame([asdict(o) for o in orders])
    return {"trades": trades_df, "orders": orders_df, "metrics": compute_metrics(trades_df)}


def run_live_paper_pipeline(kite: Any, instruments: pd.DataFrame, symbols: List[str], config: SystemConfig) -> Dict[str, Any]:
    raise NotImplementedError(
        "LIVE + PAPER is intentionally left as a placeholder in this strategy template. "
        "Implement strategy inference first, then wire live polling in a later pass."
    )

def run_backtest_pipeline(
    kite: Any,
    instruments: pd.DataFrame,
    symbols: List[str],
    config: SystemConfig,
    train_frac: float,
    test_frac: float,
    walk_frac: float,
) -> Dict[str, Any]:
    with timed_step(
        "Run strategy backtest pipeline",
        "History is refreshed, features are prepared, placeholder strategy signals are attached, and the paper broker replay is run.",
    ):
        equity_instruments = resolve_equities(instruments)
        instrument_map = equity_instruments.set_index("tradingsymbol")
        available_symbols = [symbol for symbol in symbols if symbol in instrument_map.index]
        missing_symbols = [symbol for symbol in symbols if symbol not in instrument_map.index]
        if missing_symbols:
            log(f"Skipping {len(missing_symbols)} missing symbols not found in the instrument dump: {missing_symbols[:10]}")
        if not available_symbols:
            raise RuntimeError("None of the requested symbols were found in the Zerodha instrument dump.")
        history: Dict[str, pd.DataFrame] = {}
        for idx, symbol in enumerate(available_symbols, start=1):
            log(f"Universe update progress {idx}/{len(available_symbols)}: {symbol}")
            history[symbol] = maybe_update_symbol_history(kite, symbol, instrument_map.loc[symbol], config)
        history, alignment_summary = align_history_to_shared_calendar(history, config, context_label="BACKTEST data alignment")
        ranked = rank_universe(history)
        selected_history = {symbol: frame for symbol, frame in history.items() if not frame.empty}
        if not selected_history:
            raise RuntimeError("No symbols had usable historical data.")
        log("Building combined feature dataset.")
        combined = optimize_dataframe_memory(pd.concat(selected_history.values(), ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True))
        featured = add_features(combined)
        featured = label_targets(featured, config).dropna(subset=["future_return_1"]).reset_index(drop=True)
        featured = merge_market_context_features(featured, kite, instruments, config, enable_live_snapshots=False)
        featured = apply_strategy_placeholders(featured, config)
        featured = decorate_trade_expectancy(featured, config.capital, config)
        if featured.empty:
            raise RuntimeError("Feature pipeline returned no rows after lookahead-safe shifts and placeholder strategy attachment.")
        splits = split_windows(featured, train_frac, test_frac, walk_frac)
        split_summary = pd.DataFrame([
            {"split": split_name, "rows": len(split_df), "start": pd.to_datetime(split_df["date"]).min(), "end": pd.to_datetime(split_df["date"]).max()}
            for split_name, split_df in splits.items()
        ])
        if splits["train"].empty or splits["test"].empty or splits["walk_forward"].empty:
            raise RuntimeError("One or more time splits are empty. Adjust train/test/walk fractions or download more data.")
        selected_symbols = [symbol for symbol in FIXED_TRADING_BASKET_SYMBOLS if symbol in featured["symbol"].unique()]
        if not selected_symbols:
            selected_symbols = sorted(featured["symbol"].dropna().astype(str).unique().tolist())[: config.top_n]
        log(f"Backtest basket confirmed: {selected_symbols}")
        train_df = optimize_dataframe_memory(splits["train"][splits["train"]["symbol"].isin(selected_symbols)].copy())
        test_df = optimize_dataframe_memory(splits["test"][splits["test"]["symbol"].isin(selected_symbols)].copy())
        walk_df = optimize_dataframe_memory(splits["walk_forward"][splits["walk_forward"]["symbol"].isin(selected_symbols)].copy())
        candidate_table = build_candidate_ranking_table(train_df.copy(), config)
        log("Replaying test window through the paper broker.")
        backtest = replay_bars(test_df, config.capital, None, config)
        log("Replaying walk-forward window through the paper broker.")
        walk_forward = replay_bars(walk_df, config.capital, None, config)
        return {
            "history_summary": summarize_history(history),
            "alignment_summary": alignment_summary,
            "ranked": ranked,
            "selected_symbols": selected_symbols,
            "candidate_table": candidate_table,
            "split_summary": split_summary,
            "strategy_note": "Strategy logic is currently placeholder-only; all rows default to HOLD.",
            "backtest_trades": backtest["trades"],
            "backtest_orders": backtest["orders"],
            "walk_forward_trades": walk_forward["trades"],
            "walk_forward_orders": walk_forward["orders"],
            "backtest_metrics": backtest["metrics"],
            "walk_forward_metrics": walk_forward["metrics"],
        }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Production-style intraday trading system for NSE equities using Zerodha.")
    parser.add_argument("--credentials", help="Path to credentials JSON or TXT file.")
    parser.add_argument("--mode", default="BACKTEST", choices=["BACKTEST", "LIVE"])
    parser.add_argument("--broker-mode", default="PAPER", choices=["PAPER", "LIVE"])
    parser.add_argument("--refresh-instruments", action="store_true")
    parser.add_argument("--login-only", action="store_true", help="Authenticate and fetch the profile, then exit.")
    parser.add_argument("--symbols", nargs="*", help="Symbols to update/backtest.")
    parser.add_argument("--universe-size", type=int, default=50)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--refresh-existing-data", action="store_true", help="Incrementally refresh cached historical data before backtesting.")
    parser.add_argument("--rebuild-historical-cache", action="store_true", help="Rebuild the historical data cache completely for the selected symbols.")
    parser.add_argument("--autofill-missing-data", action="store_true", help="Autofill short same-session shared-calendar gaps using the previous-tick rule.")
    parser.add_argument("--disable-aux-market-downloads", action="store_true", help="Skip auxiliary market-state pulls such as VIX, options state, and live depth snapshots.")
    parser.add_argument("--recompute-feature-screening", action="store_true", help="Force a recompute of the expensive correlation/VIF screening block instead of reusing the cached report.")
    parser.add_argument("--train-frac", type=float, default=0.60)
    parser.add_argument("--test-frac", type=float, default=0.20)
    parser.add_argument("--walk-frac", type=float, default=0.20)
    parser.add_argument("--capital", type=float, default=1_000_000.0)
    parser.add_argument("--live-poll-seconds", type=float, default=60.0, help="Seconds between LIVE + PAPER data polls.")
    parser.add_argument("--live-cycles", type=int, default=5, help="Number of LIVE + PAPER polling cycles before the session ends.")
    return parser.parse_args()


def main() -> int:
    args = prompt_runtime_configuration(parse_args())
    if not math.isclose(args.train_frac + args.test_frac + args.walk_frac, 1.0, rel_tol=1e-6):
        raise SystemExit("train-frac + test-frac + walk-frac must sum to 1.0")

    config = SystemConfig(
        mode=args.mode,
        broker_mode=args.broker_mode,
        universe_size=args.universe_size,
        top_n=args.top_n,
        capital=args.capital,
        refresh_existing_data=args.refresh_existing_data,
        rebuild_historical_cache=getattr(args, "rebuild_historical_cache", False),
        autofill_missing_data=getattr(args, "autofill_missing_data", False),
        enable_auxiliary_market_downloads=not args.disable_aux_market_downloads and getattr(args, "enable_auxiliary_market_downloads", True),
        recompute_feature_screening=getattr(args, "recompute_feature_screening", False),
        live_poll_seconds=args.live_poll_seconds,
        live_cycles=args.live_cycles,
    )
    print_missing_data_fill_policy(config.autofill_missing_data)
    with timed_step(
        "Subscription confirmation",
        "Subscription status is confirmed and local expiry reminders are updated.",
    ):
        ensure_subscription_confirmed(interactive=True)
    with timed_step(
        "IP whitelist status check",
        "Current public IPs are compared with the saved Zerodha whitelist values.",
    ):
        startup_ip_status = check_live_ip_whitelist(enforce=False)
        log(
            "IP status: "
            f"current IPv4={startup_ip_status['current_ipv4']} | saved IPv4={startup_ip_status['expected_ipv4']} | "
            f"current IPv6={startup_ip_status['current_ipv6']} | saved IPv6={startup_ip_status['expected_ipv6']}"
        )
        if startup_ip_status["matches"]:
            log(f"IP whitelist match detected via {startup_ip_status['matched_protocol']}.")
        else:
            log("No saved IP whitelist match detected.")
    if config.broker_mode.upper() == "LIVE":
        confirm_next_step(
            "Enforce live IP whitelist",
            "Live mode only proceeds if the current network exactly matches the saved whitelisted IP.",
        )
        with timed_step(
            "Live IP whitelist enforcement",
            "A mismatch raises an error before any live order can be placed.",
        ):
            ip_status = check_live_ip_whitelist(enforce=True)
            log(
                "Live IP whitelist check passed: "
                f"IPv4={ip_status['current_ipv4']} IPv6={ip_status['current_ipv6']} matched={ip_status['matched_protocol']}"
            )
    with timed_step(
        "Load API credentials",
        "API key and secret are loaded from file or requested interactively.",
    ):
        creds = load_credentials(args.credentials)
    kite, session = authenticate(creds)
    with timed_step(
        "Fetch profile",
        "A valid Zerodha profile dictionary is printed after successful authentication.",
    ):
        profile = kite.profile()
    log("Profile fetch succeeded after login.")
    print(profile)
    if args.login_only:
        return 0
    confirm_next_step(
        "Verify data entitlement and load instruments",
        "Instrument access is verified and the filtered NSE equity instrument list is prepared.",
    )
    with timed_step(
        "Verify data entitlement",
        "The script confirms the app can access the required market data endpoints.",
    ):
        verify_data_entitlement(kite, config)
    explain_historical_data_scope()
    explain_intraday_charge_model(config)
    charge_validation = validate_charge_model_for_nifty50()
    print("\nCharge-model validation on a representative NSE intraday equity trade:")
    print(charge_validation.to_string(index=False))
    print(charge_validation.attrs["reference_security_note"])
    with timed_step(
        "Load and filter instruments",
        "The Zerodha instrument dump is loaded and reduced to NSE equity candidates.",
    ):
        all_instruments = load_instruments(kite, config, refresh=args.refresh_instruments)
        instruments = resolve_equities(all_instruments)
    nifty50_charge_report = compare_charge_model_across_nifty50(instruments)
    print("\nNIFTY 50 charge-model consistency check:")
    if nifty50_charge_report.empty:
        print("No NIFTY 50 symbols from the default basket were found in the current instrument dump.")
    else:
        print(nifty50_charge_report.to_string(index=False))
        summary = nifty50_charge_report.attrs["summary"]
        print(
            "Charge-model summary: "
            f"symbols_checked={summary['symbols_checked']}, "
            f"max_abs_diff_pct_of_turnover={summary['max_abs_diff_pct_of_turnover']:.8f}, "
            f"all_within_0_01pct={summary['all_within_threshold']}"
        )
    if config.mode.upper() == "BACKTEST":
        symbols = [symbol for symbol in FIXED_TRADING_BASKET_SYMBOLS if symbol in set(instruments["tradingsymbol"].astype(str))]
        log(f"Using the fixed five-stock backtest basket: {symbols}")
    else:
        symbols = args.symbols or default_universe_symbols(instruments)[: config.universe_size]
        log(f"Using {len(symbols)} symbols from the NIFTY 50 default universe: {symbols[:10]}{'...' if len(symbols) > 10 else ''}")
    cache_summary = summarize_local_cache(symbols, config)
    downloaded_data_summary, available_not_downloaded = describe_historical_download_status(cache_summary, config)
    print("\nLocal historical data summary before backtest:")
    print(cache_summary.to_string(index=False))
    print("\nHistorical data downloaded from Zerodha:")
    print(downloaded_data_summary.to_string(index=False))
    print("\nHistorical data available from Zerodha but not downloaded in this run setup:")
    print(available_not_downloaded.to_string(index=False))
    covered_until = pd.to_datetime(cache_summary["end"]).max() if not cache_summary.empty else pd.NaT
    last_updated = pd.to_datetime(cache_summary["last_updated"], errors="coerce").max() if not cache_summary.empty else pd.NaT
    print(f"\nBacktest data currently available up to: {covered_until}")
    print(f"Backtest data currently available from: {pd.to_datetime(cache_summary['start'], errors='coerce').min() if not cache_summary.empty else pd.NaT}")
    print(f"Last local cache update seen across selected symbols: {last_updated}")
    print("If refresh is enabled, only missing symbols or newer candles are fetched.")
    if config.data_is_live:
        confirm_next_step(
            f"Run the LIVE + {config.broker_mode.upper()} session",
            "Live polling is a placeholder in this strategy template.",
        )
        live_result = run_live_paper_pipeline(kite, all_instruments, symbols, config)
        log(f"Authenticated session user: {session.user_id}")
        print(f"\nLIVE + {config.broker_mode.upper()} history summary:")
        print(live_result["history_summary"].head(20).to_string(index=False))
        print(f"\nLIVE + {config.broker_mode.upper()} missing-bar alignment summary:")
        if live_result["alignment_summary"].empty:
            print("No alignment summary was generated.")
        else:
            print(live_result["alignment_summary"].to_string(index=False))
        print(f"\nLIVE + {config.broker_mode.upper()} selected symbols: {live_result['selected_symbols']}")
        print(f"\nLIVE + {config.broker_mode.upper()} latest signal snapshot:")
        print(live_result["current_signals"].to_string(index=False))
        print(f"\nLIVE + {config.broker_mode.upper()} metrics:")
        print(live_result["metrics"])
        print(f"\nLIVE + {config.broker_mode.upper()} cycles run: {live_result['cycles_run']}")
        return 0
    confirm_next_step(
        "Run the backtest pipeline",
        "Historical data is updated, strategy placeholders are attached, and final metrics are printed.",
    )
    result = run_backtest_pipeline(kite, all_instruments, symbols, config, args.train_frac, args.test_frac, args.walk_frac)
    log(f"Authenticated session user: {session.user_id}")
    print("\nHistory summary:")
    print(result["history_summary"].head(20).to_string(index=False))
    print("\nMissing-bar alignment summary:")
    if result["alignment_summary"].empty:
        print("No alignment summary was generated.")
    else:
        print(result["alignment_summary"].to_string(index=False))
    print("\nTrain/Test/Walk-forward split summary:")
    print(result["split_summary"].to_string(index=False))
    print("\nStrategy note:")
    print(result["strategy_note"])
    print("\nSelected symbols:", result["selected_symbols"])
    print("\nCandidate table:")
    if result["candidate_table"].empty:
        print("No candidates were produced because the strategy logic is still placeholder-only.")
    else:
        print(result["candidate_table"].to_string(index=False))
    print("\nBacktest trades:")
    if result["backtest_trades"].empty:
        print("No test trades were generated under the placeholder strategy.")
    else:
        print(result["backtest_trades"].to_string(index=False))
    print("\nWalk-forward trades:")
    if result["walk_forward_trades"].empty:
        print("No walk-forward trades were generated under the placeholder strategy.")
    else:
        print(result["walk_forward_trades"].to_string(index=False))
    print("\nBacktest metrics by split:")
    print("test:", result["backtest_metrics"])
    print("walk_forward:", result["walk_forward_metrics"])
    print(f"\nArtifacts root: {ARTIFACTS}")
    print(f"Credentials template: {Path(__file__).resolve().parent / 'kite_credentials.example.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
