import json
import logging
import os
import re
import time as time_module
import uuid
from dataclasses import asdict
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

LOGGER = logging.getLogger(__name__)
DEBUG_LOG_ENABLED = os.getenv("APP_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
_DEBUG_LAST_EVENT_SIG: Optional[str] = None
_DEBUG_LAST_EVENT_TS: float = 0.0
if DEBUG_LOG_ENABLED and not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

try:
    import yfinance as yf

    YFINANCE_AVAILABLE = True
    YFINANCE_IMPORT_ERROR = ""
except Exception as exc:
    yf = None
    YFINANCE_AVAILABLE = False
    YFINANCE_IMPORT_ERROR = str(exc)

try:
    from src.prob_engine import (
        ABOVE_STRIKE,
        BELOW_STRIKE,
        FINISH_ABOVE,
        NOT_AVAILABLE,
        TOUCH_ANYTIME,
        ConfidenceScore,
        KellyInputs,
        build_session_probability_payload,
        mirrored_inputs_for_below_touch,
        normalize_contract_direction,
        normalize_contract_type,
        normalize_trade_contract_metadata,
        probability_event_label,
        RiskFreeRateError,
        compute_confidence,
        compute_kelly_recommendation,
        analytical_gbm,
        select_directional_finish,
        select_directional_touch,
        select_primary_estimate,
        select_primary_probability,
        resolve_risk_free_rate,
        risk_free_result_to_dict,
        MarketInputs,
        SimulationConfig,
        simulate_gbm,
        validate_inputs,
    )

    CALC_ENGINE_AVAILABLE = True
    CALC_ENGINE_ERROR = ""
except Exception as exc:
    ABOVE_STRIKE = "ABOVE_STRIKE"
    BELOW_STRIKE = "BELOW_STRIKE"
    FINISH_ABOVE = "FINISH_ABOVE"
    TOUCH_ANYTIME = "TOUCH_ANYTIME"
    NOT_AVAILABLE = "N/A"

    def normalize_contract_type(value: Any, default: str = FINISH_ABOVE, allow_na: bool = False) -> str:
        del value, allow_na
        return default

    def normalize_contract_direction(value: Any, default: str = ABOVE_STRIKE, allow_na: bool = False) -> str:
        del value, allow_na
        return default

    def probability_event_label(contract_direction: str) -> str:
        del contract_direction
        return "P(price >= strike)"

    def normalize_trade_contract_metadata(trade: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(trade)
        normalized["contract_type"] = normalize_contract_type(
            normalized.get("contract_type"),
            default=NOT_AVAILABLE,
            allow_na=True,
        )
        normalized["contract_direction"] = normalize_contract_direction(
            normalized.get("contract_direction"),
            default=NOT_AVAILABLE,
            allow_na=True,
        )
        return normalized

    CALC_ENGINE_AVAILABLE = False
    CALC_ENGINE_ERROR = str(exc)

try:
    import src.prob_engine.polymarket as polymarket_api
    from src.prob_engine.polymarket import (
        FILTER_PRESETS,
        MarketFilter,
        fetch_market_by_id,
        fetch_markets,
        filter_markets,
        get_orderbook,
        parse_market_prices,
        search_markets,
    )
    get_ok = getattr(polymarket_api, "get_ok", lambda: True)

    POLYMARKET_AVAILABLE = True
    POLYMARKET_ERROR = ""
except Exception as exc:
    polymarket_api = None
    FILTER_PRESETS = {}
    MarketFilter = None
    get_ok = lambda: False
    POLYMARKET_AVAILABLE = False
    POLYMARKET_ERROR = str(exc)


TRADES_FILE = Path("trades.json")
APP_SETTINGS_FILE = Path("app_settings.json")
RISK_FREE_CACHE_FILE = Path("risk_free_cache.json")
TRADE_STATUSES = ["OPEN", "WON", "LOST", "CANCELLED"]
TRADE_DIRECTIONS = ["YES", "NO"]
CLOSED_STATUSES = {"WON", "LOST", "CANCELLED"}
CONTRACT_TYPE_LABEL_TO_VALUE = {
    "Close At or Above Strike at Expiry": FINISH_ABOVE,
    "Hit Strike at Any Point Before Expiry": TOUCH_ANYTIME,
}
CONTRACT_DIRECTION_LABEL_TO_VALUE = {
    "Above Strike": ABOVE_STRIKE,
    "Below Strike": BELOW_STRIKE,
}
CONTRACT_TYPE_VALUES = [FINISH_ABOVE, TOUCH_ANYTIME]
CONTRACT_DIRECTION_VALUES = [ABOVE_STRIKE, BELOW_STRIKE]
TRADE_CONTRACT_TYPE_OPTIONS = [FINISH_ABOVE, TOUCH_ANYTIME, NOT_AVAILABLE]


# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Probability Calculator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- LIGHT THEME CSS ---
st.markdown(
    """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #000000;
    }

    div[data-testid="metric-container"] {
        background-color: #F0F2F6;
        border: 1px solid #D1D5DB;
        padding: 15px;
        border-radius: 10px;
        color: #000000;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    div[data-testid="metric-container"] > label[data-testid="stMetricLabel"] > div {
        color: #4B5563 !important;
        font-weight: 500;
    }

    div[data-testid="metric-container"] > div[data-testid="stMetricValue"] > div {
        color: #111827 !important;
        font-weight: 700;
    }

    section[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        border-right: 1px solid #E5E7EB;
    }

    .stButton > button[kind="primary"] {
        background: #16A34A;
        color: #FFFFFF;
        border: 0;
        border-radius: 10px;
        font-weight: 700;
        transition: all 0.2s ease-in-out;
    }

    .stButton > button[kind="primary"]:hover {
        background: #15803D;
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(22, 163, 74, 0.25);
    }

    div[data-testid="stStatusWidget"] {
        display: none !important;
    }

    h1, h2, h3 {
        color: #111827 !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. TRADE LOGGER HELPERS
# -----------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_trade_id() -> str:
    return str(uuid.uuid4())


def _as_iso_date(value: Any) -> str:
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return None
        value = stripped
    parsed = float(value)
    if np.isnan(parsed):
        return None
    return parsed


def _optional_float_safe(value: Any) -> Optional[float]:
    try:
        return _optional_float(value)
    except (TypeError, ValueError):
        return None


def debug_event(message: str, **fields: Any) -> None:
    global _DEBUG_LAST_EVENT_SIG
    global _DEBUG_LAST_EVENT_TS
    if not DEBUG_LOG_ENABLED:
        return
    if fields:
        try:
            serialized = json.dumps(fields, default=str, sort_keys=True)
        except Exception:
            serialized = str(fields)
        event_sig = f"{str(message)}|{serialized}"
        now_ts = time_module.time()
        if _DEBUG_LAST_EVENT_SIG == event_sig and (now_ts - _DEBUG_LAST_EVENT_TS) < 5.0:
            return
        _DEBUG_LAST_EVENT_SIG = event_sig
        _DEBUG_LAST_EVENT_TS = now_ts
        LOGGER.info("[debug] %s | %s", str(message), serialized)
    else:
        event_sig = str(message)
        now_ts = time_module.time()
        if _DEBUG_LAST_EVENT_SIG == event_sig and (now_ts - _DEBUG_LAST_EVENT_TS) < 5.0:
            return
        _DEBUG_LAST_EVENT_SIG = event_sig
        _DEBUG_LAST_EVENT_TS = now_ts
        LOGGER.info("[debug] %s", str(message))


def _confidence_band_color(score: int) -> str:
    if score >= 20:
        return "#16A34A"
    if score >= 13:
        return "#CA8A04"
    if score >= 7:
        return "#EA580C"
    return "#DC2626"


def _confidence_cell_style(score: Optional[float]) -> str:
    parsed = _optional_float_safe(score)
    if parsed is None:
        return ""
    color = _confidence_band_color(int(parsed))
    return f"background-color: {color}; color: #FFFFFF;"


@st.cache_data(ttl=120, show_spinner=False)
def fetch_current_price_for_ticker(symbol: str) -> Tuple[Optional[float], Optional[str]]:
    normalized = symbol.strip().upper()
    if not normalized:
        return None, "Ticker is empty."
    if not YFINANCE_AVAILABLE:
        return None, f"yfinance is unavailable: {YFINANCE_IMPORT_ERROR}"

    try:
        ticker = yf.Ticker(normalized)
    except Exception as exc:
        return None, f"Could not initialize yfinance ticker for {normalized}: {exc}"

    last_error: Optional[str] = None
    fast_info = None
    try:
        fast_info = ticker.fast_info
    except Exception as exc:
        last_error = str(exc)

    if fast_info:
        for key in (
            "lastPrice",
            "last_price",
            "regularMarketPrice",
            "regular_market_price",
            "previousClose",
            "previous_close",
        ):
            value = fast_info.get(key)
            if value is None:
                continue
            try:
                return float(value), None
            except (TypeError, ValueError):
                last_error = f"Invalid fast_info price for key '{key}'"

    try:
        hist = ticker.history(period="1d", interval="1m", auto_adjust=False, prepost=True)
        if hist is None or hist.empty:
            hist = ticker.history(period="5d", interval="1d", auto_adjust=False, prepost=False)
        if hist is not None and not hist.empty:
            close_series = hist.get("Close")
            if close_series is not None:
                close_series = close_series.dropna()
                if not close_series.empty:
                    return float(close_series.iloc[-1]), None
        if last_error:
            return None, f"Could not fetch quote for {normalized}: {last_error}"
        return None, f"No quote found for {normalized}."
    except Exception as exc:
        if last_error:
            return None, f"Could not fetch quote for {normalized}: {last_error}; fallback failed: {exc}"
        return None, f"Could not fetch quote for {normalized}: {exc}"


def compute_time_horizon(
    start_date: date,
    expiry_date: date,
    horizon_basis: str,
) -> Tuple[Optional[float], Optional[float], Optional[str], Optional[str]]:
    if horizon_basis == "Market Open to Close (Hours)":
        start_dt = datetime.combine(start_date, time(hour=9, minute=30))
        expiry_dt = datetime.combine(expiry_date, time(hour=16, minute=0))
        horizon_hours = (expiry_dt - start_dt).total_seconds() / 3600.0
        if horizon_hours <= 0:
            return None, None, None, "Expiry must be after Start Date for market-hours mode."
        horizon_days = horizon_hours / 24.0
        t_years = horizon_hours / (24.0 * 365.25)
        return t_years, horizon_days, f"{horizon_hours:.2f} Hours", None

    days_diff = (expiry_date - start_date).days
    if days_diff <= 0:
        return None, None, None, "Expiry must be after Start Date."
    horizon_days = float(days_diff)
    t_years = horizon_days / 365.25
    return t_years, horizon_days, f"{days_diff} Days", None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_market_datetime(value: Any) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _to_float_default(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _days_left(end_dt: Optional[datetime]) -> Optional[float]:
    if end_dt is None:
        return None
    return (end_dt - _utc_now()).total_seconds() / 86400.0


def _human_time_remaining(end_dt: Optional[datetime]) -> str:
    if end_dt is None:
        return "Unknown"
    seconds_left = int((end_dt - _utc_now()).total_seconds())
    if seconds_left <= 0:
        return "Expired"
    days, rem = divmod(seconds_left, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {minutes}m"
    if hours > 0:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def _extract_market_token_id(market: Dict[str, Any]) -> Optional[str]:
    tokens = market.get("tokens")
    if isinstance(tokens, list) and tokens:
        yes_candidate = None
        first_candidate = None
        for token in tokens:
            if not isinstance(token, dict):
                continue
            token_id = str(
                token.get("token_id")
                or token.get("tokenId")
                or token.get("asset_id")
                or token.get("id")
                or ""
            ).strip()
            if not token_id:
                continue
            if first_candidate is None:
                first_candidate = token_id
            outcome = str(token.get("outcome") or "").strip().lower()
            if outcome == "yes":
                yes_candidate = token_id
        return yes_candidate or first_candidate

    clob_ids = market.get("clobTokenIds") or market.get("clob_token_ids")
    if isinstance(clob_ids, list) and clob_ids:
        return str(clob_ids[0]).strip()
    if isinstance(clob_ids, str):
        text = clob_ids.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip()
        except json.JSONDecodeError:
            return text
    return None


def _extract_asset_and_strike(question: str) -> Tuple[Optional[str], Optional[float]]:
    text = str(question or "").strip()
    if not text:
        return None, None

    asset_map = [
        (r"\bbitcoin\b|\bbtc\b", "BTC"),
        (r"\bethereum\b|\beth\b", "ETH"),
        (r"\bsolana\b|\bsol\b", "SOL"),
        (r"\bspy\b|\bs&p\b|\bspx\b", "SPY"),
        (r"\bgold\b", "GOLD"),
        (r"\boil\b", "OIL"),
    ]
    asset = None
    lowered = text.lower()
    for pattern, symbol in asset_map:
        if re.search(pattern, lowered, flags=re.IGNORECASE):
            asset = symbol
            break

    strike = None
    strike_patterns = [
        r"above\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"below\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"over\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"under\s*\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
    ]
    for pattern in strike_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1).replace(",", "")
        try:
            strike = float(candidate)
            break
        except ValueError:
            continue

    return asset, strike


def _price_color(price: float) -> str:
    distance = abs(float(price) - 0.5)
    if distance < 0.1:
        return "#FEF3C7"
    return "#DCFCE7"


@st.cache_data(ttl=60, show_spinner=False)
def fetch_polymarket_markets_cached(
    refresh_nonce: int,
    limit: int,
    offset: int,
    active: bool,
    closed: bool,
    search_query: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    del refresh_nonce
    if not POLYMARKET_AVAILABLE:
        debug_event("polymarket_unavailable", import_error=POLYMARKET_ERROR)
        return [], {"status_code": None, "message": POLYMARKET_ERROR}

    clob_ok = get_ok()
    if search_query.strip():
        # For keyword mode, search across the full searchable set.
        markets = search_markets(search_query.strip(), limit=0)
    else:
        markets = fetch_markets(limit=limit, offset=offset, active=active, closed=closed)

    error_info: Dict[str, Any] = {}
    if polymarket_api is not None:
        error_info = polymarket_api.get_last_api_error()
    error_info["clob_ok"] = bool(clob_ok)
    debug_event(
        "polymarket_fetch_completed",
        clob_ok=bool(clob_ok),
        market_count=len(markets or []),
        search_query=search_query.strip(),
        error_info=error_info,
    )

    return list(markets or []), error_info


def load_trades() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if not TRADES_FILE.exists():
        return [], None

    try:
        with TRADES_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        return [], f"Failed to parse {TRADES_FILE.name}: {exc}"
    except OSError as exc:
        return [], f"Failed to read {TRADES_FILE.name}: {exc}"

    if not isinstance(data, list):
        return [], f"{TRADES_FILE.name} must contain a JSON array of trades."

    normalized: List[Dict[str, Any]] = []
    for raw in data:
        if not isinstance(raw, dict):
            continue
        trade = {
            "id": str(raw.get("id") or new_trade_id()),
            "date_placed": _as_iso_date(raw.get("date_placed", date.today().isoformat())),
            "asset": str(raw.get("asset", "")).strip(),
            "contract": str(raw.get("contract", "")).strip(),
            "contract_type": normalize_contract_type(
                raw.get("contract_type"),
                default=NOT_AVAILABLE,
                allow_na=True,
            ),
            "contract_direction": normalize_contract_direction(
                raw.get("contract_direction"),
                default=NOT_AVAILABLE,
                allow_na=True,
            ),
            "strike_price": float(raw.get("strike_price", 0.0) or 0.0),
            "expiry_date": _as_iso_date(raw.get("expiry_date", date.today().isoformat())),
            "model_probability": float(raw.get("model_probability", 0.5) or 0.5),
            "market_price_entry": float(raw.get("market_price_entry", 0.5) or 0.5),
            "direction": str(raw.get("direction", "YES")).upper(),
            "bet_amount": float(raw.get("bet_amount", 0.0) or 0.0),
            "kelly_recommended_amount": float(raw.get("kelly_recommended_amount", 0.0) or 0.0),
            "risk_free_rate_used": _optional_float_safe(raw.get("risk_free_rate_used")),
            "risk_free_source": str(raw.get("risk_free_source", "")),
            "risk_free_label": str(raw.get("risk_free_label", "")),
            "risk_free_fetched_at": str(raw.get("risk_free_fetched_at", "")),
            "status": str(raw.get("status", "OPEN")).upper(),
            "close_price": _optional_float_safe(raw.get("close_price")),
            "profit_manual_input": _optional_float_safe(raw.get("profit_manual_input")),
            "confidence_score": _optional_float_safe(raw.get("confidence_score")),
            "confidence_label": str(raw.get("confidence_label", "N/A")),
            "confidence_breakdown": raw.get("confidence_breakdown")
            if isinstance(raw.get("confidence_breakdown"), dict)
            else {},
            "confidence_warnings": raw.get("confidence_warnings")
            if isinstance(raw.get("confidence_warnings"), list)
            else [],
            "notes": str(raw.get("notes", "")),
            "created_at": str(raw.get("created_at") or now_iso()),
            "updated_at": str(raw.get("updated_at") or now_iso()),
            "resolved_at": raw.get("resolved_at"),
        }

        trade = normalize_trade_contract_metadata(trade)

        if trade["direction"] not in TRADE_DIRECTIONS:
            trade["direction"] = "YES"
        if trade["status"] not in TRADE_STATUSES:
            trade["status"] = "OPEN"
        if trade["confidence_score"] is not None:
            trade["confidence_score"] = int(max(0, min(100, float(trade["confidence_score"]))))
        if not trade["confidence_label"]:
            trade["confidence_label"] = "N/A"

        try:
            trade = recompute_derived_fields(trade)
        except Exception:
            trade["edge_entry"] = float(raw.get("edge_entry", 0.0) or 0.0)
            trade["pnl_realized"] = float(raw.get("pnl_realized", 0.0) or 0.0)

        normalized.append(trade)

    return normalized, None


def save_trades(trades: List[Dict[str, Any]]) -> None:
    tmp_path = TRADES_FILE.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(trades, f, indent=2)
    os.replace(tmp_path, TRADES_FILE)


def load_app_settings() -> Tuple[Dict[str, Any], Optional[str]]:
    default_settings: Dict[str, Any] = {
        "permanent_bankroll": 1000.0,
        "permanent_kelly_fraction": 0.5,
        "risk_free_auto_fetch": True,
        "risk_free_manual_percent": 4.0,
    }

    if not APP_SETTINGS_FILE.exists():
        return default_settings, None

    try:
        with APP_SETTINGS_FILE.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        return default_settings, f"Failed to parse {APP_SETTINGS_FILE.name}: {exc}"
    except OSError as exc:
        return default_settings, f"Failed to read {APP_SETTINGS_FILE.name}: {exc}"

    if not isinstance(raw, dict):
        return default_settings, f"{APP_SETTINGS_FILE.name} must contain a JSON object."

    try:
        permanent_bankroll = float(raw.get("permanent_bankroll", 1000.0))
    except (TypeError, ValueError):
        return default_settings, "Invalid permanent bankroll in settings; using default."
    try:
        permanent_kelly_fraction = float(raw.get("permanent_kelly_fraction", 0.5))
    except (TypeError, ValueError):
        return default_settings, "Invalid permanent Kelly fraction in settings; using default."
    try:
        risk_free_manual_percent = float(raw.get("risk_free_manual_percent", 4.0))
    except (TypeError, ValueError):
        return default_settings, "Invalid manual risk-free setting in settings; using default."
    risk_free_auto_fetch = bool(raw.get("risk_free_auto_fetch", True))

    if permanent_bankroll <= 0.0:
        return default_settings, "Permanent bankroll must be > 0; using default."
    if not (0.1 <= permanent_kelly_fraction <= 1.0):
        return default_settings, "Permanent Kelly fraction must be in [0.1, 1.0]; using default."
    if risk_free_manual_percent < 0.0:
        return default_settings, "Manual risk-free rate must be >= 0; using default."

    return {
        "permanent_bankroll": permanent_bankroll,
        "permanent_kelly_fraction": permanent_kelly_fraction,
        "risk_free_auto_fetch": risk_free_auto_fetch,
        "risk_free_manual_percent": risk_free_manual_percent,
    }, None


def save_app_settings(settings: Dict[str, Any]) -> None:
    tmp_path = APP_SETTINGS_FILE.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp_path, APP_SETTINGS_FILE)


def validate_trade_input(trade: Dict[str, Any]) -> None:
    errors: List[str] = []

    if not str(trade.get("asset", "")).strip():
        errors.append("Asset name/ticker is required.")
    if not str(trade.get("contract", "")).strip():
        errors.append("Polymarket contract name or URL is required.")

    try:
        model_probability = float(trade.get("model_probability", 0.0))
    except (TypeError, ValueError):
        model_probability = -1.0
        errors.append("Model probability must be numeric.")
    try:
        market_price = float(trade.get("market_price_entry", 0.0))
    except (TypeError, ValueError):
        market_price = -1.0
        errors.append("Polymarket entry price must be numeric.")
    try:
        bet_amount = float(trade.get("bet_amount", 0.0))
    except (TypeError, ValueError):
        bet_amount = -1.0
        errors.append("Bet amount must be numeric.")
    try:
        kelly_amount = float(trade.get("kelly_recommended_amount", 0.0))
    except (TypeError, ValueError):
        kelly_amount = -1.0
        errors.append("Kelly recommended amount must be numeric.")
    risk_free_rate_used = _optional_float_safe(trade.get("risk_free_rate_used"))
    if risk_free_rate_used is not None and risk_free_rate_used < 0.0:
        errors.append("risk_free_rate_used must be >= 0 when provided.")

    close_price: Optional[float] = None
    manual_profit: Optional[float] = None
    try:
        close_price = _optional_float(trade.get("close_price"))
    except (TypeError, ValueError):
        errors.append("Close price must be numeric when provided.")
    try:
        manual_profit = _optional_float(trade.get("profit_manual_input"))
    except (TypeError, ValueError):
        errors.append("Manual profit must be numeric when provided.")

    if not (0.0 <= model_probability <= 1.0):
        errors.append("Model probability must be in [0, 1].")
    if not (0.0 < market_price < 1.0):
        errors.append("Polymarket entry price must be between 0 and 1 (exclusive).")
    if bet_amount <= 0.0:
        errors.append("Bet amount must be greater than 0.")
    if kelly_amount < 0.0:
        errors.append("Kelly recommended amount must be >= 0.")
    if close_price is not None and not (0.0 <= close_price <= 1.0):
        errors.append("Close price must be in [0, 1].")

    if str(trade.get("direction", "")).upper() not in TRADE_DIRECTIONS:
        errors.append("Direction must be YES or NO.")
    if str(trade.get("status", "")).upper() not in TRADE_STATUSES:
        errors.append("Status must be OPEN/WON/LOST/CANCELLED.")
    if normalize_contract_type(trade.get("contract_type"), default=NOT_AVAILABLE, allow_na=True) not in TRADE_CONTRACT_TYPE_OPTIONS:
        errors.append("contract_type must be FINISH_ABOVE, TOUCH_ANYTIME, or N/A.")
    if normalize_contract_direction(trade.get("contract_direction"), default=NOT_AVAILABLE, allow_na=True) not in (
        ABOVE_STRIKE,
        BELOW_STRIKE,
        NOT_AVAILABLE,
    ):
        errors.append("contract_direction must be ABOVE_STRIKE, BELOW_STRIKE, or N/A.")

    if errors:
        raise ValueError(" ".join(errors))

    trade["close_price"] = close_price
    trade["profit_manual_input"] = manual_profit
    trade.update(normalize_trade_contract_metadata(trade))


def compute_signed_edge(trade: Dict[str, Any]) -> float:
    p_model = float(trade["model_probability"])
    p_market = float(trade["market_price_entry"])
    direction = str(trade["direction"]).upper()

    if direction == "YES":
        return p_model - p_market
    return p_market - p_model


def compute_resolved_pnl(trade: Dict[str, Any]) -> float:
    status = str(trade["status"]).upper()
    direction = str(trade["direction"]).upper()
    market_price = float(trade["market_price_entry"])
    bet_amount = float(trade["bet_amount"])
    manual_profit = _optional_float_safe(trade.get("profit_manual_input"))

    if status in {"OPEN", "CANCELLED"}:
        return 0.0
    if manual_profit is not None and status in {"WON", "LOST"}:
        return manual_profit
    if status == "LOST":
        return -bet_amount

    if status == "WON":
        if direction == "YES":
            return (1.0 / market_price - 1.0) * bet_amount
        denominator = 1.0 - market_price
        if denominator <= 0.0:
            raise ValueError("Invalid NO-bet entry price; must be < 1.")
        return (1.0 / denominator - 1.0) * bet_amount

    return 0.0


def recompute_derived_fields(trade: Dict[str, Any]) -> Dict[str, Any]:
    trade["close_price"] = _optional_float_safe(trade.get("close_price"))
    trade["profit_manual_input"] = _optional_float_safe(trade.get("profit_manual_input"))
    trade["edge_entry"] = float(compute_signed_edge(trade))
    trade["pnl_realized"] = float(compute_resolved_pnl(trade))

    status = str(trade["status"]).upper()
    if status in CLOSED_STATUSES and not trade.get("resolved_at"):
        trade["resolved_at"] = now_iso()
    if status == "OPEN":
        trade["resolved_at"] = None

    trade["updated_at"] = now_iso()
    return trade


def compute_summary_metrics(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(trades)
    open_count = sum(1 for t in trades if t["status"] == "OPEN")
    closed_count = sum(1 for t in trades if t["status"] in CLOSED_STATUSES)
    wins = sum(1 for t in trades if t["status"] == "WON")
    losses = sum(1 for t in trades if t["status"] == "LOST")

    win_rate = (wins / (wins + losses)) if (wins + losses) > 0 else 0.0
    total_pnl = float(sum(float(t.get("pnl_realized", 0.0)) for t in trades))

    if trades:
        best_trade = max(trades, key=lambda t: float(t.get("pnl_realized", 0.0)))
        worst_trade = min(trades, key=lambda t: float(t.get("pnl_realized", 0.0)))
        best_pnl = float(best_trade.get("pnl_realized", 0.0))
        worst_pnl = float(worst_trade.get("pnl_realized", 0.0))
        best_label = f"{best_trade.get('asset', 'N/A')} ({str(best_trade.get('id', ''))[:8]})"
        worst_label = f"{worst_trade.get('asset', 'N/A')} ({str(worst_trade.get('id', ''))[:8]})"
        avg_edge = float(np.mean([float(t.get("edge_entry", 0.0)) for t in trades]))
    else:
        best_pnl = 0.0
        worst_pnl = 0.0
        best_label = "n/a"
        worst_label = "n/a"
        avg_edge = 0.0

    closed_trades = [t for t in trades if t["status"] in CLOSED_STATUSES]

    def _resolution_sort_key(trade: Dict[str, Any]) -> str:
        return str(trade.get("resolved_at") or trade.get("date_placed") or "")

    closed_trades.sort(key=_resolution_sort_key)
    cumulative = 0.0
    peak = 0.0
    drawdown = 0.0

    for trade in closed_trades:
        cumulative += float(trade.get("pnl_realized", 0.0))
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak - cumulative)

    current_drawdown = max(peak - cumulative, 0.0) if closed_trades else 0.0

    return {
        "total": total,
        "open": open_count,
        "closed": closed_count,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "best_pnl": best_pnl,
        "worst_pnl": worst_pnl,
        "best_label": best_label,
        "worst_label": worst_label,
        "avg_edge": avg_edge,
        "max_drawdown": drawdown,
        "current_drawdown": current_drawdown,
    }


def find_significant_risk_free_changes(
    trades: List[Dict[str, Any]],
    threshold_decimal: float = 0.0025,
) -> List[str]:
    observations: List[Tuple[str, str, float]] = []

    for trade in trades:
        rate_val = _optional_float_safe(trade.get("risk_free_rate_used"))
        if rate_val is None:
            continue
        trade_date = str(trade.get("date_placed", ""))
        asset = str(trade.get("asset", ""))
        observations.append((trade_date, asset, float(rate_val)))

    observations.sort(key=lambda x: x[0])
    alerts: List[str] = []
    for prev, curr in zip(observations, observations[1:]):
        prev_date, prev_asset, prev_rate = prev
        curr_date, curr_asset, curr_rate = curr
        delta = abs(curr_rate - prev_rate)
        if delta >= threshold_decimal:
            alerts.append(
                f"Risk-free rate shifted by {delta:.2%} between {prev_date} ({prev_asset}, {prev_rate:.2%}) "
                f"and {curr_date} ({curr_asset}, {curr_rate:.2%})."
            )

    return alerts


def build_trades_dataframe(trades: List[Dict[str, Any]]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=[
                "id",
                "date_placed",
                "asset",
                "contract",
                "contract_type",
                "contract_direction",
                "strike_price",
                "expiry_date",
                "model_probability",
                "market_price_entry",
                "direction",
                "bet_amount",
                "kelly_recommended_amount",
                "risk_free_rate_used",
                "risk_free_source",
                "risk_free_label",
                "risk_free_fetched_at",
                "status",
                "notes",
                "edge_entry",
                "pnl_realized",
                "close_price",
                "profit_manual_input",
                "confidence_score",
                "confidence_label",
                "confidence_breakdown",
                "confidence_warnings",
                "resolved_at",
                "created_at",
                "updated_at",
            ]
        )

    df = pd.DataFrame(trades)
    required_columns = [
        "confidence_score",
        "confidence_label",
        "confidence_breakdown",
        "confidence_warnings",
        "contract_type",
        "contract_direction",
    ]
    for column in required_columns:
        if column not in df.columns:
            if column == "contract_type":
                df[column] = NOT_AVAILABLE
            elif column == "contract_direction":
                df[column] = NOT_AVAILABLE
            else:
                df[column] = None
    df["contract_type"] = df["contract_type"].apply(
        lambda v: normalize_contract_type(v, default=NOT_AVAILABLE, allow_na=True)
    )
    df["contract_direction"] = df["contract_direction"].apply(
        lambda v: normalize_contract_direction(v, default=NOT_AVAILABLE, allow_na=True)
    )
    df = df.sort_values(by="date_placed", ascending=False, na_position="last")
    return df.reset_index(drop=True)


def row_status_style(row: pd.Series) -> List[str]:
    status = str(row.get("status", "")).upper()
    if status == "OPEN":
        color = "#DBEAFE"
    elif status == "WON":
        color = "#DCFCE7"
    elif status == "LOST":
        color = "#FEE2E2"
    elif status == "CANCELLED":
        color = "#F3F4F6"
    else:
        color = "#FFFFFF"

    return [f"background-color: {color}"] * len(row)


def persist_trades_and_rerun(trades: List[Dict[str, Any]]) -> None:
    try:
        save_trades(trades)
    except OSError as exc:
        st.error(f"Failed to save trades: {exc}")
        return

    st.session_state["trades"] = trades
    st.rerun()


# -----------------------------------------------------------------------------
# 3. SESSION STATE INIT
# -----------------------------------------------------------------------------
if "trades" not in st.session_state:
    loaded_trades, load_error = load_trades()
    st.session_state["trades"] = loaded_trades
    st.session_state["trades_load_error"] = load_error
if "app_settings" not in st.session_state:
    settings, settings_error = load_app_settings()
    st.session_state["app_settings"] = settings
    st.session_state["app_settings_error"] = settings_error

if "latest_model_probability" not in st.session_state:
    st.session_state["latest_model_probability"] = None
if "latest_model_probability_source" not in st.session_state:
    st.session_state["latest_model_probability_source"] = None
if "latest_contract_type" not in st.session_state:
    st.session_state["latest_contract_type"] = FINISH_ABOVE
if "latest_contract_direction" not in st.session_state:
    st.session_state["latest_contract_direction"] = ABOVE_STRIKE
if "latest_confidence_score" not in st.session_state:
    st.session_state["latest_confidence_score"] = None
if "latest_confidence_payload" not in st.session_state:
    st.session_state["latest_confidence_payload"] = None
if "kelly_prefill_probability" not in st.session_state:
    initial_prefill = st.session_state.get("latest_model_probability")
    st.session_state["kelly_prefill_probability"] = float(initial_prefill) if initial_prefill is not None else 0.5
if "latest_kelly_recommendation" not in st.session_state:
    st.session_state["latest_kelly_recommendation"] = None
if "latest_kelly_source" not in st.session_state:
    st.session_state["latest_kelly_source"] = None

if "calc_symbol" not in st.session_state:
    st.session_state["calc_symbol"] = ""
if "calc_S0" not in st.session_state:
    st.session_state["calc_S0"] = 82.20
if "calc_K" not in st.session_state:
    st.session_state["calc_K"] = 0.0
if "calc_start_date" not in st.session_state:
    st.session_state["calc_start_date"] = date.today()
if "calc_expiry_date" not in st.session_state:
    st.session_state["calc_expiry_date"] = date.today()
if "calc_mode" not in st.session_state:
    st.session_state["calc_mode"] = "REAL_WORLD (CAPM)"
if "calc_beta" not in st.session_state:
    st.session_state["calc_beta"] = 0.0
if "calc_market_return_pct" not in st.session_state:
    st.session_state["calc_market_return_pct"] = 9.0
if "calc_rf_pct" not in st.session_state:
    st.session_state["calc_rf_pct"] = 4.0
if "calc_iv_pct" not in st.session_state:
    st.session_state["calc_iv_pct"] = 0.0
if "calc_n_paths" not in st.session_state:
    st.session_state["calc_n_paths"] = 20000
if "calc_steps_per_day" not in st.session_state:
    st.session_state["calc_steps_per_day"] = 7
if "calc_seed" not in st.session_state:
    st.session_state["calc_seed"] = 42
if "contract_type" not in st.session_state:
    st.session_state["contract_type"] = FINISH_ABOVE
if "contract_direction" not in st.session_state:
    st.session_state["contract_direction"] = ABOVE_STRIKE
if "calc_price_fetch_status" not in st.session_state:
    st.session_state["calc_price_fetch_status"] = None
if "calc_last_fetched_symbol" not in st.session_state:
    st.session_state["calc_last_fetched_symbol"] = None
if "w_calc_symbol" not in st.session_state:
    st.session_state["w_calc_symbol"] = str(st.session_state["calc_symbol"])
if "w_calc_S0" not in st.session_state:
    st.session_state["w_calc_S0"] = float(st.session_state["calc_S0"])
if "w_calc_K_text" not in st.session_state:
    st.session_state["w_calc_K_text"] = ""
if "w_calc_beta_text" not in st.session_state:
    st.session_state["w_calc_beta_text"] = ""
if "w_calc_iv_pct_text" not in st.session_state:
    st.session_state["w_calc_iv_pct_text"] = ""
if "calc_horizon_basis" not in st.session_state:
    st.session_state["calc_horizon_basis"] = "Calendar Days"
if "latest_risk_free_rate_decimal" not in st.session_state:
    st.session_state["latest_risk_free_rate_decimal"] = None
if "latest_risk_free_context" not in st.session_state:
    st.session_state["latest_risk_free_context"] = None
if "w_calc_manual_rf_pct" not in st.session_state:
    st.session_state["w_calc_manual_rf_pct"] = float(st.session_state["app_settings"].get("risk_free_manual_percent", 4.0))
if "w_calc_rf_pct" not in st.session_state:
    st.session_state["w_calc_rf_pct"] = float(st.session_state["calc_rf_pct"])
if "calc_last_rf_autofill_signature" not in st.session_state:
    st.session_state["calc_last_rf_autofill_signature"] = None
if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "Calculator"

if "scanner_refresh_nonce" not in st.session_state:
    st.session_state["scanner_refresh_nonce"] = 0
if "scanner_cached_markets" not in st.session_state:
    st.session_state["scanner_cached_markets"] = []
if "scanner_last_refresh_iso" not in st.session_state:
    st.session_state["scanner_last_refresh_iso"] = None
if "scanner_api_status" not in st.session_state:
    st.session_state["scanner_api_status"] = "offline"
if "scanner_selected_market_id" not in st.session_state:
    st.session_state["scanner_selected_market_id"] = None
if "scanner_asset" not in st.session_state:
    st.session_state["scanner_asset"] = ""
if "scanner_strike" not in st.session_state:
    st.session_state["scanner_strike"] = None
if "scanner_expiry" not in st.session_state:
    st.session_state["scanner_expiry"] = None
if "scanner_market_price" not in st.session_state:
    st.session_state["scanner_market_price"] = None
if "scanner_contract_name" not in st.session_state:
    st.session_state["scanner_contract_name"] = ""
if "trade_prefill_pending" not in st.session_state:
    st.session_state["trade_prefill_pending"] = False
if "scanner_auto_refresh_enabled" not in st.session_state:
    st.session_state["scanner_auto_refresh_enabled"] = False
if "scanner_next_refresh_epoch" not in st.session_state:
    st.session_state["scanner_next_refresh_epoch"] = time_module.time() + 60.0
if "scanner_preset_name" not in st.session_state:
    st.session_state["scanner_preset_name"] = "Weekly Finance"
if "scanner_last_applied_preset" not in st.session_state:
    st.session_state["scanner_last_applied_preset"] = None
if "scanner_expiry_filter_label" not in st.session_state:
    st.session_state["scanner_expiry_filter_label"] = "This Week"
if "scanner_min_volume" not in st.session_state:
    st.session_state["scanner_min_volume"] = 0.0
if "scanner_min_liquidity" not in st.session_state:
    st.session_state["scanner_min_liquidity"] = 500.0
if "scanner_search_query_text" not in st.session_state:
    st.session_state["scanner_search_query_text"] = ""
if "scanner_asset_keywords_text" not in st.session_state:
    st.session_state["scanner_asset_keywords_text"] = ""
if "scanner_show_quick_kelly_for" not in st.session_state:
    st.session_state["scanner_show_quick_kelly_for"] = None
if "scanner_only_edge" not in st.session_state:
    st.session_state["scanner_only_edge"] = False

if "trade_date_placed" not in st.session_state:
    st.session_state["trade_date_placed"] = date.today()
if "trade_asset_input" not in st.session_state:
    st.session_state["trade_asset_input"] = ""
if "trade_contract_input" not in st.session_state:
    st.session_state["trade_contract_input"] = ""
if "trade_strike_price_input" not in st.session_state:
    st.session_state["trade_strike_price_input"] = 0.0
if "trade_expiry_date" not in st.session_state:
    st.session_state["trade_expiry_date"] = date.today()
if "trade_model_probability_input" not in st.session_state:
    prefill_prob = st.session_state.get("latest_model_probability")
    st.session_state["trade_model_probability_input"] = float(prefill_prob) if prefill_prob is not None else 0.5
if "trade_market_price_entry_input" not in st.session_state:
    st.session_state["trade_market_price_entry_input"] = 0.5
if "trade_direction_input" not in st.session_state:
    st.session_state["trade_direction_input"] = "YES"
if "trade_contract_type_input" not in st.session_state:
    st.session_state["trade_contract_type_input"] = normalize_contract_type(
        st.session_state.get("latest_contract_type", FINISH_ABOVE),
        default=FINISH_ABOVE,
    )
if "trade_contract_direction_input" not in st.session_state:
    st.session_state["trade_contract_direction_input"] = normalize_contract_direction(
        st.session_state.get("latest_contract_direction", ABOVE_STRIKE),
        default=ABOVE_STRIKE,
    )
if "trade_bet_amount_input" not in st.session_state:
    st.session_state["trade_bet_amount_input"] = 0.0
if "trade_kelly_recommended_amount_input" not in st.session_state:
    latest_kelly = st.session_state.get("latest_kelly_recommendation") or {}
    st.session_state["trade_kelly_recommended_amount_input"] = float(latest_kelly.get("recommended_bet_dollars", 0.0) or 0.0)
if "trade_close_price_input" not in st.session_state:
    st.session_state["trade_close_price_input"] = ""
if "trade_profit_manual_input" not in st.session_state:
    st.session_state["trade_profit_manual_input"] = ""
if "trade_status_input" not in st.session_state:
    st.session_state["trade_status_input"] = "OPEN"
if "trade_notes_input" not in st.session_state:
    st.session_state["trade_notes_input"] = ""


# -----------------------------------------------------------------------------
# 4. CALCULATOR PAGE
# -----------------------------------------------------------------------------
def render_calculator_page() -> None:
    st.title("Probability Calculator")

    if not CALC_ENGINE_AVAILABLE:
        st.error(
            "Calculator engine is unavailable, but trade logging is still functional. "
            f"Import error: {CALC_ENGINE_ERROR}"
        )
        return

    def _parse_required_float(raw_value: str, label: str) -> Tuple[Optional[float], Optional[str]]:
        text = str(raw_value).strip()
        if not text:
            return None, f"{label} is required."
        try:
            return float(text), None
        except ValueError:
            return None, f"{label} must be numeric."

    with st.sidebar:
        st.header("⚙️ Configuration")

        symbol_raw = st.text_input(
            "Stock Symbol",
            key="w_calc_symbol",
        )
        symbol = symbol_raw.strip().upper()
        st.session_state["calc_symbol"] = symbol

        last_fetched_symbol = st.session_state.get("calc_last_fetched_symbol")
        if not symbol:
            st.session_state["calc_price_fetch_status"] = None
            st.session_state["calc_last_fetched_symbol"] = ""
        elif symbol != last_fetched_symbol:
            price, error = fetch_current_price_for_ticker(symbol)
            st.session_state["calc_last_fetched_symbol"] = symbol
            if error:
                st.session_state["calc_price_fetch_status"] = error
            else:
                st.session_state["calc_S0"] = float(price)
                st.session_state["w_calc_S0"] = float(price)
                st.session_state["calc_price_fetch_status"] = None

        st.caption("PRICE & TARGET")
        c1, c2 = st.columns(2)
        S0 = c1.number_input("Current ($)", value=float(st.session_state["calc_S0"]), step=0.10, key="w_calc_S0")
        target_text = c2.text_input(
            "Target ($)",
            value=str(st.session_state.get("w_calc_K_text", "")),
            key="w_calc_K_text",
            placeholder="e.g. 120.00",
        )
        K, k_error = _parse_required_float(target_text, "Target price")
        if K is not None:
            st.session_state["calc_K"] = float(K)
        st.session_state["calc_S0"] = float(S0)

        st.caption("TIMELINE")
        horizon_options = ["Calendar Days", "Market Open to Close (Hours)"]
        saved_horizon = st.session_state.get("calc_horizon_basis", horizon_options[0])
        horizon_index = horizon_options.index(saved_horizon) if saved_horizon in horizon_options else 0
        horizon_basis = st.selectbox("Horizon Basis", horizon_options, index=horizon_index, key="w_calc_horizon_basis")
        st.session_state["calc_horizon_basis"] = horizon_basis
        today = date.today()
        d1 = today
        st.date_input("Start Date", value=today, disabled=True)
        d2 = st.date_input("Expiry Date", value=st.session_state["calc_expiry_date"], key="w_calc_expiry_date")
        st.session_state["calc_start_date"] = d1
        st.session_state["calc_expiry_date"] = d2

        preview_t, _, _, _ = compute_time_horizon(d1, d2, horizon_basis)

        auto_risk_free = True
        st.session_state["app_settings"]["risk_free_auto_fetch"] = True

        app_settings = st.session_state["app_settings"]
        if bool(app_settings.get("risk_free_auto_fetch", True)) is not True:
            app_settings["risk_free_auto_fetch"] = True
            try:
                save_app_settings(app_settings)
            except OSError as exc:
                st.error(f"Failed to save app settings: {exc}")

        current_rf_pct = float(st.session_state.get("w_calc_rf_pct", st.session_state.get("calc_rf_pct", 4.0)))
        rf_result = None
        rf_pct = float(current_rf_pct)
        autofill_signature = f"{horizon_basis}|{d1.isoformat()}|{d2.isoformat()}|{int(bool(auto_risk_free))}"
        if preview_t is not None:
            try:
                rf_result = resolve_risk_free_rate(
                    t_years=float(preview_t),
                    auto_fetch=bool(auto_risk_free),
                    manual_rate_decimal=float(current_rf_pct) / 100.0,
                    cache_path=RISK_FREE_CACHE_FILE,
                    ttl_seconds=6 * 3600,
                )
                rf_pct = float(rf_result.rate_percent)
                st.session_state["latest_risk_free_rate_decimal"] = float(rf_result.rate_decimal)
                st.session_state["latest_risk_free_context"] = risk_free_result_to_dict(rf_result)
                if rf_result.warning:
                    st.warning("Could not fetch risk-free rate. Using manual input or last known value.")
                if bool(auto_risk_free) and st.session_state.get("calc_last_rf_autofill_signature") != autofill_signature:
                    st.session_state["calc_rf_pct"] = float(rf_pct)
                    st.session_state["w_calc_rf_pct"] = float(rf_pct)
                    st.session_state["calc_last_rf_autofill_signature"] = autofill_signature
            except (RiskFreeRateError, ValueError):
                st.warning("Could not fetch risk-free rate. Using manual input or last known value.")
                st.session_state["latest_risk_free_rate_decimal"] = float(current_rf_pct) / 100.0
                st.session_state["latest_risk_free_context"] = {
                    "rate_decimal": float(current_rf_pct) / 100.0,
                    "rate_percent": float(current_rf_pct),
                    "selected_symbol": "MANUAL",
                    "selected_label": "Manual fallback",
                    "selection_reason": "Using manual input due to risk-free fetch failure.",
                    "source": "manual_fallback",
                    "fetched_at": now_iso(),
                    "age_hours": 0.0,
                    "yields_percent": {},
                    "warning": "",
                }

        st.caption("MODEL PARAMETERS")
        mode_options = ["REAL_WORLD (CAPM)", "RISK_NEUTRAL"]
        saved_mode = st.session_state["calc_mode"]
        mode_index = mode_options.index(saved_mode) if saved_mode in mode_options else 0
        mode = st.selectbox("Drift Mode", mode_options, index=mode_index, key="w_calc_mode")
        st.session_state["calc_mode"] = mode

        beta_value: Optional[float] = None
        beta_error: Optional[str] = None
        if "REAL_WORLD" in mode:
            beta_text = st.text_input(
                "Beta",
                value=str(st.session_state.get("w_calc_beta_text", "")),
                key="w_calc_beta_text",
                placeholder="e.g. 1.20",
            )
            mkt_ret_pct = st.number_input(
                "Market Return (%)",
                value=float(st.session_state["calc_market_return_pct"]),
                step=0.1,
                key="w_calc_market_return_pct",
            )
            rf_pct = st.number_input(
                "Risk Free Rate (%)",
                min_value=0.0,
                value=float(st.session_state["calc_rf_pct"]),
                step=0.01,
                format="%.3f",
                key="w_calc_rf_pct",
            )
            st.session_state["calc_market_return_pct"] = float(mkt_ret_pct)
            beta_value, beta_error = _parse_required_float(beta_text, "Beta")
            if beta_value is not None:
                st.session_state["calc_beta"] = float(beta_value)

            if beta_value is not None:
                mu_pct = rf_pct + beta_value * (mkt_ret_pct - rf_pct)
                mu_input = mu_pct / 100.0
            else:
                mu_input = None
        else:
            rf_pct = st.number_input(
                "Risk Free Rate (%)",
                min_value=0.0,
                value=float(st.session_state["calc_rf_pct"]),
                step=0.01,
                format="%.3f",
                key="w_calc_rf_pct",
            )
            mu_input = 0.0

        st.session_state["calc_rf_pct"] = float(rf_pct)
        st.session_state["w_calc_manual_rf_pct"] = float(rf_pct)
        if float(app_settings.get("risk_free_manual_percent", 4.0)) != float(rf_pct):
            app_settings["risk_free_manual_percent"] = float(rf_pct)
            try:
                save_app_settings(app_settings)
            except OSError as exc:
                st.error(f"Failed to save app settings: {exc}")

        iv_text = st.text_input(
            "Implied Volatility (%)",
            value=str(st.session_state.get("w_calc_iv_pct_text", "")),
            key="w_calc_iv_pct_text",
            placeholder="e.g. 35.0",
        )
        iv_pct, iv_error = _parse_required_float(iv_text, "Implied volatility")
        if iv_pct is not None:
            st.session_state["calc_iv_pct"] = float(iv_pct)

        st.markdown("---")
        with st.expander("Simulation Settings", expanded=False):
            n_paths = st.slider(
                "Sim Paths",
                1000,
                100000,
                int(st.session_state["calc_n_paths"]),
                key="w_calc_n_paths",
            )
            steps_per_day = st.number_input(
                "Steps / Day",
                min_value=1,
                value=int(st.session_state["calc_steps_per_day"]),
                step=1,
                key="w_calc_steps_per_day",
            )
            seed = st.number_input(
                "Random Seed",
                min_value=0,
                max_value=2_147_483_647,
                value=int(st.session_state["calc_seed"]),
                step=1,
                key="w_calc_seed",
            )
        st.session_state["calc_n_paths"] = int(n_paths)
        st.session_state["calc_steps_per_day"] = int(steps_per_day)
        st.session_state["calc_seed"] = int(seed)

        st.markdown("---")
        with st.expander("Polymarket Contract Settings", expanded=False):
            contract_type_labels = list(CONTRACT_TYPE_LABEL_TO_VALUE.keys())
            contract_type_value_to_label = {value: key for key, value in CONTRACT_TYPE_LABEL_TO_VALUE.items()}
            current_contract_type = normalize_contract_type(
                st.session_state.get("contract_type", FINISH_ABOVE),
                default=FINISH_ABOVE,
            )
            contract_type_label = st.selectbox(
                "Polymarket Contract Type",
                contract_type_labels,
                index=contract_type_labels.index(contract_type_value_to_label[current_contract_type]),
                key="w_contract_type_label",
            )
            contract_type = CONTRACT_TYPE_LABEL_TO_VALUE[contract_type_label]
            st.session_state["contract_type"] = contract_type
            st.caption(
                "Close At or Above: price must be at or above the strike price at the exact moment of expiry."
            )
            st.caption(
                "Hit Strike: price only needs to reach the strike once at any point before expiry. Does not need to stay above."
            )

            direction_labels = list(CONTRACT_DIRECTION_LABEL_TO_VALUE.keys())
            direction_value_to_label = {value: key for key, value in CONTRACT_DIRECTION_LABEL_TO_VALUE.items()}
            current_contract_direction = normalize_contract_direction(
                st.session_state.get("contract_direction", ABOVE_STRIKE),
                default=ABOVE_STRIKE,
            )
            direction_label = st.selectbox(
                "Direction",
                direction_labels,
                index=direction_labels.index(direction_value_to_label[current_contract_direction]),
                key="w_contract_direction_label",
            )
            contract_direction = CONTRACT_DIRECTION_LABEL_TO_VALUE[direction_label]
            st.session_state["contract_direction"] = contract_direction

            if contract_type == TOUCH_ANYTIME:
                st.info(
                    "Touch/hit probabilities require more simulation accuracy than finish-above. "
                    "For best results use at least 24 steps per day and 50,000+ paths."
                )
                if int(steps_per_day) < 24:
                    st.warning(
                        "Steps per day is below 24. Touch probability may be underestimated. "
                        "Consider increasing steps per day for better accuracy."
                    )
                if int(n_paths) < 50000:
                    st.warning(
                        "Path count is below 50,000. Touch probability confidence interval may be wide. "
                        "Consider increasing paths."
                    )

        run_btn = st.button("Calculate", type="primary", width="stretch")

    st.subheader(f"{symbol} Scenario")

    horizon_basis = st.session_state.get("calc_horizon_basis", "Calendar Days")
    T, horizon_days, horizon_primary, horizon_error = compute_time_horizon(d1, d2, horizon_basis)
    if horizon_error or T is None or horizon_days is None or horizon_primary is None:
        st.error(f"⚠️ {horizon_error or 'Invalid time horizon.'}")
        return

    input_errors: List[str] = []
    if k_error:
        input_errors.append(k_error)
    if iv_error:
        input_errors.append(iv_error)
    if "REAL_WORLD" in mode and beta_error:
        input_errors.append(beta_error)

    rf = rf_pct / 100.0
    sigma = (iv_pct / 100.0) if iv_pct is not None else None
    calc_mode = "REAL_WORLD" if "REAL_WORLD" in mode else "RISK_NEUTRAL"
    sim_cfg = SimulationConfig(
        n_paths=int(n_paths),
        steps_per_day=int(steps_per_day),
        seed=int(seed),
        sample_paths=100,
    )

    drift_preview: Optional[float]
    if calc_mode == "REAL_WORLD":
        drift_preview = mu_input if mu_input is not None else None
    else:
        drift_preview = rf

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Time Horizon", horizon_primary, f"{T:.4f} Years")
    if K is not None and S0 > 0:
        m2_delta_pct = f"{(K / S0 - 1.0) * 100:.2f}%"
        m2.metric("Distance to Target", f"${K - S0:.2f}", m2_delta_pct)
    else:
        m2.metric("Distance to Target", "n/a", "Target required")
    if drift_preview is not None:
        m3.metric("Annualized Drift", f"{drift_preview:.2%}", calc_mode)
    else:
        m3.metric("Annualized Drift", "n/a", calc_mode)
    if iv_pct is not None:
        m4.metric("Implied Volatility", f"{iv_pct:.1f}%", "Input")
    else:
        m4.metric("Implied Volatility", "n/a", "Required")
    if T * 365.25 <= 1.0:
        st.caption(
            "For contracts expiring today the risk-free rate has negligible impact on probability. "
            "A change of 1% in rate changes probability by less than 0.01% for sub-24h contracts."
        )

    st.markdown("---")

    if not run_btn:
        st.info("👈 Enter your parameters in the sidebar and run a simulation.")
        return

    if input_errors:
        st.error(f"⚠️ {' '.join(input_errors)}")
        return

    params = MarketInputs(
        S0=S0,
        K=float(K),
        T=T,
        r=rf,
        mu=float(mu_input),
        sigma=float(sigma),
        mode=calc_mode,
    )

    try:
        validate_inputs(params, sim_cfg)
    except ValueError as exc:
        st.error(f"⚠️ Invalid configuration: {exc}")
        return

    an_res_above = analytical_gbm(params)
    sim_res_above = simulate_gbm(params, sim_cfg, use_bridge=True)

    directional_finish_prob, directional_finish_sim = select_directional_finish(
        an_res_above,
        sim_res_above,
        contract_direction,
    )

    if contract_direction == BELOW_STRIKE:
        mirrored_params = mirrored_inputs_for_below_touch(params)
        mirrored_analytical = analytical_gbm(mirrored_params)
        mirrored_simulation = simulate_gbm(mirrored_params, sim_cfg, use_bridge=True)
        directional_touch_prob, directional_touch_sim = select_directional_touch(
            an_res_above,
            sim_res_above,
            contract_direction,
            analytical_touch_below=mirrored_analytical.touch_anytime,
            simulation_touch_below=mirrored_simulation.touch,
        )
    else:
        directional_touch_prob, directional_touch_sim = select_directional_touch(
            an_res_above,
            sim_res_above,
            contract_direction,
        )

    primary_prob = float(
        select_primary_probability(
            contract_type,
            directional_finish_prob,
            directional_touch_prob,
        )
    )
    primary_sim = select_primary_estimate(
        contract_type,
        directional_finish_sim,
        directional_touch_sim,
    )

    reference_contract_type = TOUCH_ANYTIME if contract_type == FINISH_ABOVE else FINISH_ABOVE
    reference_prob = float(
        select_primary_probability(
            reference_contract_type,
            directional_finish_prob,
            directional_touch_prob,
        )
    )
    reference_sim = select_primary_estimate(
        reference_contract_type,
        directional_finish_sim,
        directional_touch_sim,
    )

    event_label = probability_event_label(contract_direction)
    primary_contract_label = (
        f"Finish at Expiry ({event_label})"
        if contract_type == FINISH_ABOVE
        else f"Touch Anytime ({event_label})"
    )
    reference_contract_label = (
        f"Touch Anytime ({event_label})"
        if contract_type == FINISH_ABOVE
        else f"Finish at Expiry ({event_label})"
    )

    confidence: ConfidenceScore = compute_confidence(
        params,
        an_res_above,
        sim_res_above,
        primary_probability=primary_prob,
        primary_simulation_estimate=primary_sim,
    )

    session_probability_payload = build_session_probability_payload(
        contract_type,
        contract_direction,
        directional_finish_prob,
        directional_touch_prob,
    )
    st.session_state["latest_model_probability"] = float(session_probability_payload["latest_model_probability"])
    st.session_state["latest_model_probability_source"] = str(session_probability_payload["latest_model_probability_source"])
    st.session_state["latest_contract_type"] = str(session_probability_payload["latest_contract_type"])
    st.session_state["latest_contract_direction"] = str(session_probability_payload["latest_contract_direction"])
    st.session_state["kelly_prefill_probability"] = float(session_probability_payload["kelly_prefill_probability"])
    st.session_state["latest_confidence_score"] = int(confidence.total_score)
    st.session_state["latest_confidence_payload"] = asdict(confidence)
    st.session_state["contract_type"] = contract_type
    st.session_state["contract_direction"] = contract_direction

    def prob_color(p: float) -> str:
        if p > 0.50:
            return "#16a34a"
        if p > 0.15:
            return "#d97706"
        return "#dc2626"

    def _render_probability_card(
        label_text: str,
        contract_label_text: str,
        analytical_probability: float,
        sim_probability,
        border_color: str,
        background_color: str,
        value_size_px: int,
        card_padding_px: int,
        fixed_height_px: int,
    ) -> None:
        st.markdown(
            f"""
            <div style="background-color: {background_color}; padding: {card_padding_px}px; border-radius: 10px; border: 2px solid {border_color}; text-align: center; box-shadow: 0 2px 4px rgba(0, 0, 0, 0.08); height: {fixed_height_px}px; display: flex; flex-direction: column; justify-content: center;">
                <h3 style="color: #374151; margin:0; font-size: 16px;">{label_text}</h3>
                <p style="color: #4B5563; margin:4px 0 8px; font-size: 13px;">{contract_label_text}</p>
                <h1 style="color: {prob_color(sim_probability.value)}; font-size: {value_size_px}px; margin: 8px 0;">{sim_probability.value:.2%}</h1>
                <p style="color: #374151; margin:0; font-size: 14px;">Analytical: {analytical_probability:.2%}</p>
                <p style="color: #4B5563; margin:4px 0 0; font-size: 12px;">95% CI: [{sim_probability.ci_low:.2%}, {sim_probability.ci_high:.2%}]</p>
                <p style="color: #6B7280; margin:2px 0 0; font-size: 12px;">SE: {sim_probability.std_error:.4%}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_primary, col_secondary = st.columns([1.45, 1.0])
    with col_primary:
        _render_probability_card(
            label_text="Primary Probability (matched to contract)",
            contract_label_text=primary_contract_label,
            analytical_probability=primary_prob,
            sim_probability=primary_sim,
            border_color="#16A34A",
            background_color="#ECFDF5",
            value_size_px=52,
            card_padding_px=22,
            fixed_height_px=300,
        )
    with col_secondary:
        _render_probability_card(
            label_text="Reference Only (other contract type)",
            contract_label_text=reference_contract_label,
            analytical_probability=reference_prob,
            sim_probability=reference_sim,
            border_color="#9CA3AF",
            background_color="#F3F4F6",
            value_size_px=36,
            card_padding_px=16,
            fixed_height_px=300,
        )

    st.subheader("Prediction Confidence")
    conf_cols = st.columns(5)
    overall_text = f"{confidence.total_score}/100"
    confidence_items = [
        ("Overall", overall_text, confidence.total_score),
        ("Time", str(confidence.time_score), confidence.time_score),
        ("Distance", str(confidence.distance_score), confidence.distance_score),
        ("Simulation", str(confidence.simulation_score), confidence.simulation_score),
        ("Model", str(confidence.model_score), confidence.model_score),
    ]
    for col, (label_text, value_text, score_val) in zip(conf_cols, confidence_items):
        header_color = _confidence_band_color(int(score_val))
        col.markdown(
            (
                "<div style='background:#F9FAFB;border:1px solid #E5E7EB;border-radius:10px;padding:10px;"
                "text-align:center;'>"
                f"<div style='font-size:13px;font-weight:700;color:{header_color};'>{label_text}</div>"
                f"<div style='font-size:24px;font-weight:700;color:#111827;'>{value_text}</div>"
                "</div>"
            ),
            unsafe_allow_html=True,
        )

    progress_color_map = {
        "green": "#16A34A",
        "yellow": "#CA8A04",
        "orange": "#EA580C",
        "red": "#DC2626",
    }
    progress_color = progress_color_map.get(confidence.color, "#16A34A")
    st.markdown(
        f"""
        <style>
            div[data-testid="stProgress"] div[role="progressbar"] > div {{
                background-color: {progress_color};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.progress(float(confidence.total_score) / 100.0)

    for explanation in confidence.explanations:
        st.markdown(f"- {explanation}")
    for warning_text in confidence.warnings:
        st.warning(warning_text)

    finish_diff = abs(directional_finish_sim.value - directional_finish_prob)
    finish_threshold = max(2.0 * directional_finish_sim.std_error, 0.02)
    if finish_diff > finish_threshold:
        st.warning(
            f"Finish probability discrepancy is large ({finish_diff:.2%} > threshold {finish_threshold:.2%})."
        )

    touch_diff = abs(directional_touch_sim.value - directional_touch_prob)
    touch_threshold = max(2.0 * directional_touch_sim.std_error, 0.02)
    if touch_diff > touch_threshold:
        st.warning(
            f"Touch probability discrepancy is large ({touch_diff:.2%} > threshold {touch_threshold:.2%})."
        )

    an_res = an_res_above
    sim_res = sim_res_above

    st.write("")
    st.subheader("📌 Diagnostics")
    d1_col, d2_col, d3_col, d4_col = st.columns(4)
    d1_col.metric("Seed", f"{sim_res.diagnostics['seed']}")
    d2_col.metric("Paths", f"{sim_res.diagnostics['n_paths']:,}")
    d3_col.metric("Total Steps", f"{sim_res.diagnostics['total_steps']:,}")
    d4_col.metric("Bridge Adjustment", f"{sim_res.diagnostics['touch_bias_adjustment']:.2%}")

    st.caption(
        "CI widths: finish "
        f"{sim_res.diagnostics['finish_ci_width']:.2%}, touch {sim_res.diagnostics['touch_ci_width']:.2%}."
    )
    st.caption(
        "Naive discrete-touch estimate: "
        f"{sim_res.diagnostics['touch_discrete']:.2%}; bridge-corrected estimate: {sim_res.touch.value:.2%}."
    )

    st.subheader("📉 Simulation Visualizer")
    if sim_res.plot_paths is None:
        st.info("No plot paths generated for this run.")
        return

    x_axis = np.linspace(0, horizon_days, sim_res.plot_paths.shape[0])
    fig = go.Figure()
    touched = sim_res.plot_touch_hits

    for i in range(sim_res.plot_paths.shape[1]):
        if contract_direction == BELOW_STRIKE:
            hit = bool(np.min(sim_res.plot_paths[:, i]) <= K)
        else:
            hit = bool(touched[i]) if touched is not None else bool(np.max(sim_res.plot_paths[:, i]) >= K)
        color = "rgba(22, 163, 74, 0.5)" if hit else "rgba(107, 114, 128, 0.1)"
        width = 1.5 if hit else 1

        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=sim_res.plot_paths[:, i],
                mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="skip",
            )
        )

    fig.add_hline(
        y=K,
        line_color="#DC2626",
        line_width=2,
        line_dash="dash",
        annotation_text=f"Target ${K}",
        annotation_position="top right",
    )
    fig.add_hline(
        y=S0,
        line_color="#2563EB",
        line_width=2,
        annotation_text=f"Start ${S0}",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title=(
            "Projected Paths (Green = Below-Strike Hit / Grey = Miss)"
            if contract_direction == BELOW_STRIKE
            else "Projected Paths (Green = Bridge-Adjusted Hit / Grey = Miss)"
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#111827"),
        xaxis=dict(title="Days", gridcolor="#E5E7EB"),
        yaxis=dict(title="Price ($)", gridcolor="#E5E7EB"),
        showlegend=False,
        height=500,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, width="stretch")


# -----------------------------------------------------------------------------
# 5. KELLY PAGE
# -----------------------------------------------------------------------------
def _render_kelly_recommendation_panel(kelly_recommendation) -> None:
    color_map = {"green": "#DCFCE7", "yellow": "#FEF9C3", "red": "#FEE2E2"}
    text_color_map = {"green": "#166534", "yellow": "#92400E", "red": "#991B1B"}
    card_bg = color_map.get(kelly_recommendation.risk_level_color, "#F3F4F6")
    card_fg = text_color_map.get(kelly_recommendation.risk_level_color, "#111827")

    st.markdown(
        f"""
        <div style="background-color:{card_bg}; border:1px solid #E5E7EB; border-radius:10px; padding:12px;">
            <div style="font-size:13px; color:#6B7280; margin-bottom:6px;">Kelly Recommendation</div>
            <div style="font-size:24px; font-weight:700; color:{card_fg}; margin-bottom:6px;">{kelly_recommendation.recommended_direction}</div>
            <div style="font-size:14px; color:#111827;">Recommended Bet: ${kelly_recommendation.recommended_bet_dollars:,.2f}</div>
            <div style="font-size:13px; color:#374151;">Edge: {kelly_recommendation.edge_percentage:.2%} | EV/$: {kelly_recommendation.expected_value_per_dollar:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kelly_page() -> None:
    st.title("🧮 Kelly Sizing")

    latest_model_probability = st.session_state.get("latest_model_probability")
    latest_confidence_score = _optional_float_safe(st.session_state.get("latest_confidence_score"))
    if latest_model_probability is not None:
        st.session_state["kelly_prefill_probability"] = float(latest_model_probability)

    settings_error = st.session_state.get("app_settings_error")
    if settings_error:
        st.warning(settings_error)

    permanent_bankroll = float(st.session_state["app_settings"].get("permanent_bankroll", 1000.0))
    permanent_kelly_fraction = float(st.session_state["app_settings"].get("permanent_kelly_fraction", 0.5))
    if "kelly_your_probability_pct" not in st.session_state:
        st.session_state["kelly_your_probability_pct"] = float(
            st.session_state.get("kelly_prefill_probability", 0.5)
        ) * 100.0
    if "kelly_market_probability_pct" not in st.session_state:
        st.session_state["kelly_market_probability_pct"] = 50.0
    if "kelly_bankroll" not in st.session_state:
        st.session_state["kelly_bankroll"] = permanent_bankroll
    if "kelly_fraction_input" not in st.session_state:
        st.session_state["kelly_fraction_input"] = permanent_kelly_fraction
    if "settings_permanent_bankroll_input" not in st.session_state:
        st.session_state["settings_permanent_bankroll_input"] = permanent_bankroll
    if "settings_permanent_kelly_fraction_input" not in st.session_state:
        st.session_state["settings_permanent_kelly_fraction_input"] = permanent_kelly_fraction

    if latest_model_probability is not None:
        st.caption(f"Latest model probability available: {float(latest_model_probability) * 100:.2f}%")
    if latest_confidence_score is not None:
        st.caption(f"Latest confidence score available: {int(latest_confidence_score)}/100")
        if latest_confidence_score < 25:
            st.error("Very low confidence. Strongly recommend skipping this trade.")
        elif latest_confidence_score < 50:
            st.warning("Low confidence prediction. Kelly recommendation may be unreliable. Consider reducing bet size or skipping.")

    with st.expander("Settings", expanded=False):
        st.number_input(
            "Permanent bankroll default ($)",
            min_value=0.01,
            step=100.0,
            format="%.2f",
            key="settings_permanent_bankroll_input",
        )
        st.slider(
            "Permanent Kelly fraction default",
            min_value=0.1,
            max_value=1.0,
            step=0.1,
            key="settings_permanent_kelly_fraction_input",
        )

        if st.button("Save Kelly Settings"):
            new_permanent_bankroll = float(st.session_state["settings_permanent_bankroll_input"])
            new_permanent_kelly_fraction = float(st.session_state["settings_permanent_kelly_fraction_input"])
            st.session_state["app_settings"]["permanent_bankroll"] = new_permanent_bankroll
            st.session_state["app_settings"]["permanent_kelly_fraction"] = new_permanent_kelly_fraction
            try:
                save_app_settings(st.session_state["app_settings"])
            except OSError as exc:
                st.error(f"Failed to save app settings: {exc}")
            else:
                st.session_state["kelly_bankroll"] = new_permanent_bankroll
                st.session_state["kelly_fraction_input"] = new_permanent_kelly_fraction

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        your_probability_pct = st.number_input(
            "Your probability (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.1,
            format="%.2f",
            key="kelly_your_probability_pct",
        )
        market_probability_pct = st.number_input(
            "Polymarket probability (%)",
            min_value=0.01,
            max_value=99.99,
            step=0.1,
            format="%.2f",
            key="kelly_market_probability_pct",
        )
    with col_in2:
        bankroll = st.number_input(
            "Bankroll ($)",
            min_value=0.01,
            step=100.0,
            format="%.2f",
            key="kelly_bankroll",
        )
        kelly_fraction = st.slider(
            "Kelly fraction",
            min_value=0.1,
            max_value=1.0,
            step=0.1,
            key="kelly_fraction_input",
        )
        auto_adjust_confidence = st.checkbox("Auto-adjust Kelly by confidence", value=False)

    try:
        your_probability = float(your_probability_pct) / 100.0
        market_probability = float(market_probability_pct) / 100.0
        effective_kelly_fraction = float(kelly_fraction)
        raw_adjusted_fraction: Optional[float] = None
        if auto_adjust_confidence and latest_confidence_score is not None:
            raw_adjusted_fraction = effective_kelly_fraction * (float(latest_confidence_score) / 100.0)
            effective_kelly_fraction = max(0.1, raw_adjusted_fraction)

        kelly_inputs = KellyInputs(
            your_probability=your_probability,
            market_probability=market_probability,
            bankroll=float(bankroll),
            kelly_fraction=float(effective_kelly_fraction),
        )
        kelly_recommendation = compute_kelly_recommendation(kelly_inputs)
    except ValueError as exc:
        st.error(f"Kelly input error: {exc}")
        st.session_state["latest_kelly_recommendation"] = None
    else:
        st.session_state["latest_kelly_recommendation"] = asdict(kelly_recommendation)
        st.session_state["latest_kelly_source"] = "sidebar_manual_or_model_prefill"
        if auto_adjust_confidence and latest_confidence_score is not None and raw_adjusted_fraction is not None:
            st.info(
                "Kelly fraction adjusted from "
                f"{float(kelly_fraction):.2f} to {effective_kelly_fraction:.2f} "
                f"based on confidence score of {int(latest_confidence_score)}/100."
            )
            if raw_adjusted_fraction < 0.1:
                st.caption(
                    f"Raw adjusted Kelly fraction was {raw_adjusted_fraction:.2f}; minimum 0.10 floor applied."
                )
        _render_kelly_recommendation_panel(kelly_recommendation)


# -----------------------------------------------------------------------------
# 6. TRADE DASHBOARD PAGE
# -----------------------------------------------------------------------------
def render_trade_dashboard_page() -> None:
    st.title("🧾 Trade Dashboard")

    load_error = st.session_state.get("trades_load_error")
    if load_error:
        st.error(load_error)
        if st.button("Initialize empty trade log", type="primary"):
            st.session_state["trades"] = []
            st.session_state["trades_load_error"] = None
            try:
                save_trades([])
            except OSError as exc:
                st.error(f"Failed to initialize empty log: {exc}")
                return
            st.rerun()
        return

    trades: List[Dict[str, Any]] = list(st.session_state.get("trades", []))

    latest_prob = st.session_state.get("latest_model_probability")
    latest_confidence_payload = st.session_state.get("latest_confidence_payload") or {}
    latest_confidence_score = _optional_float_safe(st.session_state.get("latest_confidence_score"))
    model_prob_default = 0.5 if latest_prob is None else float(latest_prob)
    latest_kelly = st.session_state.get("latest_kelly_recommendation") or {}
    recommended_direction = str(latest_kelly.get("recommended_direction", "YES")).upper()
    if recommended_direction not in TRADE_DIRECTIONS:
        recommended_direction = "YES"
    kelly_amount_default = float(latest_kelly.get("recommended_bet_dollars", 0.0) or 0.0)
    latest_rf_context = st.session_state.get("latest_risk_free_context") or {}
    latest_rf_rate_decimal = _optional_float_safe(latest_rf_context.get("rate_decimal"))
    latest_rf_source = str(latest_rf_context.get("source", ""))
    latest_rf_label = str(latest_rf_context.get("selected_label", ""))
    latest_rf_fetched_at = str(latest_rf_context.get("fetched_at", ""))
    latest_contract_type = normalize_contract_type(
        st.session_state.get("latest_contract_type", FINISH_ABOVE),
        default=FINISH_ABOVE,
    )
    latest_contract_direction = normalize_contract_direction(
        st.session_state.get("latest_contract_direction", ABOVE_STRIKE),
        default=ABOVE_STRIKE,
    )
    prefill_pending = bool(st.session_state.get("trade_prefill_pending", False))
    if st.session_state.get("trade_direction_input") not in TRADE_DIRECTIONS:
        st.session_state["trade_direction_input"] = recommended_direction
    if st.session_state.get("trade_status_input") not in TRADE_STATUSES:
        st.session_state["trade_status_input"] = "OPEN"
    st.session_state["trade_contract_type_input"] = normalize_contract_type(
        st.session_state.get("trade_contract_type_input", latest_contract_type),
        default=latest_contract_type,
    )
    st.session_state["trade_contract_direction_input"] = normalize_contract_direction(
        st.session_state.get("trade_contract_direction_input", latest_contract_direction),
        default=latest_contract_direction,
    )

    with st.expander("Log Trade", expanded=prefill_pending):
        with st.form("log_trade_form"):
            c1, c2 = st.columns(2)
            date_placed = c1.date_input(
                "Date placed",
                value=st.session_state.get("trade_date_placed", date.today()),
                key="trade_date_placed",
            )
            asset = c2.text_input(
                "Asset name/ticker",
                value=str(st.session_state.get("trade_asset_input", "")),
                key="trade_asset_input",
            )

            contract = st.text_input(
                "Polymarket contract name or URL",
                value=str(st.session_state.get("trade_contract_input", "")),
                key="trade_contract_input",
            )

            c3, c4 = st.columns(2)
            strike_price = c3.number_input(
                "Strike price",
                value=float(st.session_state.get("trade_strike_price_input", 0.0)),
                step=0.01,
                key="trade_strike_price_input",
            )
            expiry_date = c4.date_input(
                "Expiry date",
                value=st.session_state.get("trade_expiry_date", date.today()),
                key="trade_expiry_date",
            )

            c_contract1, c_contract2 = st.columns(2)
            contract_type_input = c_contract1.selectbox(
                "Contract type",
                CONTRACT_TYPE_VALUES,
                index=CONTRACT_TYPE_VALUES.index(
                    normalize_contract_type(
                        st.session_state.get("trade_contract_type_input", latest_contract_type),
                        default=latest_contract_type,
                    )
                ),
                key="trade_contract_type_input",
            )
            contract_direction_input = c_contract2.selectbox(
                "Contract direction",
                CONTRACT_DIRECTION_VALUES,
                index=CONTRACT_DIRECTION_VALUES.index(
                    normalize_contract_direction(
                        st.session_state.get("trade_contract_direction_input", latest_contract_direction),
                        default=latest_contract_direction,
                    )
                ),
                key="trade_contract_direction_input",
            )

            c5, c6 = st.columns(2)
            model_probability = c5.number_input(
                "Model probability",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.get("trade_model_probability_input", model_prob_default)),
                step=0.01,
                format="%.4f",
                key="trade_model_probability_input",
            )
            market_price_entry = c6.number_input(
                "Polymarket price at entry",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.get("trade_market_price_entry_input", 0.50)),
                step=0.01,
                format="%.4f",
                key="trade_market_price_entry_input",
            )

            c7, c8, c9 = st.columns(3)
            direction = c7.selectbox(
                "Bet direction",
                TRADE_DIRECTIONS,
                index=TRADE_DIRECTIONS.index(str(st.session_state.get("trade_direction_input", "YES"))),
                key="trade_direction_input",
            )
            bet_amount = c8.number_input(
                "Bet amount ($)",
                min_value=0.0,
                value=float(st.session_state.get("trade_bet_amount_input", 0.0)),
                step=1.0,
                key="trade_bet_amount_input",
            )
            kelly_amount = c9.number_input(
                "Kelly recommended amount ($)",
                min_value=0.0,
                value=float(st.session_state.get("trade_kelly_recommended_amount_input", kelly_amount_default)),
                step=1.0,
                key="trade_kelly_recommended_amount_input",
            )

            c10, c11 = st.columns(2)
            close_price_input = c10.text_input(
                "Close price (optional)",
                value=str(st.session_state.get("trade_close_price_input", "")),
                key="trade_close_price_input",
            )
            manual_profit_input = c11.text_input(
                "Profit ($) manual input (optional)",
                value=str(st.session_state.get("trade_profit_manual_input", "")),
                key="trade_profit_manual_input",
            )

            if latest_rf_rate_decimal is not None:
                st.caption(
                    f"Risk-free snapshot for this trade: {latest_rf_rate_decimal * 100.0:.2f}% "
                    f"({latest_rf_label or latest_rf_source})."
                )

            status = st.selectbox(
                "Status",
                TRADE_STATUSES,
                index=TRADE_STATUSES.index(str(st.session_state.get("trade_status_input", "OPEN"))),
                key="trade_status_input",
            )
            notes = st.text_area(
                "Notes",
                value=str(st.session_state.get("trade_notes_input", "")),
                key="trade_notes_input",
            )

            submit_trade = st.form_submit_button("Save Trade", type="primary")

        if submit_trade:
            trade = {
                "id": new_trade_id(),
                "date_placed": date_placed.isoformat(),
                "asset": asset.strip(),
                "contract": contract.strip(),
                "contract_type": normalize_contract_type(contract_type_input, default=FINISH_ABOVE),
                "contract_direction": normalize_contract_direction(contract_direction_input, default=ABOVE_STRIKE),
                "strike_price": float(strike_price),
                "expiry_date": expiry_date.isoformat(),
                "model_probability": float(model_probability),
                "market_price_entry": float(market_price_entry),
                "direction": str(direction).upper(),
                "bet_amount": float(bet_amount),
                "kelly_recommended_amount": float(kelly_amount),
                "risk_free_rate_used": latest_rf_rate_decimal,
                "risk_free_source": latest_rf_source,
                "risk_free_label": latest_rf_label,
                "risk_free_fetched_at": latest_rf_fetched_at,
                "status": str(status).upper(),
                "close_price": close_price_input,
                "profit_manual_input": manual_profit_input,
                "confidence_score": int(latest_confidence_score) if latest_confidence_score is not None else None,
                "confidence_label": str(latest_confidence_payload.get("label", "N/A")),
                "confidence_breakdown": {
                    "time_score": int(latest_confidence_payload.get("time_score", 0)),
                    "distance_score": int(latest_confidence_payload.get("distance_score", 0)),
                    "simulation_score": int(latest_confidence_payload.get("simulation_score", 0)),
                    "model_score": int(latest_confidence_payload.get("model_score", 0)),
                }
                if latest_confidence_payload
                else {},
                "confidence_warnings": list(latest_confidence_payload.get("warnings", []))
                if latest_confidence_payload
                else [],
                "notes": notes.strip(),
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "resolved_at": None,
            }

            try:
                validate_trade_input(trade)
                trade = recompute_derived_fields(trade)
            except ValueError as exc:
                st.error(f"Invalid trade input: {exc}")
            else:
                trades.append(trade)
                st.success("Trade logged successfully.")
                persist_trades_and_rerun(trades)
    if prefill_pending:
        st.session_state["trade_prefill_pending"] = False

    metrics = compute_summary_metrics(trades)
    r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)
    r1c1.metric("Total Trades", f"{metrics['total']}")
    r1c2.metric("Open", f"{metrics['open']}")
    r1c3.metric("Closed", f"{metrics['closed']}")
    r1c4.metric("Win Rate", f"{metrics['win_rate']:.2%}")
    r1c5.metric("Total PnL", f"${metrics['total_pnl']:.2f}")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Best Trade", f"${metrics['best_pnl']:.2f}", metrics["best_label"])
    r2c2.metric("Worst Trade", f"${metrics['worst_pnl']:.2f}", metrics["worst_label"])
    r2c3.metric("Average Edge", f"{metrics['avg_edge']:.2%}")
    r2c4.metric("Current Drawdown", f"${metrics['current_drawdown']:.2f}")

    risk_free_alerts = find_significant_risk_free_changes(trades, threshold_decimal=0.0025)
    for alert in risk_free_alerts[:3]:
        st.warning(alert)

    st.markdown("---")

    df = build_trades_dataframe(trades)
    if df.empty:
        st.info("No trades logged yet.")
        return

    st.subheader("Confidence Filters")
    min_confidence = st.slider("Show only trades with confidence >= X", 0, 100, 0)
    include_without_confidence = st.checkbox("Include trades without confidence data", value=True)
    selected_contract_types = st.multiselect(
        "Contract Type",
        TRADE_CONTRACT_TYPE_OPTIONS,
        default=TRADE_CONTRACT_TYPE_OPTIONS,
    )

    conf_scores = pd.to_numeric(df.get("confidence_score"), errors="coerce")
    if include_without_confidence:
        filtered_mask = conf_scores.isna() | (conf_scores >= float(min_confidence))
    else:
        filtered_mask = conf_scores.notna() & (conf_scores >= float(min_confidence))
    contract_type_mask = df["contract_type"].isin(selected_contract_types or TRADE_CONTRACT_TYPE_OPTIONS)
    filtered_df = df[filtered_mask & contract_type_mask].copy()

    view_columns = [
        "date_placed",
        "asset",
        "contract",
        "contract_type",
        "contract_direction",
        "strike_price",
        "expiry_date",
        "model_probability",
        "market_price_entry",
        "direction",
        "bet_amount",
        "kelly_recommended_amount",
        "risk_free_rate_used",
        "risk_free_source",
        "risk_free_label",
        "risk_free_fetched_at",
        "status",
        "confidence_score",
        "confidence_label",
        "close_price",
        "profit_manual_input",
        "edge_entry",
        "pnl_realized",
        "notes",
        "id",
    ]
    view_df = filtered_df[view_columns].copy()
    view_df = view_df.rename(columns={"confidence_score": "Confidence", "confidence_label": "Confidence Label"})

    st.subheader("All Trades")
    st.dataframe(
        view_df.style.apply(row_status_style, axis=1).applymap(_confidence_cell_style, subset=["Confidence"]),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Update Status / Notes / Close")
    editor_columns = [
        "id",
        "date_placed",
        "asset",
        "status",
        "close_price",
        "profit_manual_input",
        "notes",
        "pnl_realized",
    ]
    editor_df = filtered_df[editor_columns].copy()

    edited_df = st.data_editor(
        editor_df,
        width="stretch",
        hide_index=True,
        num_rows="fixed",
        key="trade_editor",
        column_config={
            "status": st.column_config.SelectboxColumn("status", options=TRADE_STATUSES, required=True),
            "close_price": st.column_config.NumberColumn("close_price", format="%.4f"),
            "profit_manual_input": st.column_config.NumberColumn("profit_manual_input", format="%.2f"),
            "notes": st.column_config.TextColumn("notes"),
            "pnl_realized": st.column_config.NumberColumn("pnl_realized", disabled=True, format="%.2f"),
        },
        disabled=[c for c in editor_columns if c not in {"status", "notes", "close_price", "profit_manual_input"}],
    )

    if st.button("Apply Trade Updates", type="primary"):
        trades_by_id = {t["id"]: t for t in trades}
        changed = False

        for row in edited_df.to_dict("records"):
            trade_id = str(row.get("id", ""))
            if trade_id not in trades_by_id:
                continue

            trade = trades_by_id[trade_id]
            new_status = str(row.get("status", trade["status"]))
            new_status = new_status.upper()
            if new_status not in TRADE_STATUSES:
                continue
            new_notes = str(row.get("notes", trade.get("notes", "")))
            try:
                new_close_price = _optional_float(row.get("close_price", trade.get("close_price")))
            except (TypeError, ValueError):
                st.error(f"Invalid close price for trade {trade_id[:8]}.")
                continue
            try:
                new_manual_profit = _optional_float(
                    row.get("profit_manual_input", trade.get("profit_manual_input"))
                )
            except (TypeError, ValueError):
                st.error(f"Invalid manual profit for trade {trade_id[:8]}.")
                continue

            status_changed = trade["status"] != new_status
            notes_changed = str(trade.get("notes", "")) != new_notes
            close_changed = _optional_float_safe(trade.get("close_price")) != new_close_price
            manual_profit_changed = (
                _optional_float_safe(trade.get("profit_manual_input")) != new_manual_profit
            )
            if not status_changed and not notes_changed and not close_changed and not manual_profit_changed:
                continue

            trade["status"] = new_status
            trade["notes"] = new_notes
            trade["close_price"] = new_close_price
            trade["profit_manual_input"] = new_manual_profit
            if status_changed and new_status == "OPEN":
                trade["resolved_at"] = None
            elif status_changed and new_status in CLOSED_STATUSES and not trade.get("resolved_at"):
                trade["resolved_at"] = now_iso()

            try:
                validate_trade_input(trade)
                recompute_derived_fields(trade)
            except ValueError as exc:
                st.error(f"Failed to recompute trade {trade_id[:8]}: {exc}")
                continue
            changed = True

        if changed:
            persist_trades_and_rerun(list(trades_by_id.values()))
        else:
            st.info("No changes detected.")

    st.subheader("Delete Trades")
    delete_labels = [
        f"{row['date_placed']} | {row['asset']} | {str(row['id'])[:8]}" for row in view_df.to_dict("records")
    ]
    label_to_id = {
        f"{row['date_placed']} | {row['asset']} | {str(row['id'])[:8]}": str(row["id"])
        for row in view_df.to_dict("records")
    }
    selected_labels = st.multiselect("Select trades to delete", options=delete_labels)

    if st.button("Delete Selected Trades"):
        if not selected_labels:
            st.warning("No trades selected.")
        else:
            delete_ids = {label_to_id[label] for label in selected_labels}
            kept = [t for t in trades if t["id"] not in delete_ids]
            persist_trades_and_rerun(kept)

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export to CSV",
        data=csv_data,
        file_name="trades_export.csv",
        mime="text/csv",
    )

    resolved_with_conf = df[
        (df["status"].isin(["WON", "LOST"])) & pd.to_numeric(df["confidence_score"], errors="coerce").notna()
    ].copy()
    st.subheader("Confidence vs Performance")
    if resolved_with_conf.empty:
        st.info("No resolved trades with confidence data yet.")
    else:
        resolved_with_conf["confidence_score"] = pd.to_numeric(resolved_with_conf["confidence_score"], errors="coerce")
        bucket_labels = ["0-24", "25-49", "50-74", "75-100"]
        resolved_with_conf["confidence_bucket"] = pd.cut(
            resolved_with_conf["confidence_score"],
            bins=[-0.1, 24, 49, 74, 100],
            labels=bucket_labels,
            include_lowest=True,
        )
        bucket_summary = (
            resolved_with_conf.groupby("confidence_bucket", observed=False)
            .apply(
                lambda g: pd.Series(
                    {
                        "Trades": int(len(g)),
                        "Win Rate": float((g["status"] == "WON").sum() / len(g)) if len(g) else 0.0,
                        "Avg PnL": float(pd.to_numeric(g["pnl_realized"], errors="coerce").fillna(0.0).mean())
                        if len(g)
                        else 0.0,
                    }
                )
            )
            .reset_index()
            .rename(columns={"confidence_bucket": "Bucket"})
        )
        st.dataframe(
            bucket_summary.style.format({"Win Rate": "{:.2%}", "Avg PnL": "${:.2f}"}),
            width="stretch",
            hide_index=True,
        )


# -----------------------------------------------------------------------------
# 7. MARKET SCANNER PAGE
# -----------------------------------------------------------------------------
def render_market_scanner_page() -> None:
    st.title("Market Scanner")

    if not POLYMARKET_AVAILABLE:
        st.error(f"Polymarket scanner is unavailable: {POLYMARKET_ERROR}")
        if st.button("Retry API"):
            st.session_state["scanner_refresh_nonce"] += 1
            st.rerun()
        return

    st.subheader("Filters")
    c1, c2, c3 = st.columns(3)

    preset_names = list(FILTER_PRESETS.keys()) if isinstance(FILTER_PRESETS, dict) else []
    preset_options = preset_names + ["Custom"]
    selected_preset = c1.selectbox(
        "Preset",
        options=preset_options,
        key="scanner_preset_name",
    )

    expiry_label_to_value = {
        "All": "all",
        "Today": "today",
        "This Week": "this_week",
        "Next Week": "next_week",
        "This Month": "this_month",
    }
    expiry_value_to_label = {v: k for k, v in expiry_label_to_value.items()}

    if selected_preset != "Custom" and selected_preset in FILTER_PRESETS:
        if st.session_state.get("scanner_last_applied_preset") != selected_preset:
            preset_filter = FILTER_PRESETS[selected_preset]
            st.session_state["scanner_expiry_filter_label"] = expiry_value_to_label.get(
                str(preset_filter.expiry_type or "all"),
                "All",
            )
            st.session_state["scanner_min_volume"] = float(preset_filter.min_volume)
            st.session_state["scanner_min_liquidity"] = float(preset_filter.min_liquidity)
            st.session_state["scanner_search_query_text"] = str(preset_filter.search_query or "")
            st.session_state["scanner_asset_keywords_text"] = ", ".join(preset_filter.asset_keywords)
            st.session_state["scanner_last_applied_preset"] = selected_preset
    else:
        st.session_state["scanner_last_applied_preset"] = None

    c2.selectbox(
        "Expiry",
        ["All", "Today", "This Week", "Next Week", "This Month"],
        key="scanner_expiry_filter_label",
    )
    c2.number_input("Min Volume ($)", min_value=0.0, step=100.0, key="scanner_min_volume")
    c2.number_input("Min Liquidity ($)", min_value=0.0, step=100.0, key="scanner_min_liquidity")

    c3.text_input("Search", key="scanner_search_query_text")
    c3.text_input("Asset keywords (comma-separated)", key="scanner_asset_keywords_text")

    rc1, rc2 = st.columns([1, 2])
    if rc1.button("Fetch Markets", type="primary"):
        st.session_state["scanner_refresh_nonce"] += 1
        st.session_state["scanner_last_refresh_iso"] = now_iso()
        st.session_state["scanner_next_refresh_epoch"] = time_module.time() + 60.0
        st.rerun()
    rc2.checkbox("Auto-refresh every 60 seconds", key="scanner_auto_refresh_enabled")

    if st.session_state.get("scanner_auto_refresh_enabled"):

        @st.fragment(run_every=1)
        def _scanner_refresh_heartbeat() -> None:
            now_ts = time_module.time()
            next_ts = float(st.session_state.get("scanner_next_refresh_epoch", now_ts + 60.0))
            seconds_left = max(0, int(next_ts - now_ts))
            st.caption(f"Auto-refresh active. Next refresh in {seconds_left}s.")
            if now_ts >= next_ts:
                st.session_state["scanner_refresh_nonce"] += 1
                st.session_state["scanner_next_refresh_epoch"] = now_ts + 60.0
                st.session_state["scanner_last_refresh_iso"] = now_iso()
                st.rerun(scope="app")

        _scanner_refresh_heartbeat()
    else:
        st.session_state["scanner_next_refresh_epoch"] = time_module.time() + 60.0

    markets, api_error = fetch_polymarket_markets_cached(
        refresh_nonce=int(st.session_state.get("scanner_refresh_nonce", 0)),
        limit=100,
        offset=0,
        active=True,
        closed=False,
        search_query=str(st.session_state.get("scanner_search_query_text", "")),
    )

    error_code = api_error.get("status_code") if isinstance(api_error, dict) else None
    error_message = str(api_error.get("message", "")) if isinstance(api_error, dict) else ""
    clob_ok = bool(api_error.get("clob_ok", True)) if isinstance(api_error, dict) else True
    cached_markets: List[Dict[str, Any]] = list(st.session_state.get("scanner_cached_markets", []))

    if markets and clob_ok:
        st.session_state["scanner_cached_markets"] = list(markets)
        st.session_state["scanner_api_status"] = "connected"
        st.session_state["scanner_last_refresh_iso"] = now_iso()
        debug_event("scanner_live_data", source="live", count=len(markets))
    elif markets and not clob_ok:
        st.session_state["scanner_cached_markets"] = list(markets)
        st.session_state["scanner_api_status"] = "offline"
        st.warning("CLOB health check failed. Showing latest available market snapshot.")
        debug_event("scanner_clob_health_failed", count=len(markets), error_code=error_code, error_message=error_message)
    elif cached_markets and (error_code is not None or error_message):
        markets = cached_markets
        st.session_state["scanner_api_status"] = "offline"
        if int(error_code or 0) == 429:
            st.warning("Polymarket API rate-limited (429). Showing cached data.")
        else:
            st.warning("Polymarket API unreachable. Showing cached data.")
        debug_event(
            "scanner_cached_on_error",
            count=len(cached_markets),
            error_code=error_code,
            error_message=error_message,
        )
    elif cached_markets:
        markets = cached_markets
        st.session_state["scanner_api_status"] = "offline"
        st.info("Using cached market snapshot.")
        debug_event("scanner_cached_snapshot", count=len(cached_markets))
    elif error_code is not None or error_message:
        st.session_state["scanner_api_status"] = "offline"
        st.error(f"Polymarket API is unreachable. {error_message or 'Please try again.'}")
        debug_event("scanner_unreachable", error_code=error_code, error_message=error_message)
        if st.button("Retry API", key="scanner_retry_api"):
            st.session_state["scanner_refresh_nonce"] += 1
            st.session_state["scanner_next_refresh_epoch"] = time_module.time() + 60.0
            st.rerun()
        return
    else:
        st.session_state["scanner_api_status"] = "connected"

    selected_preset_filter = (
        FILTER_PRESETS.get(selected_preset) if selected_preset != "Custom" else MarketFilter()
    )
    expiry_value = expiry_label_to_value.get(
        str(st.session_state.get("scanner_expiry_filter_label", "All")),
        "all",
    )
    keyword_text = str(st.session_state.get("scanner_asset_keywords_text", ""))
    asset_keywords = [part.strip() for part in keyword_text.split(",") if part.strip()]
    category_value = selected_preset_filter.category if selected_preset_filter else None

    scanner_filters = MarketFilter(
        category=category_value,
        min_volume=float(st.session_state.get("scanner_min_volume", 0.0)),
        min_liquidity=float(st.session_state.get("scanner_min_liquidity", 0.0)),
        expiry_type=expiry_value,
        search_query=str(st.session_state.get("scanner_search_query_text", "")).strip() or None,
        asset_keywords=asset_keywords,
    )
    filtered_markets = filter_markets(list(markets), scanner_filters)

    table_rows: List[Dict[str, Any]] = []
    market_by_id: Dict[str, Dict[str, Any]] = {}
    latest_model_probability = st.session_state.get("latest_model_probability")
    for idx, market in enumerate(filtered_markets):
        market_id = str(
            market.get("condition_id")
            or market.get("conditionId")
            or market.get("conditionID")
            or market.get("id")
            or market.get("market")
            or f"market-{idx}"
        )
        parsed_prices = parse_market_prices(market)
        end_dt = _parse_market_datetime(
            market.get("endDate")
            or market.get("end_date_iso")
            or market.get("endDateIso")
            or market.get("end_date")
        )
        days_left = _days_left(end_dt)

        row = {
            "Market ID": market_id,
            "Question": str(market.get("question", "")),
            "Yes Price": float(parsed_prices.get("yes_percentage", 0.0)),
            "No Price": float(parsed_prices.get("no_percentage", 0.0)),
            "Volume": _to_float_default(market.get("volume"), default=0.0),
            "Liquidity": _to_float_default(market.get("liquidity"), default=0.0),
            "Expiry": end_dt.isoformat() if end_dt is not None else "",
            "Days Left": float(days_left) if days_left is not None else 0.0,
        }
        if latest_model_probability is not None:
            row["Model Edge"] = float(latest_model_probability) - float(parsed_prices.get("yes_price", 0.0))
        table_rows.append(row)
        market_by_id[market_id] = market

    show_only_edge = False
    calc_symbol = str(st.session_state.get("calc_symbol", "")).strip().lower()
    if latest_model_probability is not None:
        show_only_edge = st.toggle(
            "Show only markets with potential edge",
            key="scanner_only_edge",
        )
    if show_only_edge:
        if not calc_symbol:
            table_rows = []
            st.warning("Set an asset in Calculator first to use edge-only filtering.")
        else:
            table_rows = [
                row
                for row in table_rows
                if abs(float(row.get("Model Edge", 0.0))) > 0.10 and calc_symbol in str(row.get("Question", "")).lower()
            ]

    st.caption(f"Showing {len(table_rows)} of {len(markets)} markets")
    last_refresh = st.session_state.get("scanner_last_refresh_iso")
    if last_refresh:
        st.caption(f"Last refresh: {last_refresh}")

    if not table_rows:
        st.info(
            "No markets match your filters. Try broadening your search or reducing minimum volume/liquidity."
        )
        return

    table_df = pd.DataFrame(table_rows)
    display_columns = ["Question", "Yes Price", "No Price", "Volume", "Liquidity", "Expiry", "Days Left"]
    if "Model Edge" in table_df.columns:
        display_columns.append("Model Edge")
    display_df = table_df[display_columns].copy()

    styled = display_df.style.format(
        {
            "Yes Price": "{:.2f}%",
            "No Price": "{:.2f}%",
            "Volume": "${:,.0f}",
            "Liquidity": "${:,.0f}",
            "Days Left": "{:.2f}",
            "Model Edge": "{:+.2%}",
        }
    )
    styled = styled.applymap(lambda v: f"background-color: {_price_color(float(v) / 100.0)}", subset=["Yes Price", "No Price"])
    if "Model Edge" in display_df.columns:
        styled = styled.applymap(
            lambda v: "background-color: #DCFCE7;" if abs(float(v)) > 0.10 else "",
            subset=["Model Edge"],
        )

    st.subheader("Markets")
    table_state = st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
        key="scanner_market_table",
        on_select="rerun",
        selection_mode="single-row",
    )

    selected_rows: List[int] = []
    try:
        selected_rows = list(table_state.selection.get("rows", []))
    except Exception:
        selected_rows = []
    if selected_rows:
        row_index = int(selected_rows[0])
        selected_market_id = str(table_df.iloc[row_index]["Market ID"])
        st.session_state["scanner_selected_market_id"] = selected_market_id

    selected_market = None
    selected_market_id = st.session_state.get("scanner_selected_market_id")
    if selected_market_id:
        selected_market = market_by_id.get(str(selected_market_id))

    if not selected_market:
        return

    market_question = str(selected_market.get("question", ""))
    market_description = str(selected_market.get("description", ""))
    market_prices = parse_market_prices(selected_market)
    market_yes = float(market_prices.get("yes_price", 0.0))
    market_no = float(market_prices.get("no_price", 1.0 - market_yes))
    market_volume = _to_float_default(selected_market.get("volume"), default=0.0)
    market_liquidity = _to_float_default(selected_market.get("liquidity"), default=0.0)
    market_end_dt = _parse_market_datetime(
        selected_market.get("endDate")
        or selected_market.get("end_date_iso")
        or selected_market.get("endDateIso")
        or selected_market.get("end_date")
    )

    st.subheader("Market Detail")
    st.write(market_question)
    if market_description:
        st.caption(market_description)

    md1, md2, md3, md4 = st.columns(4)
    md1.metric("Yes Price", f"{market_yes * 100.0:.2f}%")
    md2.metric("No Price", f"{market_no * 100.0:.2f}%")
    md3.metric("Volume", f"${market_volume:,.0f}")
    md4.metric("Liquidity", f"${market_liquidity:,.0f}")
    st.caption(
        f"Expiry: {market_end_dt.isoformat() if market_end_dt else 'Unknown'} | Time remaining: {_human_time_remaining(market_end_dt)}"
    )

    token_id = _extract_market_token_id(selected_market)
    if token_id:
        orderbook = get_orderbook(token_id)
        if orderbook:
            bids = orderbook.get("bids") if isinstance(orderbook.get("bids"), list) else []
            asks = orderbook.get("asks") if isinstance(orderbook.get("asks"), list) else []
            best_bid = max((_to_float_default(item.get("price"), 0.0) for item in bids), default=None)
            best_ask = min((_to_float_default(item.get("price"), 1.0) for item in asks), default=None)
            if best_bid is not None and best_ask is not None:
                ob1, ob2, ob3 = st.columns(3)
                ob1.metric("Best Bid", f"{best_bid * 100.0:.2f}%")
                ob2.metric("Best Ask", f"{best_ask * 100.0:.2f}%")
                ob3.metric("Orderbook Spread", f"{(best_ask - best_bid) * 100.0:.2f}%")
            else:
                st.info("Orderbook available, but no bid/ask levels were returned.")
        else:
            st.info("Orderbook is unavailable for this market.")
    else:
        st.info("Token id unavailable for this market; orderbook cannot be fetched.")

    b1, b2, b3 = st.columns(3)
    asset_guess, strike_guess = _extract_asset_and_strike(market_question)
    if b1.button("Analyze in Calculator", key=f"scanner_to_calculator_{selected_market_id}"):
        expiry_date = market_end_dt.date() if market_end_dt is not None else st.session_state.get("calc_expiry_date", date.today())
        st.session_state["scanner_asset"] = asset_guess or ""
        st.session_state["scanner_strike"] = strike_guess
        st.session_state["scanner_expiry"] = expiry_date.isoformat() if isinstance(expiry_date, date) else None
        st.session_state["scanner_market_price"] = market_yes
        st.session_state["scanner_contract_name"] = market_question
        if asset_guess:
            st.session_state["calc_symbol"] = asset_guess
            st.session_state["w_calc_symbol"] = asset_guess
        if strike_guess is not None:
            st.session_state["calc_K"] = float(strike_guess)
            strike_text = f"{float(strike_guess):.2f}".rstrip("0").rstrip(".")
            st.session_state["w_calc_K_text"] = strike_text
        if isinstance(expiry_date, date):
            st.session_state["calc_expiry_date"] = expiry_date
            st.session_state["w_calc_expiry_date"] = expiry_date
        st.session_state["selected_page"] = "Calculator"
        st.rerun()

    if b2.button("Quick Kelly", key=f"scanner_quick_kelly_{selected_market_id}"):
        st.session_state["scanner_show_quick_kelly_for"] = selected_market_id

    if b3.button("Log as Trade", key=f"scanner_to_trade_{selected_market_id}"):
        expiry_date = market_end_dt.date() if market_end_dt is not None else date.today()
        st.session_state["trade_date_placed"] = date.today()
        st.session_state["trade_asset_input"] = asset_guess or st.session_state.get("calc_symbol", "")
        st.session_state["trade_contract_input"] = market_question
        st.session_state["trade_strike_price_input"] = float(strike_guess or 0.0)
        st.session_state["trade_expiry_date"] = expiry_date
        latest_prob = st.session_state.get("latest_model_probability")
        st.session_state["trade_model_probability_input"] = float(latest_prob) if latest_prob is not None else 0.5
        st.session_state["trade_market_price_entry_input"] = float(market_yes)
        st.session_state["trade_direction_input"] = "YES"
        st.session_state["trade_contract_type_input"] = normalize_contract_type(
            st.session_state.get("latest_contract_type", FINISH_ABOVE),
            default=FINISH_ABOVE,
        )
        st.session_state["trade_contract_direction_input"] = normalize_contract_direction(
            st.session_state.get("latest_contract_direction", ABOVE_STRIKE),
            default=ABOVE_STRIKE,
        )
        st.session_state["trade_bet_amount_input"] = 0.0
        latest_kelly = st.session_state.get("latest_kelly_recommendation") or {}
        st.session_state["trade_kelly_recommended_amount_input"] = float(latest_kelly.get("recommended_bet_dollars", 0.0) or 0.0)
        st.session_state["trade_status_input"] = "OPEN"
        st.session_state["trade_close_price_input"] = ""
        st.session_state["trade_profit_manual_input"] = ""
        st.session_state["trade_notes_input"] = ""
        st.session_state["trade_prefill_pending"] = True
        st.session_state["selected_page"] = "Trade Dashboard"
        st.rerun()

    if st.session_state.get("scanner_show_quick_kelly_for") == selected_market_id:
        if not CALC_ENGINE_AVAILABLE:
            st.error("Kelly engine unavailable for quick calculation.")
        elif not (0.0 < market_yes < 1.0):
            st.warning("Quick Kelly requires a market yes price strictly between 0 and 1.")
        else:
            qk_col1, qk_col2 = st.columns(2)
            your_probability_pct = qk_col1.number_input(
                "Your model probability (%)",
                min_value=0.0,
                max_value=100.0,
                step=0.1,
                value=50.0,
                key=f"scanner_quick_kelly_prob_{selected_market_id}",
            )
            qk_col2.caption(f"Market probability used: {market_yes * 100.0:.2f}%")
            try:
                bankroll = float(st.session_state["app_settings"].get("permanent_bankroll", 1000.0))
                kelly_fraction = float(st.session_state["app_settings"].get("permanent_kelly_fraction", 0.5))
                quick_rec = compute_kelly_recommendation(
                    KellyInputs(
                        your_probability=float(your_probability_pct) / 100.0,
                        market_probability=float(market_yes),
                        bankroll=bankroll,
                        kelly_fraction=kelly_fraction,
                    )
                )
            except ValueError as exc:
                st.error(f"Quick Kelly input error: {exc}")
            else:
                _render_kelly_recommendation_panel(quick_rec)


# -----------------------------------------------------------------------------
# 8. PAGE ROUTING
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Navigation")
    st.radio(
        "Go to",
        ["Calculator", "Kelly", "Trade Dashboard", "Market Scanner"],
        key="selected_page",
    )

selected_page = st.session_state.get("selected_page", "Calculator")
if selected_page == "Calculator":
    render_calculator_page()
elif selected_page == "Kelly":
    render_kelly_page()
elif selected_page == "Trade Dashboard":
    render_trade_dashboard_page()
else:
    render_market_scanner_page()
