"""
wx.py

WxChallenge precision forecasting helper.

Key ideas:
    1) Fetch the NWS NBM (National Blend of Models) "raw gridpoint" data.
       (It is more granular than the regular hourly forecast, and maxTemperature/minTemperature
        are already computed per day, so it is more accurate.)
    2) Record the forecasts I submit each day and the actual observations in SQLite.
    3) Compute the bias ("how much higher/lower NBM was than reality") over the last N days
       and apply it automatically to the next forecast. (Always more accurate than using the raw model value.)

Dependencies:
    pip install requests pandas

Usage examples:
    # 1) Register this week's station (once a week; only the ICAO code is needed, lat/lon are looked up automatically)
    python3 wx.py setup --icao KMSN

    # 2) This morning, generate tomorrow's forecast (bias correction applied automatically)
    python3 wx.py forecast --icao KMSN

    # 3) A day later, once the actual high/low are available, verify (the bias DB is updated automatically)
    python3 wx.py verify --icao KMSN --date 2026-09-19

    # 4) Check how my bias has trended so far
    python3 wx.py history --icao KMSN

Notes:
    - Depending on the WxChallenge rules, the reference time for a "day" (local midnight vs. something else) may differ.
      This script labels dates by the UTC start time of the grid data as-is,
      so be sure to check by hand in the first week whether it is off by 1-2 hours from your contest rules.
    - The NWS API only supports US stations.
"""

import argparse
import math
import io
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import requests
import pandas as pd

NWS_HEADERS = {
    "User-Agent": "wxchallenge-forecast-helper (student use; contact: your_email@example.com)",
    "Accept": "application/geo+json",
}

# Use an absolute path based on the script's location (so the same DB is used even if the working directory changes)
DB_PATH = Path(__file__).resolve().parent / "wxchallenge_track.db"

# Strength of bias/weight shrinkage. The larger the value, the more samples must accumulate before
# that group's (station/region) statistics are trusted; until then they are pulled toward the parent (region/global) statistics.
STATION_SHRINK_K = 5
REGION_SHRINK_K = 8

# --- Lead time / outlier handling ---
# Strength of shrinking per-lead-time-bucket (24 h) statistics toward the "all lead times" statistics (small n stays close to the overall stats)
LEAD_SHRINK_K = 8
# Outlier exclusion (robust blending): exclude sources farther than max(minimum tolerance, 2.5*MAD) from the weighted median
ROBUST_MIN_SPREAD = {"high_F": 4.0, "low_F": 4.0, "wind_kt": 4.0, "precip_in": 0.15}
ROBUST_MAD_K = 2.5

# --- Blending stabilization parameters (to keep bias/MAE from blowing up when samples are few) ---
# Bias correction is applied more strongly as samples accumulate: applied fraction = n / (n + BIAS_SHRINK_K)
#   n=3 -> about 37%, n=10 -> about 67%, n=30 -> about 86%
BIAS_SHRINK_K = 5
# MAE is also pulled toward a per-parameter "prior MAE" so weights do not go to extremes when n is small
MAE_PRIOR_K = 5
PRIOR_MAE = {"high_F": 3.0, "low_F": 3.5, "wind_kt": 3.0, "precip_in": 0.10}
# USL (a private model) gets a reduced weight until its track record reaches this count (effective n); it recovers linearly to 1.0
USL_WARMUP_N = 5
USL_WARMUP_MIN_FACTOR = 0.5
# Among new sources, those that deserve extra caution before verification start with a lower weight (mix runs 3-5°F lower than the other sources)
WARMUP_MIN_FACTOR_BY_SOURCE = {"mix": 0.25, "mixwind": 0.25}
# Absolute cap on the bias correction per source (corrections beyond this are clipped)
MAX_BIAS_CORRECTION = {"high_F": 3.0, "low_F": 3.0, "wind_kt": 5.0, "precip_in": 0.05}
# If the forecast-vs-observation difference exceeds this value, treat it as a "data misalignment/outlier" and winsorize it (clip it before using)
MAX_OUTLIER_DIFF = {"high_F": 15.0, "low_F": 15.0, "wind_kt": 15.0, "precip_in": 2.0}
# Print a warning when the final value differs from the mean of the raw source values by at least this much
WARN_SHIFT = {"high_F": 3.0, "low_F": 3.0, "wind_kt": 3.0, "precip_in": 0.05}


def _round_half_up(x: float) -> int:
    """
    Python's built-in round() uses banker's rounding (.5 goes to the even number),
    but WxChallenge scoring uses conventional half-up rounding, so this is implemented separately.
    """
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS forecasts (
            icao TEXT NOT NULL,
            date TEXT NOT NULL,
            parameter TEXT NOT NULL,   -- 'high_F', 'low_F', 'precip_in'
            raw_model_value REAL,
            adjusted_value REAL,
            recorded_at TEXT,
            PRIMARY KEY (icao, date, parameter)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS observations (
            icao TEXT NOT NULL,
            date TEXT NOT NULL,
            parameter TEXT NOT NULL,
            observed_value REAL,
            recorded_at TEXT,
            PRIMARY KEY (icao, date, parameter)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS source_forecasts (
            icao TEXT NOT NULL,
            date TEXT NOT NULL,
            source TEXT NOT NULL,      -- 'nbm', 'gfs_mos', 'nbs_mos'
            parameter TEXT NOT NULL,   -- 'high_F', 'low_F', 'wind_kt', 'precip_in'
            value REAL,
            region TEXT,               -- NWS forecast office (gridId) - a group key that stays reusable even when the station changes
            month INTEGER,             -- 1-12, group key for separating bias by season
            recorded_at TEXT,
            PRIMARY KEY (icao, date, source, parameter)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS source_forecast_leads (
            icao TEXT NOT NULL,
            date TEXT NOT NULL,
            source TEXT NOT NULL,
            parameter TEXT NOT NULL,
            lead_bucket INTEGER NOT NULL,  -- floor((start of the wx day (06Z) - forecast time) / 24h)
            value REAL,
            region TEXT,
            month INTEGER,
            lead_hours REAL,
            recorded_at TEXT,
            PRIMARY KEY (icao, date, source, parameter, lead_bucket)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS forecast_runs (
            icao TEXT NOT NULL,
            date TEXT NOT NULL,
            parameter TEXT NOT NULL,
            value REAL,
            run_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS precip_log (
            icao TEXT NOT NULL, date TEXT NOT NULL, run_at TEXT NOT NULL,
            n_members INTEGER, p_ens01 REAL, p_ens03 REAL, p_ens10 REAL,
            ens_median REAL, ens_mean REAL, p_nbm REAL, p_mos REAL, p_comb REAL,
            blend REAL, ens_opt REAL, pop_opt REAL
        )
        """
    )
    # An existing DB file may not have the region/month columns, so skip them if present and add them if missing
    _ensure_column(conn, "source_forecasts", "region", "TEXT")
    _ensure_column(conn, "source_forecasts", "month", "INTEGER")
    conn.commit()
    return conn


def _ensure_column(conn, table: str, column: str, coltype: str):
    """Add the column with ALTER TABLE if the table lacks it (for migrating old-version DBs)."""
    existing = [row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")


def lead_hours_for(date_str: str, now=None) -> float:
    """Hours remaining until the start (06Z) of the given wx day. Negative if it has already started."""
    now = now or datetime.now(timezone.utc)
    start = datetime.fromisoformat(date_str).replace(hour=6, minute=0, second=0, tzinfo=timezone.utc)
    return (start - now).total_seconds() / 3600.0


def lead_bucket_for(date_str: str, now=None) -> int:
    """Lead-time bucket: 0 = within 24 h before the start, 1 = 24-48 h before, -1 = the wx day is already under way."""
    return int(math.floor(lead_hours_for(date_str, now) / 24.0))


def record_source_forecast(conn, icao, date_str, source, parameter, value, region=None, month=None, now=None):
    conn.execute(
        """
        INSERT INTO source_forecasts (icao, date, source, parameter, value, region, month, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(icao, date, source, parameter) DO UPDATE SET
            value=excluded.value,
            region=excluded.region,
            month=excluded.month,
            recorded_at=excluded.recorded_at
        """,
        (icao, date_str, source, parameter, value, region, month, datetime.now().isoformat()),
    )
    # Per-lead-time record: within the same bucket, the latest run (closest to the actual issuance time) is kept.
    now_utc = now or datetime.now(timezone.utc)
    lh = lead_hours_for(date_str, now_utc)
    conn.execute(
        """
        INSERT INTO source_forecast_leads
            (icao, date, source, parameter, lead_bucket, value, region, month, lead_hours, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(icao, date, source, parameter, lead_bucket) DO UPDATE SET
            value=excluded.value, region=excluded.region, month=excluded.month,
            lead_hours=excluded.lead_hours, recorded_at=excluded.recorded_at
        """,
        (icao, date_str, source, parameter, int(math.floor(lh / 24.0)), value, region, month, lh,
         now_utc.isoformat()),
    )
    conn.commit()


def compute_group_stats(conn, source, parameter, lookback_days=21,
                          icao=None, region=None, month=None, lead_bucket=None):
    """
    Filters by only the specified conditions among icao / region / month (combined with AND) and computes
    the verified track record over the last lookback_days for a given source (nbm/gfs_mos/nbs_mos). If all three are None, this is the overall (global) statistic to date.

      - bias: mean of (forecast - observed) (signed, used for correction)
      - mae:  mean of |forecast - observed| (used for weights; smaller is more accurate)
      - n:    number of verified samples

    Returns None if there are no samples (the station and global statistics functions were merged into one -
    we used to maintain two nearly identical queries; now the grouping conditions are passed in as arguments).
    """
    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date().isoformat()
    conditions = ["sf.source = ?", "sf.parameter = ?", "sf.date >= ?"]
    params = [source, parameter, cutoff]
    if icao is not None:
        conditions.append("sf.icao = ?")
        params.append(icao)
    if region is not None:
        conditions.append("sf.region = ?")
        params.append(region)
    if month is not None:
        conditions.append("sf.month = ?")
        params.append(month)
    table = "source_forecasts"
    if lead_bucket is not None:
        # Use only forecasts from the same bucket in the per-lead-time record table
        table = "source_forecast_leads"
        conditions.append("sf.lead_bucket = ?")
        params.append(lead_bucket)

    query = f"""
        SELECT sf.value, o.observed_value
        FROM {table} sf
        JOIN observations o
          ON sf.icao = o.icao AND sf.date = o.date AND sf.parameter = o.parameter
        WHERE {' AND '.join(conditions)}
    """
    cur = conn.execute(query, params)
    pairs = [(v, o) for v, o in cur.fetchall() if v is not None and o is not None]
    if not pairs:
        return None
    lim = MAX_OUTLIER_DIFF.get(parameter)
    diffs = [v - o for v, o in pairs]
    if lim is not None:
        diffs = [max(-lim, min(lim, d)) for d in diffs]  # winsorize outliers
    bias = sum(diffs) / len(diffs)
    mae = sum(abs(d) for d in diffs) / len(diffs)
    return bias, mae, len(pairs)


def _shrink_estimate(child, parent, k):
    """
    child, parent: (bias, mae, n) as returned by compute_group_stats(), or None.
    Computes a weighted average that is naturally pulled toward the parent (a broader, more stable group)
    as the sample count (n) gets smaller - an empirical-Bayes-style shrinkage meant to ease the problem where,
    with a very small n, the MAE happens to come out small and the weight blows up.
    With n=0 the parent is used entirely; when n is much larger than k, almost only the child is used.
    """
    if child is None:
        return parent
    if parent is None:
        return child
    c_bias, c_mae, c_n = child
    p_bias, p_mae, p_n = parent
    w = c_n / (c_n + k)
    bias = w * c_bias + (1 - w) * p_bias
    mae = w * c_mae + (1 - w) * p_mae
    # Effective sample size: own samples + the share contributed by the parent group (a plain sum overestimates, so this was corrected)
    return bias, mae, c_n + (1 - w) * p_n


def blend_sources(conn, icao, region, month, parameter, source_values: dict, lookback_days=21,
                  lead_bucket=None, blend_mode="robust", dedupe=True):
    """
    source_values: raw per-source values, e.g. {"nbm": 68.0, "gfs_mos": 70.0, "nbs_mos": 69.0}.
    Uses the inverse of each source's (shrinkage-smoothed) MAE as its weight, then takes the weighted average after bias correction.

    The hierarchy (station -> region+month -> global) is blended smoothly by
    sample-count-proportional shrinkage rather than a hard switch. Since WxChallenge changes
    stations every two weeks, station samples are almost always scarce; instead, we assume
    that stations under the same NWS forecast office (region) have similar terrain/climate, so a new station
    immediately gets usable statistics. Splitting by month as well is because the model's bias
    pattern itself can differ by season.
    Returns: (blended_value, detail_list)
      detail_list: [{"source":..., "raw":..., "bias":..., "mae":..., "n":..., "weight":..., "debiased":...}, ...]
    """
    ratio_mode = parameter in RATIO_PARAMS
    stat_fn = compute_group_ratio_stats if ratio_mode else compute_group_stats
    details = []
    for source, raw_val in source_values.items():
        if raw_val is None:
            continue

        station_stat = stat_fn(conn, source, parameter, lookback_days, icao=icao)
        region_stat = stat_fn(conn, source, parameter, lookback_days, region=region, month=month)
        global_stat = stat_fn(conn, source, parameter, lookback_days)

        region_smoothed = _shrink_estimate(region_stat, global_stat, REGION_SHRINK_K)
        combined = _shrink_estimate(station_stat, region_smoothed, STATION_SHRINK_K)

        if lead_bucket is not None:
            # Build the same hierarchy (station -> region -> global) from the track record of the same lead-time bucket,
            # and if samples are few, pull it toward the "all lead times" statistics computed above.
            l_station = stat_fn(conn, source, parameter, lookback_days, icao=icao, lead_bucket=lead_bucket)
            l_region = stat_fn(conn, source, parameter, lookback_days, region=region, month=month,
                                           lead_bucket=lead_bucket)
            l_global = stat_fn(conn, source, parameter, lookback_days, lead_bucket=lead_bucket)
            l_region_s = _shrink_estimate(l_region, l_global, REGION_SHRINK_K)
            l_combined = _shrink_estimate(l_station, l_region_s, STATION_SHRINK_K)
            combined = _shrink_estimate(l_combined, combined, LEAD_SHRINK_K)

        prior = PRIOR_MAE.get(parameter, 3.0)
        cap = MAX_BIAS_CORRECTION.get(parameter, 3.0) * BIAS_CAP_MULT.get(source, 1.0)

        if combined is None:
            raw_bias, n = (1.0 if ratio_mode else 0.0), 0.0
            mae = prior  # a source with no track record (e.g. USL at first) is treated as an "average source"
            has_history = False
        else:
            raw_bias, c_mae, n = combined
            # Shrink MAE toward the prior -> prevents weights from blowing up or collapsing when n is small
            mae = (n * c_mae + MAE_PRIOR_K * prior) / (n + MAE_PRIOR_K)
            has_history = True

        if ratio_mode:
            # Multiplicative correction: applied ratio = 1 + (ratio-1) * n/(n+K), range-limited
            # (the range itself also differs by source: sources with large structural bias are allowed a wider range via RATIO_CAP_MULT)
            rcap = RATIO_CAP_MULT.get(source, 1.0)
            rmin = max(0.2, 1.0 - (1.0 - RATIO_MIN) * rcap)
            rmax = 1.0 + (RATIO_MAX - 1.0) * rcap
            applied_bias = 1.0 + (raw_bias - 1.0) * (n / (n + RATIO_SHRINK_K))
            applied_bias = max(rmin, min(rmax, applied_bias))
            debiased = raw_val * applied_bias
        else:
            # bias: applied partially in proportion to the sample count + an absolute cap
            applied_bias = raw_bias * (n / (n + BIAS_SHRINK_K))
            applied_bias = max(-cap, min(cap, applied_bias))
            debiased = raw_val - applied_bias

        weight = 1.0 / max(mae, 1e-6)
        if source in WARMUP_SOURCES and n < USL_WARMUP_N:
            fmin = WARMUP_MIN_FACTOR_BY_SOURCE.get(source, USL_WARMUP_MIN_FACTOR)
            factor = fmin + (1 - fmin) * (n / USL_WARMUP_N)
            weight *= factor
        details.append(
            {
                "source": source,
                "raw": raw_val,
                "raw_bias": raw_bias,
                "bias": applied_bias,
                "mode": "ratio" if ratio_mode else "add",
                "mae": mae if has_history else None,
                "n": n,
                "weight": weight,
                "debiased": debiased,
                "outlier": False,
                "crowd": 0.0,
            }
        )

    if not details:
        return None, []

    # Reduce double-counting of same-family sources: weight /= (1 + sum of error correlations with the other sources)
    if dedupe and len(details) > 1:
        for d in details:
            crowd = sum(pair_rho(conn, d["source"], o["source"], parameter)
                        for o in details if o is not d)
            d["crowd"] = crowd
            d["weight"] = d["weight"] / (1.0 + crowd)

    # Normalize the weights to sum to 1 (for readable output)
    total_weight = sum(d["weight"] for d in details)
    for d in details:
        d["weight"] = d["weight"] / total_weight

    vals = [d["debiased"] for d in details]
    ws = [d["weight"] for d in details]
    med = weighted_median(vals, ws)

    if blend_mode == "median":
        return med, details

    if blend_mode == "robust" and len(details) >= 3:
        # Exclude sources too far from the weighted median (outliers) and take the weighted average of the rest.
        # Since scoring uses absolute error, the median is safer than the mean when a single source spikes.
        devs = [abs(v - med) for v in vals]
        mad = weighted_median(devs, ws)
        thr = max(ROBUST_MIN_SPREAD.get(parameter, 4.0), ROBUST_MAD_K * 1.4826 * mad)
        keep = [i for i, dv in enumerate(devs) if dv <= thr]
        if 2 <= len(keep) < len(details):
            for i, d in enumerate(details):
                if i not in keep:
                    d["outlier"] = True
                    d["weight"] = 0.0
            tw = sum(d["weight"] for d in details)
            for d in details:
                d["weight"] = d["weight"] / tw

    blended = sum(d["weight"] * d["debiased"] for d in details)
    return blended, details


def weighted_median(values, weights):
    """Weighted median. If the cumulative weight is exactly half, the average of the two neighboring values."""
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total = sum(w for _, w in pairs)
    half = total / 2.0
    cum = 0.0
    for i, (v, w) in enumerate(pairs):
        cum += w
        if abs(cum - half) < 1e-12 and i + 1 < len(pairs):
            return (v + pairs[i + 1][0]) / 2.0
        if cum > half:
            return v
    return pairs[-1][0]


# ---------------------------------------------------------------------------
# Automatic station coordinate lookup
# ---------------------------------------------------------------------------

def get_station_coords(icao: str) -> tuple:
    url = f"https://api.weather.gov/stations/{icao}"
    r = requests.get(url, headers=NWS_HEADERS, timeout=15)
    r.raise_for_status()
    coords = r.json()["geometry"]["coordinates"]  # [lon, lat]
    lon, lat = coords[0], coords[1]
    return lat, lon


def get_gridpoint_office(lat: float, lon: float) -> dict:
    url = f"https://api.weather.gov/points/{lat},{lon}"
    r = requests.get(url, headers=NWS_HEADERS, timeout=15)
    r.raise_for_status()
    props = r.json()["properties"]
    return {"office": props["gridId"], "gridX": props["gridX"], "gridY": props["gridY"]}


# ---------------------------------------------------------------------------
# Parsing NBM raw gridpoint data
# ---------------------------------------------------------------------------

def _parse_iso_duration_hours(duration: str) -> float:
    """Convert ISO 8601 durations such as 'P1D', 'PT21H', 'P1DT6H' to hours."""
    match = re.match(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?", duration)
    if not match:
        return 0.0
    days, hours, minutes = match.groups()
    total = 0.0
    if days:
        total += int(days) * 24
    if hours:
        total += int(hours)
    if minutes:
        total += int(minutes) / 60
    return total


def _expand_value_periods(layer: dict) -> list:
    """
    NWS grid layer format:
        {"uom": "wmoUnit:degC", "values": [{"validTime": "2026-...T06:00:00+00:00/P1D", "value": 25.0}, ...]}
    Converts each value into a list of (start_datetime_utc, duration_hours, value, uom) tuples.
    """
    uom = layer.get("uom", "")
    out = []
    for v in layer.get("values", []):
        valid_time = v["validTime"]
        start_str, duration_str = valid_time.split("/")
        start_dt = datetime.fromisoformat(start_str)
        dur_hours = _parse_iso_duration_hours(duration_str)
        out.append((start_dt, dur_hours, v["value"], uom))
    return out


def _c_to_f(c):
    return None if c is None else c * 9 / 5 + 32


def _mm_to_in(mm):
    return None if mm is None else mm / 25.4


def _kmh_to_mph(kmh):
    return None if kmh is None else kmh * 0.621371


def _kmh_to_kt(kmh):
    return None if kmh is None else kmh * 0.539957


def _mph_to_kt(mph):
    return None if mph is None else mph * 0.868976


def wx_day_label(dt_utc: datetime) -> str:
    """
    A WxChallenge day is defined as 06Z-06Z (UTC) (confirmed in the official materials).
    That is, 06:00Z today to 06:00Z tomorrow is the observation/forecast window for "today".
    Values in the UTC 00-05 hour range belong to the previous day's window, so they are labeled one day earlier.
    """
    if dt_utc.hour < 6:
        return (dt_utc.date() - timedelta(days=1)).isoformat()
    return dt_utc.date().isoformat()


def wx_day_window_utc(date_str: str) -> tuple:
    """Return the (start_utc, end_utc) 06Z-06Z window corresponding to date_str (the wx day label)."""
    start = datetime.fromisoformat(date_str).replace(
        hour=6, minute=0, second=0, tzinfo=timezone.utc
    )
    end = start + timedelta(days=1)
    return start, end


def get_nbm_daily_values(office: str, grid_x: int, grid_y: int) -> pd.DataFrame:
    """
    Takes maxTemperature, minTemperature,
    quantitativePrecipitation, probabilityOfPrecipitation, and windSpeed from the /gridpoints endpoint
    and returns a DataFrame organized by date.
    """
    url = f"https://api.weather.gov/gridpoints/{office}/{grid_x},{grid_y}"
    r = requests.get(url, headers=NWS_HEADERS, timeout=15)
    r.raise_for_status()
    props = r.json()["properties"]

    rows = {}

    def add(date_key, field, value):
        rows.setdefault(date_key, {})[field] = value

    for start_dt, dur_hours, value, uom in _expand_value_periods(props.get("maxTemperature", {})):
        date_key = wx_day_label(start_dt)
        add(date_key, "nbm_high_F", _c_to_f(value) if "degC" in uom else value)

    for start_dt, dur_hours, value, uom in _expand_value_periods(props.get("minTemperature", {})):
        date_key = wx_day_label(start_dt)
        add(date_key, "nbm_low_F", _c_to_f(value) if "degC" in uom else value)

    # Precipitation arrives as a sum of several short periods, so accumulate it per 06Z-06Z date window
    precip_sums = {}
    for start_dt, dur_hours, value, uom in _expand_value_periods(
        props.get("quantitativePrecipitation", {})
    ):
        date_key = wx_day_label(start_dt)
        val_in = _mm_to_in(value) if value is not None else 0.0
        precip_sums[date_key] = precip_sums.get(date_key, 0.0) + (val_in or 0.0)
    for date_key, total in precip_sums.items():
        add(date_key, "nbm_precip_in", round(total, 2))

    # For precipitation probability, use the maximum within the 06Z-06Z window as the representative value
    pop_max = {}
    for start_dt, dur_hours, value, uom in _expand_value_periods(
        props.get("probabilityOfPrecipitation", {})
    ):
        date_key = wx_day_label(start_dt)
        if value is not None:
            pop_max[date_key] = max(pop_max.get(date_key, 0), value)
    for date_key, val in pop_max.items():
        add(date_key, "nbm_pop_%", val)

    # Peak wind - this is a WxChallenge scoring item, so convert to knots and use the per-window maximum within 06Z-06Z
    wind_max = {}
    for start_dt, dur_hours, value, uom in _expand_value_periods(props.get("windSpeed", {})):
        date_key = wx_day_label(start_dt)
        if value is None:
            continue
        val_kt = _kmh_to_kt(value) if "km_h" in uom else value
        wind_max[date_key] = max(wind_max.get(date_key, 0.0), val_kt or 0.0)
    for date_key, val in wind_max.items():
        add(date_key, "nbm_peak_wind_kt", round(val, 1))

    df = pd.DataFrame.from_dict(rows, orient="index").reset_index()
    df = df.rename(columns={"index": "date"})
    df = df.sort_values("date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# GFS / NBS MOS (Model Output Statistics) - via the IEM archive
# ---------------------------------------------------------------------------
# Under the WxChallenge rules, the contest itself officially uses GFS MOS (as the basis of its automatic guidance forecast),
# and from the 2025-26 season NAM was dropped and NBS was added (stated in the rules document).
# Here we use the public MOS archive of the Iowa Environmental Mesonet (IEM), long used in academia.
# (Note: IEM is not an official NWS channel, but it is a highly reliable archive that redistributes the raw data as-is.)

_MOS_Q06_MIDPOINT_IN = {
    0: 0.00,
    1: 0.05,
    2: 0.17,
    3: 0.37,
    4: 0.75,   # matches the rules example ("Category 4 = 0.50-0.99in -> 0.75in")
    5: 1.25,
    6: 1.75,
    7: 2.50,
    8: 3.50,
    9: 4.50,   # approximate representative value for the 4.00in-and-above bin
}


def _mos_q06_midpoint(category) -> float:
    try:
        cat = int(float(category))
    except (TypeError, ValueError):
        return None
    return _MOS_Q06_MIDPOINT_IN.get(cat)


def _most_recent_run_time(run_hour: int, buffer_hours: int = 3) -> datetime:
    """
    Computes the time of the run, for the given UTC run hour (e.g. 12, 18), that has "most recently been issued already."
    Leaves a margin of buffer_hours to allow for post-issuance processing/publishing lag.
    """
    now = datetime.now(timezone.utc)
    candidate = now.replace(hour=run_hour, minute=0, second=0, microsecond=0)
    if now < candidate + timedelta(hours=buffer_hours):
        candidate -= timedelta(days=1)
    return candidate


def get_mos_daily_values(
    icao: str, model: str = "GFS", run_hour: int = None, debug: bool = False
) -> pd.DataFrame:
    """
    Fetches runs of the given model (GFS or NBS) from the IEM MOS API and organizes them into
    daily high/low temperature (°F), max wind (kt), and precipitation (in, summed Q06 category midpoints).
    The model argument must be passed in uppercase (an IEM API constraint).
    If run_hour is given (e.g. 12, 18), only the specific run at that UTC hour is fetched (GFS12Z, NBS18Z, etc.).
    If omitted, the most recent run (at any hour) is fetched.
    """
    url = "https://mesonet.agron.iastate.edu/api/1/mos.json"
    params = {"station": icao, "model": model.upper()}

    if run_hour is not None:
        run_time = _most_recent_run_time(run_hour)
        params["runtime"] = run_time.strftime("%Y-%m-%d %H:%M") + "Z"

    r = requests.get(url, params=params, timeout=20)

    if debug:
        print(f"[debug][MOS-{model}{run_hour if run_hour is not None else ''}Z] request URL: {r.url}")
        print(f"[debug][MOS-{model}] HTTP status code: {r.status_code}")

    r.raise_for_status()
    payload = r.json()
    rows = payload.get("data", payload if isinstance(payload, list) else [])

    if debug:
        print(f"[debug][MOS-{model}] number of records returned: {len(rows)}")
        if rows:
            print(f"[debug][MOS-{model}] first record sample: {rows[0]}")

    def first(d, *keys):
        for k in keys:
            v = d.get(k)
            if v not in (None, "", "M"):
                return v
        return None

    buckets = {}
    for row in rows:
        ftime_raw = first(row, "ftime", "utc_valid", "valid")
        if ftime_raw is None:
            continue
        try:
            ftime = datetime.fromisoformat(str(ftime_raw).replace("Z", "+00:00"))
        except ValueError:
            continue
        if ftime.tzinfo is None:
            ftime = ftime.replace(tzinfo=timezone.utc)

        date_key = wx_day_label(ftime)
        b = buckets.setdefault(
            date_key, {"tmp": [], "n_x": [], "wsp": [], "q06_in": [], "p06": [], "q_exp": []}
        )

        tmp = first(row, "tmp")
        if tmp is not None:
            try:
                b["tmp"].append(float(tmp))
            except (TypeError, ValueError):
                pass

        nx = first(row, "n_x")
        if nx is not None:
            try:
                b["n_x"].append(float(nx))
            except (TypeError, ValueError):
                pass

        wsp = first(row, "wsp", "wspd")
        if wsp is not None:
            try:
                b["wsp"].append(float(wsp))
            except (TypeError, ValueError):
                pass

        p06 = first(row, "p06")
        if p06 is not None:
            try:
                b["p06"].append(float(p06))
            except (TypeError, ValueError):
                pass

        q06 = first(row, "q06")
        if q06 is not None:
            mid = _mos_q06_midpoint(q06)
            if mid is not None:
                b["q06_in"].append(mid)
                # Candidate conversion: "expected precipitation" = the same 6 hours' P06 (precip probability) times the midpoint (eases the overestimate from simply summing category midpoints)
                p06_here = first(row, "p06")
                if p06_here is not None:
                    try:
                        b["q_exp"].append(float(p06_here) / 100.0 * mid)
                    except (TypeError, ValueError):
                        pass

    tag = model.lower() + (f"{run_hour}" if run_hour is not None else "")
    out = []
    for date_key, b in sorted(buckets.items()):
        # Prefer n_x (the official daily high/low field) if present; otherwise fall back to the max/min of the 3-hourly tmp
        high = max(b["n_x"]) if b["n_x"] else (max(b["tmp"]) if b["tmp"] else None)
        low = min(b["n_x"]) if b["n_x"] else (min(b["tmp"]) if b["tmp"] else None)
        wind = max(b["wsp"]) if b["wsp"] else None
        precip = round(sum(b["q06_in"]), 2) if b["q06_in"] else None
        out.append(
            {
                "date": date_key,
                f"mos_{tag}_high_F": high,
                f"mos_{tag}_low_F": low,
                f"mos_{tag}_wind_kt": wind,
                f"mos_{tag}_precip_in": precip,
                f"mos_{tag}_pop_%": max(b["p06"]) if b["p06"] else None,
                f"mos_{tag}_precip_exp_in": round(sum(b["q_exp"]), 2) if b["q_exp"] else None,
            }
        )
    return pd.DataFrame(out)
# Observations (METAR) for verification
# ---------------------------------------------------------------------------

def _standard_metar_precip_in(features) -> tuple:
    """
    Official rule: precipitation is taken from the "regular METAR" reports (minutes 51-56 of each hour, excluding SPECI) within 06-06Z
    using the 6-hour precipitation code. To approximate this:
      - use only regular reports (minute 51-56)
      - for each 6-hour block anchored at 06Z (the 4 blocks ending at 12Z, 18Z, 00Z, 06Z),
        use the precipitationLast6Hours of the regular report at the block's end time, if present
      - if that value is missing, substitute the sum of precipitationLastHour over the regular reports in that block
    Returns: (precipitation in inches, description of the method used)
    """
    block_6h = {}
    block_hourly = {}
    for f in features:
        props = f["properties"]
        ts = props.get("timestamp")
        if not ts:
            continue
        t = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
        if not (51 <= t.minute <= 56):
            continue  # exclude special observations (SPECI) and non-regular reports

        nominal = t.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        end_hour = ((nominal.hour + 5) // 6) * 6
        key = nominal.replace(hour=0) + timedelta(hours=end_hour)

        p1 = props.get("precipitationLastHour", {}).get("value")
        if p1:
            block_hourly[key] = block_hourly.get(key, 0.0) + (_mm_to_in(p1) or 0.0)

        if nominal == key:  # regular report at a 6-hour mark (00/06/12/18Z)
            p6 = props.get("precipitationLast6Hours", {}).get("value")
            if p6 is not None:
                block_6h[key] = _mm_to_in(p6) or 0.0

    keys = set(block_6h) | set(block_hourly)
    total = sum(block_6h[k] if k in block_6h else block_hourly.get(k, 0.0) for k in keys)
    method = f"based on regular METAR ({len(block_6h)} 6-hour codes used)"
    return total, method


def get_observed_minmax(icao: str, date_str: str, debug: bool = False) -> dict:
    """
    Computes the actual high/low temperature, max wind (kt), and total precipitation for date_str (the wx day label)
    from METAR, following the official WxChallenge basis (06Z-06Z).
    """
    start_dt, end_dt = wx_day_window_utc(date_str)
    start = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    end = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    url = f"https://api.weather.gov/stations/{icao}/observations"
    params = {"start": start, "end": end}
    r = requests.get(url, headers=NWS_HEADERS, params=params, timeout=15)

    if debug:
        print(f"[debug] request URL: {r.url}")
        print(f"[debug] HTTP status code: {r.status_code}")

    r.raise_for_status()
    features = r.json()["features"]

    if debug:
        print(f"[debug] number of observations (features) returned: {len(features)}")
        if features:
            print(f"[debug] first observation timestamp: {features[0]['properties'].get('timestamp')}")
            print(f"[debug] first observation temperature: {features[0]['properties'].get('temperature')}")

    temps_f = []
    wind_kt = []
    for f in features:
        props = f["properties"]
        temp_c = props.get("temperature", {}).get("value")
        if temp_c is not None:
            temps_f.append(_c_to_f(temp_c))

        wind = props.get("windSpeed", {})
        wind_val = wind.get("value")
        wind_uom = wind.get("unitCode", "")
        if wind_val is not None:
            val_kt = _kmh_to_kt(wind_val) if "km_h" in wind_uom else wind_val
            wind_kt.append(val_kt)
        # Per the rules this is "maximum wind speed (not gusts)", so windGust is excluded from scoring.
        # (Note: official verification uses the F6 climate report based on (local) midnight, not the METAR 06Z-06Z maximum,
        #  so the values below are approximations. They may differ slightly from the actual score.)


    if not temps_f:
        if debug:
            print(
                "[debug] features were returned, but the temperature values are all empty, or "
                "there are 0 features in total. Check the status code/count above."
            )
        return {}

    precip_in_total, precip_method = _standard_metar_precip_in(features)

    return {
        "observed_high_F": max(temps_f),
        "observed_low_F": min(temps_f),
        "observed_peak_wind_kt": round(max(wind_kt), 1) if wind_kt else None,
        "observed_precip_in": round(precip_in_total, 2),
        "precip_method": precip_method,
    }


# ---------------------------------------------------------------------------
# Official scoring formula (per the WxChallenge Rules, 2024-08-12 version - it may change each season, so
# compare it against the latest rules at the start of every season)
# ---------------------------------------------------------------------------

def _precip_error_points(forecast_in: float, observed_in: float) -> float:
    """
    Precipitation error score. Tiered scoring by range per the rules:
        0.00-0.10 in : 0.4 points per 0.01
        0.11-0.25 in : 0.3 points per 0.01
        0.26-0.50 in : 0.2 points per 0.01
        above 0.50 in : 0.1 points per 0.01
    An error that spans several ranges is computed by splitting it across each range it covers (verified against the rules' examples).
    """
    fc_cents = _round_half_up(forecast_in * 100)
    obs_cents = _round_half_up(observed_in * 100)
    lo, hi = sorted([fc_cents, obs_cents])

    total = 0.0
    for cent in range(lo + 1, hi + 1):
        if cent <= 10:
            rate = 0.4
        elif cent <= 25:
            rate = 0.3
        elif cent <= 50:
            rate = 0.2
        else:
            rate = 0.1
        total += rate
    return round(total, 2)


def wxchallenge_score(
    fc_high_F: float,
    fc_low_F: float,
    fc_wind_kt: float,
    fc_precip_in: float,
    obs_high_F: float,
    obs_low_F: float,
    obs_wind_kt: float,
    obs_precip_in: float,
) -> dict:
    """
    Computes the official rules' daily raw score as-is.
        - Temperature: 1 point per 1°F difference (high + low summed)
        - Wind: 0.5 points per 1 knot difference
        - Precipitation: the tiered function above
    The 'total' in the return value is that day's raw score (lower is better).
    """
    temp_points = abs(_round_half_up(fc_high_F) - _round_half_up(obs_high_F)) + abs(
        _round_half_up(fc_low_F) - _round_half_up(obs_low_F)
    )
    wind_points = abs(_round_half_up(fc_wind_kt) - _round_half_up(obs_wind_kt)) * 0.5
    precip_points = _precip_error_points(fc_precip_in, obs_precip_in)

    return {
        "temp_points": temp_points,
        "wind_points": wind_points,
        "precip_points": precip_points,
        "total": round(temp_points + wind_points + precip_points, 2),
    }


def record_forecast(conn, icao, date_str, parameter, raw_value, adjusted_value):
    conn.execute(
        """
        INSERT INTO forecasts (icao, date, parameter, raw_model_value, adjusted_value, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(icao, date, parameter) DO UPDATE SET
            raw_model_value=excluded.raw_model_value,
            adjusted_value=excluded.adjusted_value,
            recorded_at=excluded.recorded_at
        """,
        (icao, date_str, parameter, raw_value, adjusted_value, datetime.now().isoformat()),
    )
    conn.commit()


def record_observation(conn, icao, date_str, parameter, observed_value):
    conn.execute(
        """
        INSERT INTO observations (icao, date, parameter, observed_value, recorded_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(icao, date, parameter) DO UPDATE SET
            observed_value=excluded.observed_value,
            recorded_at=excluded.recorded_at
        """,
        (icao, date_str, parameter, observed_value, datetime.now().isoformat()),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_setup(args):
    lat, lon = get_station_coords(args.icao)
    info = get_gridpoint_office(lat, lon)
    print(f"{args.icao}: lat={lat:.3f}, lon={lon:.3f}")
    print(f"NWS office={info['office']}, gridX={info['gridX']}, gridY={info['gridY']}")
    print("This information is looked up again automatically each time, so there is no need to store it separately.")


def cmd_skill(args):
    """Compare recent accuracy (MAE, bias) per source (nbm/gfs_mos/nbs_mos) on two bases: station-specific and global."""
    conn = init_db()
    sources = ["nbm", "gfs_mos", "nbs_mos", "usl", "hrrr", "ecmwf", "icon", "gem", "mix", "mixwind", "ens_opt", "pop_opt", "gfs_mos_exp", "nbs_mos_exp", "rad_low", "blend", "blend_robust", "blend_mean", "blend_median", "blend_nodedupe"]
    params = ["high_F", "low_F", "wind_kt", "precip_in"]

    print(f"=== Accuracy over the last {args.lookback} days for {args.icao} only ===")
    station_rows = []
    for param in params:
        for source in sources:
            stat = compute_group_stats(conn, source, param, args.lookback, icao=args.icao)
            if stat is not None:
                bias, mae, n = stat
                station_rows.append(
                    {"parameter": param, "source": source, "n": n, "bias": round(bias, 2), "mae": round(mae, 2)}
                )
    if station_rows:
        print(pd.DataFrame(station_rows).to_string(index=False))
    else:
        print(f"There are no verified records for {args.icao} alone yet. (Region/global statistics are being used in the forecast instead.)")

    print(f"\n=== Accuracy over the last {args.lookback} days, all stations combined (global) ===")
    global_rows = []
    for param in params:
        for source in sources:
            stat = compute_group_stats(conn, source, param, args.lookback)
            if stat is not None:
                bias, mae, n = stat
                global_rows.append(
                    {"parameter": param, "source": source, "n": n, "bias": round(bias, 2), "mae": round(mae, 2)}
                )
    if not global_rows:
        print("No station has any verified records yet. Repeat forecast -> verify a few times.")
        return

    print(pd.DataFrame(global_rows).to_string(index=False))
    print(
        "\n[How to read] A smaller MAE means more accurate. The fewer station samples there are, the more the forecast "
        f"automatically shrinks toward region (same forecast office) and global statistics "
        f"(station_k={STATION_SHRINK_K}, region_k={REGION_SHRINK_K}) - this is not a hard switch that flips only after a certain sample count; "
        "instead, the station's share grows gradually as samples accumulate."
    )


def _combine_usl_runs(usl12_df: pd.DataFrame, usl22_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combines USL12Z/USL22Z into a single 'usl' source. If both exist for the same date, the run "issued later in actual time"
    is preferred, and any gaps in that run are filled with values from the other run.
    (It used to always prefer 22Z, so yesterday's 22Z run could take priority over today's 12Z run.)
    """
    fields = ["high_F", "low_F", "wind_kt", "precip_in"]

    def normalize(df, tag):
        if df.empty:
            return df
        return df.rename(columns={f"mos_{tag}_{f}": f"mos_usl_{f}" for f in fields})

    frames = [f for f in (normalize(usl12_df, "usl12"), normalize(usl22_df, "usl22")) if not f.empty]
    if not frames:
        return pd.DataFrame()
    cat = pd.concat(frames, ignore_index=True)
    if "run_dt" in cat.columns:
        cat = cat.sort_values("run_dt")          # oldest run -> newest run
    out = cat.groupby("date", as_index=False).last()   # per date, "the newest run's non-empty values"
    return out.drop(columns=["run_dt"], errors="ignore")


def cmd_forecast(args):
    conn = init_db()
    lat, lon = get_station_coords(args.icao)
    info = get_gridpoint_office(lat, lon)

    print(f"[1/4] Fetching NBM for {args.icao}...")
    try:
        nbm = get_nbm_daily_values(info["office"], info["gridX"], info["gridY"])
    except requests.HTTPError as e:
        print(f"  NBM request failed (skipped): {e}")
        nbm = pd.DataFrame()

    print(f"[2/4] Fetching GFS MOS for {args.icao}...")
    try:
        gfs_mos = get_mos_daily_values(args.icao, "GFS")
    except requests.HTTPError as e:
        print(f"  GFS MOS request failed (skipped): {e}")
        gfs_mos = pd.DataFrame()

    print(f"[3/4] Fetching NBS MOS for {args.icao}...")
    try:
        nbs_mos = get_mos_daily_values(args.icao, "NBS")
    except requests.HTTPError as e:
        print(f"  NBS MOS request failed (skipped): {e}")
        nbs_mos = pd.DataFrame()

    print(f"[4/4] Fetching USL for {args.icao}...")
    usl12 = get_usl_daily_values(args.icao, 12)
    usl22 = get_usl_daily_values(args.icao, 22)
    usl = _combine_usl_runs(usl12, usl22)
    for rh in (12, 22):
        print(f"  USL{rh}Z: {_USL_STATUS.get(rh, '-')}")
    if not args.include_started:
        for rh in (12, 22):
            lab = _USL_LABEL.get(rh)
            if lab and lead_hours_for(lab) < 0:
                print(f"    -> USL{rh}Z is a run for a date that has already started ({lab}), so it is excluded from blending. "
                      f"(Today's {rh}Z run appears after UTC {rh}:00 plus the publishing delay)")
        if not usl.empty:
            usl = usl[usl["date"].map(lambda d: lead_hours_for(d) >= 0)].reset_index(drop=True)
    base_dates = set()
    for _df in (nbm, gfs_mos, nbs_mos):
        if not _df.empty and "date" in _df.columns:
            base_dates |= set(_df["date"].astype(str))
    if not usl.empty and base_dates:
        dropped = sorted(set(usl["date"].astype(str)) - base_dates)
        if dropped:
            print(f"  [Note] USL date(s) {dropped} are not among the NBM/MOS forecast dates, so they are excluded (e.g. already past)")
        usl = usl[usl["date"].astype(str).isin(base_dates)].reset_index(drop=True)
    if usl.empty:
        print("  USL: no usable data -> excluded from this blend")
    else:
        print(f"  USL: dates used for blending {', '.join(usl['date'].astype(str))} (only the next 1 day is provided)")

    # --- Additional Open-Meteo models (HRRR/ECMWF/ICON/GEM) ---
    om_sources = [x.strip().lower() for x in (args.models or "").split(",") if x.strip()]
    use_mix = "mix" in om_sources
    use_mixwind = "mixwind" in om_sources
    om_sources = [x for x in om_sources if x in OM_MODELS]
    om_frames = []
    if use_mixwind:
        print("[+] Estimating mixed-layer wind (925/850hPa)...")
        mw_df = get_mix_wind_values(lat, lon)
        print(f"  mixwind: {_OM_STATUS.get('mixwind', '-')}")
        if not mw_df.empty:
            if base_dates:
                mw_df = mw_df[mw_df["date"].astype(str).isin(base_dates)].reset_index(drop=True)
            if not mw_df.empty:
                om_frames.append(mw_df)
    if use_mix:
        print("[+] Computing mixed-layer (925/850hPa -> surface) high temperature...")
        mix_df = get_mix_high_values(lat, lon)
        print(f"  mix: {_OM_STATUS.get('mix', '-')}")
        if not mix_df.empty:
            if base_dates:
                mix_df = mix_df[mix_df["date"].astype(str).isin(base_dates)].reset_index(drop=True)
            if not mix_df.empty:
                om_frames.append(mix_df)
    if om_sources:
        print(f"[+] Fetching additional Open-Meteo models: {', '.join(om_sources)}")
        for src in om_sources:
            df = get_om_model_values(lat, lon, src)
            print(f"  {src}: {_OM_STATUS.get(src, '-')}")
            if not df.empty:
                if base_dates:
                    df = df[df["date"].astype(str).isin(base_dates)].reset_index(drop=True)
                if not df.empty:
                    om_frames.append(df)

    # --- Ensemble (for uncertainty + precipitation scoring optimization) ---
    ens_pool = {}
    if True:
        print("[+] Fetching ensembles (GEFS/ECMWF ENS)...")
        ens_pool = get_ensemble_daily_members(lat, lon)
        for name in OM_ENSEMBLE_MODELS:
            print(f"  {name}: {_OM_STATUS.get(name, '-')}")

    night = {}
    if args.rad_low != "off":
        night = get_night_conditions(lat, lon)
        print(f"  Radiative cooling inputs (night cloud/wind): {_OM_STATUS.get('rad', '-')}")

    if nbm.empty and gfs_mos.empty and nbs_mos.empty and usl.empty and not om_frames:
        print("Could not get guidance from any source. Please check the ICAO code.")
        return

    # region: stations under the same NWS forecast office (gridId) are assumed to have similar terrain/climate,
    # so it is used as a group key that can be reused even for a new station with too few station samples
    region = info["office"]

    # Merge the four sources by date (some may be entirely empty and lack even a 'date' column, so guard against that)
    frames = [df for df in (nbm, gfs_mos, nbs_mos, usl, *om_frames) if not df.empty and "date" in df.columns]
    if not frames:
        print("The fetched data has no valid date information.")
        return
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="date", how="outer")
    merged = merged.sort_values("date").reset_index(drop=True)

    # Map each source's original column names per parameter
    source_cols = {
        "high_F": {
            "nbm": "nbm_high_F", "gfs_mos": "mos_gfs_high_F",
            "nbs_mos": "mos_nbs_high_F", "usl": "mos_usl_high_F",
        },
        "low_F": {
            "nbm": "nbm_low_F", "gfs_mos": "mos_gfs_low_F",
            "nbs_mos": "mos_nbs_low_F", "usl": "mos_usl_low_F",
        },
        "wind_kt": {
            "nbm": "nbm_peak_wind_kt", "gfs_mos": "mos_gfs_wind_kt",
            "nbs_mos": "mos_nbs_wind_kt", "usl": "mos_usl_wind_kt",
        },
        "precip_in": {
            "nbm": "nbm_precip_in", "gfs_mos": "mos_gfs_precip_in",
            "nbs_mos": "mos_nbs_precip_in", "usl": "mos_usl_precip_in",
        },
    }

    if use_mix:
        source_cols["high_F"]["mix"] = "om_mix_high_F"
    if use_mixwind:
        source_cols["wind_kt"]["mixwind"] = "om_mixwind_wind_kt"
    for src in om_sources:
        for param, suffix in (("high_F", "high_F"), ("low_F", "low_F"), ("wind_kt", "wind_kt"), ("precip_in", "precip_in")):
            source_cols[param][src] = f"om_{src}_{suffix}"

    if not args.include_started:
        before = len(merged)
        merged = merged[merged["date"].map(lambda d: lead_hours_for(d) >= 0)].reset_index(drop=True)
        if before - len(merged):
            print(f"[Note] Excluded {before - len(merged)} wx day(s) that have already started or ended "
                  "(use --include-started to see them)")
    pcal = load_precip_calibration(conn) if not args.no_precip_cal else {
        "n": 0, "ens_col": "p_ens01", "ens_th": 0.01, "platt": None, "info": ["Automatic precipitation calibration is off (--no-precip-cal)"]}
    print(f"\n=== Final combined forecast (weighted blend based on the last {args.lookback} days of track record) ===")
    for line in pcal["info"]:
        print(f"  [Precip probability calibration] {line}")
    if not args.no_dedupe:
        print("  (Same-family sources are down-weighted to reduce double-counting / wind uses ratio correction / turn off the dedupe correction with --no-dedupe)")

    for _, row in merged.iterrows():
        date_str = row["date"]
        month = int(date_str.split("-")[1])
        lb = lead_bucket_for(date_str)
        lh = lead_hours_for(date_str)
        print(f"\n--- {date_str} (lead {lh:.0f} h, bucket {lb}) ---")
        final_values = {}
        raw_means = {}
        for param, col_map in source_cols.items():
            source_values = {}
            for source, col in col_map.items():
                val = row.get(col) if col in merged.columns else None
                if val is not None and not pd.isna(val):
                    source_values[source] = float(val)
                    # Record each source's raw value so per-source accuracy can be tracked after verify later
                    record_source_forecast(
                        conn, args.icao, date_str, source, param, float(val),
                        region=region, month=month,
                    )

            if not source_values:
                continue

            blended, details = blend_sources(
                conn, args.icao, region, month, param, source_values, args.lookback,
                lead_bucket=lb, blend_mode=args.blend_mode, dedupe=not args.no_dedupe,
            )
            if param != "precip_in" and not args.no_variants:
                record_blend_variants(conn, args.icao, region, month, date_str, param, source_values,
                                      args.lookback, lb)
            if param in ("high_F", "low_F", "wind_kt"):
                blended = float(_round_half_up(blended))  # finalize temperature/wind as integers
            else:
                blended = round(blended, 2)  # precipitation to 2 decimals to match the rules' unit (0.01in)
            final_values[param] = blended
            _kept = [d["raw"] for d in details if not d.get("outlier")] or list(source_values.values())
            raw_means[param] = sum(_kept) / len(_kept)  # sources excluded as outliers are left out of the warning baseline

            parts = []
            for d in details:
                if d["mae"] is None:
                    skill = "no track record"
                elif d.get("mode") == "ratio":
                    skill = f"MAE={d['mae']:.2f},n≈{d['n']:.1f},ratio={d['raw_bias']:.2f}→applied x{d['bias']:.2f}"
                else:
                    skill = f"MAE={d['mae']:.2f},n≈{d['n']:.1f},bias={d['raw_bias']:+.1f}→applied {d['bias']:+.1f}"
                raw_fmt = f"{d['raw']:.2f}" if param == "precip_in" else f"{d['raw']:.1f}"
                if d.get("outlier"):
                    parts.append(f"{d['source']}={raw_fmt}[excluded as outlier]")
                else:
                    parts.append(f"{d['source']}={raw_fmt}[{skill},w={d['weight']:.2f}]")
            print(f"  {param}: {' / '.join(parts)}")
            ens_used = False
            blend_val = float(blended)
            ens_opt_val = None
            if param in ("low_F", "precip_in"):
                # Baseline for validating the candidates (rad_low, ens_opt): the blended result before the candidates are applied
                record_source_forecast(conn, args.icao, date_str, "blend", param, float(blended),
                                       region=region, month=month)
            if param == "precip_in":
                members = ens_pool.get(date_str, {}).get("precip", [])
                if len(members) >= MIN_ENS_MEMBERS_FOR_PRECIP:
                    opt, es, es_mean = optimal_precip_forecast(members)
                    ens_opt_val = opt
                    wet = sum(1 for x in members if x >= 0.01) / len(members) * 100
                    record_source_forecast(conn, args.icao, date_str, "ens_opt", param, opt,
                                           region=region, month=month)
                    print(f"    [Ensemble {len(members)} members] chance of rain {wet:.0f}%, score-optimal value {opt:.2f} "
                          f"(expected score {es:.2f}, blended value {blended:.2f})")
                    if args.precip_mode == "ens":
                        blended = opt
                        ens_used = True
                        final_values[param] = blended
                elif args.precip_mode == "ens":
                    print(f"    (Ensemble members {len(members)} < {MIN_ENS_MEMBERS_FOR_PRECIP} -> using the blended value)")
            if param == "precip_in":
                members = ens_pool.get(date_str, {}).get("precip", [])
                p_ens = (sum(1 for x in members if x >= pcal["ens_th"]) / len(members)
                         if len(members) >= MIN_ENS_MEMBERS_FOR_PRECIP else None)

                def _cell(c):
                    v = row.get(c) if c in merged.columns else None
                    return None if (v is not None and pd.isna(v)) else v

                # Record the candidate conversion (P06-weighted expected precipitation) as a source so it can be compared against the original conversion via candidates
                for _name, _col in (("gfs_mos_exp", "mos_gfs_precip_exp_in"), ("nbs_mos_exp", "mos_nbs_precip_exp_in")):
                    _v = _cell(_col)
                    if _v is not None:
                        record_source_forecast(conn, args.icao, date_str, _name, param, float(_v),
                                               region=region, month=month)

                p_nbm = _pct(_cell("nbm_pop_%"))
                p_mos_list = [_pct(_cell("mos_gfs_pop_%")), _pct(_cell("mos_nbs_pop_%"))]
                p_comb, used = combine_pop(p_nbm, p_mos_list, p_ens)
                pop_opt_val = None
                if p_comb is not None:
                    p_used = apply_platt(p_comb, *pcal["platt"]) if pcal["platt"] else p_comb
                    wet_amounts = [x for x in members if x >= WET_THRESHOLD_IN] if p_ens is not None else []
                    pop_opt_val, pop_es = pop_precip_forecast(p_used, wet_amounts, blend_val)
                    record_source_forecast(conn, args.icao, date_str, "pop_opt", param, pop_opt_val,
                                           region=region, month=month)
                    txt = ", ".join(f"{k} {v*100:.0f}%" for k, v in used.items() if v is not None)
                    cal_txt = f" -> calibrated {p_used*100:.0f}%" if pcal["platt"] else ""
                    print(f"    [PoP combination] {txt} -> P(rain) {p_comb*100:.0f}%{cal_txt} -> optimal {pop_opt_val:.2f} "
                          f"(expected score {pop_es:.2f}{', applied' if args.precip_mode == 'pop' else ', recorded as candidate only'})")
                    if args.precip_mode == "pop":
                        blended = pop_opt_val
                        ens_used = True
                        final_values[param] = blended
                elif args.precip_mode == "pop":
                    print("    (no PoP input -> keeping the blended/ensemble value)")
                log_precip(conn, args.icao, date_str, members, p_nbm,
                           used.get("mos") if p_comb is not None else None, p_comb,
                           blend_val, ens_opt_val, pop_opt_val)
            if param == "low_F" and date_str in night:
                nc = night[date_str]
                adj, why = rad_adjustment(nc["cloud"], nc["wind"])
                cand = float(_round_half_up(blended + adj))
                record_source_forecast(conn, args.icao, date_str, "rad_low", param, cand,
                                       region=region, month=month)
                mode_txt = "applied" if args.rad_low == "apply" else "recorded as candidate only"
                print(f"    [Radiative cooling] night cloud {nc['cloud']:.0f}%, wind {nc['wind']:.1f}kt -> {why}, "
                      f"adjustment {adj:+.1f} (candidate value {int(cand)}, {mode_txt})")
                if args.rad_low == "apply" and adj != 0:
                    blended = cand
                    final_values[param] = blended
            blended_fmt = f"{blended:.2f}" if param == "precip_in" else f"{int(blended)}"
            print(f"    -> final recommended value = {blended_fmt}")
            shift = blended - raw_means[param]
            if not ens_used and abs(shift) >= WARN_SHIFT.get(param, 3.0):
                print(
                    f"    ⚠ differs by {shift:+.1f} from the raw-value mean ({raw_means[param]:.1f}) - "
                    f"recommend checking the validation data (date alignment / partial-day observations) with `diag --icao {args.icao} --param {param}`"
                )

        ed = ens_pool.get(date_str)
        if ed:
            bits = []
            for key, label in (("high", "high"), ("low", "low"), ("wind", "wind")):
                sd = _std(ed[key])
                if sd is not None:
                    bits.append(f"{label} σ={sd:.1f}")
            if bits:
                print(f"  Ensemble uncertainty: {', '.join(bits)}  (larger σ = more model disagreement -> judge conservatively)")

        # Print the run-to-run trend (vs. previous runs), then save this run
        trend_lines = []
        for param, val in final_values.items():
            line = format_trend(param, val, get_trend(conn, args.icao, date_str, param))
            if line:
                trend_lines.append(line)
        if trend_lines:
            print("  [Run-to-run trend]")
            for line in trend_lines:
                print(f"    {line}")
        for param, val in final_values.items():
            record_run(conn, args.icao, date_str, param, val)

        # Also save the final values to the existing forecasts table (so the score/history commands keep working as before)
        for param, blended in final_values.items():
            record_forecast(conn, args.icao, date_str, param, raw_means[param], blended)

    if args.afd:
        print("\n=== NWS Area Forecast Discussion (AFD) ===")
        print_afd(region)

    pop_cols = [c for c in merged.columns if c.endswith("pop_%")]
    if pop_cols:
        print("\n=== Precipitation probability (for reference) ===")
        print(merged[["date"] + pop_cols].dropna(how="all", subset=pop_cols).to_string(index=False))

    print(
        "\n[Note] Each source's weight is the inverse of the MAE (mean absolute error) computed from recent verify records. "
        "The more verification records accumulate (especially 3 or more per source), the more refined the weights become. "
        "Please keep running verify consistently."
    )


def cmd_verify(args):
    """
    By default, saves the observed values computed automatically from METAR.
    If you know the official results (F6 climate report, etc.), you can override
    just those items directly with --high/--low/--wind/--precip. If you give all four, it saves immediately without any API lookup.
    """
    conn = init_db()

    overrides = {
        "high_F": args.high,
        "low_F": args.low,
        "wind_kt": args.wind,
        "precip_in": args.precip,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}

    # If you verify with automatic values before that day (06Z) has ended, partially accumulated high/low/wind/precip get saved
    # and contaminate the bias statistics -> so this is blocked by default unless all four items were given directly.
    if len(overrides) < 4 and not args.force:
        day_end = datetime.fromisoformat(args.date).replace(hour=6, tzinfo=timezone.utc) + timedelta(days=1)
        now_utc = datetime.now(timezone.utc)
        if now_utc < day_end:
            hrs = (day_end - now_utc).total_seconds() / 3600.0
            print(f"The wx day {args.date} has not ended yet (ends {day_end.strftime('%Y-%m-%d %H:%MZ')}, in about {hrs:.0f} hours).")
            print("Saving now would let partially accumulated values contaminate the bias statistics. Run it again after the day ends, or")
            print("if you still want to save, use --force; if you know the official values, give all four items (--high --low --wind --precip).")
            return

    auto = {}
    precip_method = None
    if len(overrides) < 4:  # no API call needed if all four items were given directly
        try:
            result = get_observed_minmax(args.icao, args.date, debug=args.debug)
        except requests.HTTPError as e:
            print(f"Observation data request failed: {e}")
            result = {}
        if result:
            auto = {
                "high_F": result.get("observed_high_F"),
                "low_F": result.get("observed_low_F"),
                "precip_in": result.get("observed_precip_in"),
                "wind_kt": result.get("observed_peak_wind_kt"),
            }
            precip_method = result.get("precip_method")
        elif not overrides:
            print(f"Could not find observation data for {args.date}.")
            if not args.debug:
                print("To find the cause, run it again with the --debug option.")
            print("If you know the official values, you can also enter them directly with --high --low --wind --precip.")
            return

    final = {**{k: v for k, v in auto.items() if v is not None}, **overrides}
    for param in ("high_F", "low_F", "wind_kt", "precip_in"):
        if param not in final:
            continue
        record_observation(conn, args.icao, args.date, param, final[param])
        source = "manual input" if param in overrides else "METAR auto"
        extra = f" ({precip_method})" if param == "precip_in" and param not in overrides and precip_method else ""
        print(f"Saved observed {param} for {args.date}: {final[param]}  [{source}]{extra}")

    print("\nThe bias DB has been updated. It will be reflected starting with the next forecast run.")
    if not overrides:
        print(
            "[Note] The automatic values are METAR approximations. If they differ once the official results are out, run it again for the same date with "
            "--high/--low/--wind/--precip and they will be overwritten."
        )


def cmd_history(args):
    conn = init_db()
    query = """
        SELECT f.date, f.parameter, f.raw_model_value, f.adjusted_value, o.observed_value,
               (f.raw_model_value - o.observed_value) AS raw_error,
               (f.adjusted_value - o.observed_value) AS adjusted_error
        FROM forecasts f
        LEFT JOIN observations o
          ON f.icao = o.icao AND f.date = o.date AND f.parameter = o.parameter
        WHERE f.icao = ?
        ORDER BY f.date
    """
    df = pd.read_sql_query(query, conn, params=(args.icao,))
    if df.empty:
        print("No forecasts have been recorded yet. Run forecast and verify first.")
        return

    print(df.to_string(index=False))

    verified = df.dropna(subset=["observed_value"])
    if not verified.empty:
        print("\n=== Average error per parameter (verified dates only) ===")
        summary = verified.groupby("parameter")[["raw_error", "adjusted_error"]].mean()
        print(summary)
        print(
            "\nIf the mean absolute adjusted_error is getting smaller than raw_error, "
            "it means the correction is working well."
        )


def cmd_score(args):
    """
    For a given date, scores each of the (raw model value vs. bias-corrected value) stored in the DB
    with the official scoring formula and compares them. Used to check whether the bias correction actually lowers the score.
    """
    conn = init_db()
    query = """
        SELECT f.parameter, f.raw_model_value, f.adjusted_value, o.observed_value
        FROM forecasts f
        LEFT JOIN observations o
          ON f.icao = o.icao AND f.date = o.date AND f.parameter = o.parameter
        WHERE f.icao = ? AND f.date = ?
    """
    cur = conn.execute(query, (args.icao, args.date))
    rows = {r[0]: {"raw": r[1], "adjusted": r[2], "observed": r[3]} for r in cur.fetchall()}

    required = ["high_F", "low_F", "wind_kt", "precip_in"]
    missing = [p for p in required if p not in rows or rows[p]["observed"] is None]
    if missing:
        print(
            f"To score {args.date}, forecast + verify must have all 4 items. "
            f"Missing: {missing}"
        )
        return

    raw_score = wxchallenge_score(
        rows["high_F"]["raw"], rows["low_F"]["raw"], rows["wind_kt"]["raw"], rows["precip_in"]["raw"],
        rows["high_F"]["observed"], rows["low_F"]["observed"],
        rows["wind_kt"]["observed"], rows["precip_in"]["observed"],
    )
    adj_score = wxchallenge_score(
        rows["high_F"]["adjusted"], rows["low_F"]["adjusted"],
        rows["wind_kt"]["adjusted"], rows["precip_in"]["adjusted"],
        rows["high_F"]["observed"], rows["low_F"]["observed"],
        rows["wind_kt"]["observed"], rows["precip_in"]["observed"],
    )

    print(f"=== Official scoring result for {args.date} ===")
    print(f"  [Raw model value as-is]   temp={raw_score['temp_points']}  wind={raw_score['wind_points']}  "
          f"precip={raw_score['precip_points']}  total={raw_score['total']}")
    print(f"  [My bias-corrected forecast]   temp={adj_score['temp_points']}  wind={adj_score['wind_points']}  "
          f"precip={adj_score['precip_points']}  total={adj_score['total']}")
    diff = raw_score["total"] - adj_score["total"]
    if diff > 0:
        print(f"\n  → The bias correction scored {diff:.2f} points lower (= better).")
    elif diff < 0:
        print(f"\n  → This time the raw model value was better by {abs(diff):.2f} points. (As it accumulates, the bias will be re-adjusted.)")
    else:
        print("\n  → Both received the same score.")


def _strip_number(value) -> float:
    """Extract just the number from strings like '87°F', '10 kts', '0.23\"' and convert it to a float."""
    if value is None:
        return None
    m = re.search(r"-?\d+\.?\d*", str(value))
    return float(m.group()) if m else None


from html.parser import HTMLParser

# Reason for the last USL lookup result (so forecast can show the cause of a failure on screen)
_USL_STATUS = {}
_USL_LABEL = {}  # run_hour -> the wx day label that run forecasts


class _TableParser(HTMLParser):
    """Parse <table> into lists of cell text using only the standard library, so it works without lxml/html5lib."""

    def __init__(self):
        super().__init__()
        self.tables, self._row, self._cell, self._in_cell = [], None, [], False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._in_cell, self._cell = True, []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._in_cell:
            self._row.append(" ".join("".join(self._cell).split()))
            self._in_cell = False
        elif tag == "tr" and self._row is not None and self.tables:
            if self._row:
                self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)


_MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def _usl_label_from_table(rows, run_date):
    """
    Extract the wx day label (YYYY-MM-DD) from a cell such as '30 SEP 0600' in the first data row. Returns None on failure.
    The USL site sometimes prints the wrong month when the month rolls over (e.g. it writes October 1 as '01 SEP'),
    so the month/year are not trusted; only the day-of-month is read, and the date with that same day within run date to +2 days is chosen.
    """
    for r in rows[1:4]:
        m = re.match(r"(\d{1,2})\s+[A-Za-z]{3}", r[0]) if r else None
        if not m:
            continue
        day = int(m.group(1))
        for k in range(0, 3):
            d = run_date + timedelta(days=k)
            if d.day == day:
                return d.isoformat()
    return None


def get_usl_daily_values(icao: str, run_hour: int, debug: bool = False) -> pd.DataFrame:
    """
    Parses the daily summary (Max Temp/Min Temp/Max Wind/
    Total Precip) of the USL model (private, NanoWeather-based) at microclimates.org. run_hour is 12 or 22 (USL runs only twice, 1200Z and 2200Z).
    Tries the most recent run page first and, if it is not there yet (404), steps back one day at a time for up to 3 attempts (no publishing-delay margin).
    The date label is read from the first row of the page ('30 SEP 0600'); if it cannot be read, it falls back to run date + 1 day.
    The reason for any failure is left in _USL_STATUS[run_hour].
    """
    # Do not allow a publishing-delay margin (buffer); try "the most recent run as of right now" right away.
    # (Previously, the run page was not even attempted until run time + 2 hours, so a run that was
    #  already posted on the site was not picked up.) If it is not posted yet (404), step back one day at a time, up to 3 attempts.
    base = _most_recent_run_time(run_hour, buffer_hours=0).date()
    r = None
    run_date = base
    tried = []
    for back in (0, 1, 2):
        run_date = base - timedelta(days=back)
        url = (f"http://www.microclimates.org/forecast/{icao}/"
               f"{run_date.strftime('%Y%m%d')}_{run_hour:02d}.html")
        if debug:
            print(f"[debug][USL{run_hour}Z] request URL: {url}")
        try:
            r = requests.get(url, timeout=20)
        except requests.RequestException as e:
            _USL_STATUS[run_hour] = f"request failed: {e}"
            return pd.DataFrame()
        tried.append(f"{run_date.strftime('%m/%d')}={r.status_code}")
        if debug:
            print(f"[debug][USL{run_hour}Z] HTTP status code: {r.status_code}")
        if r.status_code == 200:
            break
    if r is None or r.status_code != 200:
        _USL_STATUS[run_hour] = f"page not found (tried: {', '.join(tried)}; last URL {url})"
        return pd.DataFrame()
    fallback_note = f" [latest run not yet posted: {', '.join(tried)}]" if len(tried) > 1 else ""

    parser = _TableParser()
    parser.feed(r.text)
    tables = [t for t in parser.tables if t]

    summary = None
    for t in reversed(tables):
        if any("max temp" in c.lower() for c in t[0]):
            summary = t
            break
    if summary is None or len(summary) < 2:
        _USL_STATUS[run_hour] = f"summary table (Max Temp) not found ({len(tables)} tables, {url})"
        if debug:
            print(f"[debug][USL{run_hour}Z] first row of each table: {[t[0] for t in tables]}")
        return pd.DataFrame()

    header = [c.lower() for c in summary[0]]
    row = summary[1]

    def get_col(name):
        for i, h in enumerate(header):
            if name in h and i < len(row):
                return row[i]
        return None

    if debug:
        print(f"[debug][USL{run_hour}Z] summary table: {dict(zip(summary[0], row))}")

    high = _strip_number(get_col("max temp"))
    low = _strip_number(get_col("min temp"))
    wind = _strip_number(get_col("max wind"))
    precip = _strip_number(get_col("total precip"))

    label_date = None
    if tables and summary is not tables[0]:
        label_date = _usl_label_from_table(tables[0], run_date)
    if label_date is None:
        label_date = (run_date + timedelta(days=1)).isoformat()

    _USL_STATUS[run_hour] = f"OK ({run_date} {run_hour}Z run -> {label_date}){fallback_note}"
    _USL_LABEL[run_hour] = label_date
    run_dt = datetime(run_date.year, run_date.month, run_date.day, run_hour, tzinfo=timezone.utc).isoformat()
    tag = f"usl{run_hour}"
    return pd.DataFrame(
        [
            {
                "date": label_date,
                "run_dt": run_dt,
                f"mos_{tag}_high_F": high,
                f"mos_{tag}_low_F": low,
                f"mos_{tag}_wind_kt": wind,
                f"mos_{tag}_precip_in": precip,
            }
        ]
    )


# ---------------------------------------------------------------------------
# Open-Meteo: additional deterministic models (HRRR/ECMWF/ICON/GEM) + ensembles (GEFS/ECMWF ENS)
# ---------------------------------------------------------------------------

OM_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OM_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"

# Internal source name -> Open-Meteo model id
OM_MODELS = {
    "hrrr": "gfs_hrrr",
    "ecmwf": "ecmwf_ifs025",
    "icon": "icon_seamless",
    "gem": "gem_seamless",
}
DEFAULT_OM_SOURCES = ["hrrr", "ecmwf", "icon", "mix", "mixwind"]
# Ensembles: internal name -> Open-Meteo ensemble model id
OM_ENSEMBLE_MODELS = {"gefs": "gfs025", "ecmwf_ens": "ecmwf_ifs025"}
# New sources that get a warm-up (starting at half weight) until a track record accumulates
WARMUP_SOURCES = {"usl", "hrrr", "ecmwf", "icon", "gem", "mix", "mixwind"}
MIN_ENS_MEMBERS_FOR_PRECIP = 20

# Status messages (so forecast can show the cause of a failure)
_OM_STATUS = {}

_OM_HOURLY = "temperature_2m,wind_speed_10m,precipitation"
_OM_UNITS = {
    "temperature_unit": "fahrenheit",
    "wind_speed_unit": "kn",
    "precipitation_unit": "inch",
    "timezone": "UTC",
}


def _om_get(url: str, params: dict) -> dict:
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def _om_series(hourly: dict, var: str) -> dict:
    """
    From the hourly dictionary, return every time series whose key starts with var, as {key: list of values}.
    (For cases where a model/member is appended as a suffix: temperature_2m_member01, precipitation_gfs_hrrr, etc.)
    """
    return {k: v for k, v in hourly.items() if k != "time" and (k == var or k.startswith(var + "_"))}


def _daily_from_hourly(times: list, temps, winds, precips) -> pd.DataFrame:
    """
    Aggregate hourly values into WxChallenge days (06Z-06Z). Only days with all 24 hours filled are used
    (a partial day's min/max is misleading, so it is discarded).
      - high/low/wind: take the instantaneous value at time t over the window [06Z, 06Z next day) as max/min/max
      - precip: Open-Meteo precipitation is the "sum over the preceding hour", so it is assigned to the window (06Z, 06Z next day]
    """
    rows = {}
    for i, t in enumerate(times):
        dt = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
        day = wx_day_label(dt)
        d = rows.setdefault(day, {"t": [], "w": [], "p": []})
        if temps is not None and temps[i] is not None:
            d["t"].append(temps[i])
        if winds is not None and winds[i] is not None:
            d["w"].append(winds[i])
        if precips is not None and precips[i] is not None:
            pday = wx_day_label(dt - timedelta(hours=1))
            rows.setdefault(pday, {"t": [], "w": [], "p": []})["p"].append(precips[i])
    out = []
    for day, d in sorted(rows.items()):
        rec = {"date": day}
        if len(d["t"]) == 24:
            rec["high_F"], rec["low_F"] = max(d["t"]), min(d["t"])
        if len(d["w"]) == 24:
            rec["wind_kt"] = max(d["w"])
        if len(d["p"]) == 24:
            rec["precip_in"] = round(sum(d["p"]), 3)
        if len(rec) > 1:
            out.append(rec)
    return pd.DataFrame(out)


def get_om_model_values(lat: float, lon: float, source: str, forecast_days: int = 7) -> pd.DataFrame:
    """
    Fetch one Open-Meteo deterministic model and aggregate it into daily high/low/wind/precip.
    Columns: date, om_<source>_high_F / _low_F / _wind_kt / _precip_in
    (Requests are sent separately for each model so that if one model fails, the others still survive)
    """
    model = OM_MODELS[source]
    params = {
        "latitude": lat, "longitude": lon, "hourly": _OM_HOURLY,
        "models": model, "forecast_days": forecast_days, **_OM_UNITS,
    }
    try:
        data = _om_get(OM_FORECAST_URL, params)
    except (requests.RequestException, ValueError) as e:
        _OM_STATUS[source] = f"request failed: {e}"
        return pd.DataFrame()
    h = data.get("hourly") or {}
    times = h.get("time")
    if not times:
        _OM_STATUS[source] = "no hourly.time in the response"
        return pd.DataFrame()

    def first(var):
        s = _om_series(h, var)
        if not s:
            return None
        return s.get(var) or next(iter(s.values()))

    df = _daily_from_hourly(times, first("temperature_2m"), first("wind_speed_10m"), first("precipitation"))
    if df.empty:
        _OM_STATUS[source] = "no complete day (24 hours) of data"
        return pd.DataFrame()
    df = df.rename(columns={c: f"om_{source}_{c}" for c in df.columns if c != "date"})
    _OM_STATUS[source] = f"OK ({model}, {len(df)} days)"
    return df


def get_ensemble_daily_members(lat: float, lon: float, forecast_days: int = 7) -> dict:
    """
    Aggregate one day at a time for each GEFS/ECMWF ENS member and
      {date: {"high": [member values...], "low": [...], "wind": [...], "precip": [...]}}
    is returned (the members of the two ensembles are merged into one pool).
    """
    pool = {}
    for name, model in OM_ENSEMBLE_MODELS.items():
        params = {
            "latitude": lat, "longitude": lon, "hourly": _OM_HOURLY,
            "models": model, "forecast_days": forecast_days, **_OM_UNITS,
        }
        try:
            data = _om_get(OM_ENSEMBLE_URL, params)
        except (requests.RequestException, ValueError) as e:
            _OM_STATUS[name] = f"request failed: {e}"
            continue
        h = data.get("hourly") or {}
        times = h.get("time")
        if not times:
            _OM_STATUS[name] = "no hourly.time in the response"
            continue
        temps = _om_series(h, "temperature_2m")
        winds = _om_series(h, "wind_speed_10m")
        precs = _om_series(h, "precipitation")
        member_keys = sorted(precs.keys())
        n_members = 0
        for k in member_keys:
            suffix = k[len("precipitation"):]
            df = _daily_from_hourly(times, temps.get("temperature_2m" + suffix),
                                    winds.get("wind_speed_10m" + suffix), precs[k])
            if df.empty:
                continue
            n_members += 1
            for _, r in df.iterrows():
                d = pool.setdefault(r["date"], {"high": [], "low": [], "wind": [], "precip": []})
                for key, col in (("high", "high_F"), ("low", "low_F"), ("wind", "wind_kt"), ("precip", "precip_in")):
                    if col in r and not pd.isna(r[col]):
                        d[key].append(float(r[col]))
        _OM_STATUS[name] = f"OK ({model}, {n_members} members)" if n_members else "no member aggregation results"
    return pool


def _std(xs):
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def optimal_precip_forecast(members: list) -> tuple:
    """
    From the distribution of the ensemble members' daily precipitation, find the forecast value (in 0.01in units) that minimizes the "official scoring expected score".
    Since the scoring function is the absolute difference of a cumulative cost C(x) (|C(f)-C(o)|, with C monotonically increasing), the optimal solution is effectively
    near the median of the member distribution, but an exhaustive search is used to reflect discrete rounding and tier rates exactly.
    Returns: (optimal forecast value in, its expected score, the expected score of forecasting the mean)
    """
    if not members:
        return None, None, None
    obs_cents = [_round_half_up(max(m, 0.0) * 100) for m in members]
    top = max(obs_cents)

    def rate(cent):
        return 0.4 if cent <= 10 else 0.3 if cent <= 25 else 0.2 if cent <= 50 else 0.1

    cum = [0.0] * (top + 1)
    for c in range(1, top + 1):
        cum[c] = cum[c - 1] + rate(c)

    def exp_score(f):
        return sum(abs(cum[min(f, top)] - cum[o]) for o in obs_cents) / len(obs_cents)

    best_f, best_s = 0, exp_score(0)
    for f in range(1, top + 1):
        s = exp_score(f)
        if s < best_s - 1e-12:
            best_f, best_s = f, s
    mean_f = min(_round_half_up(sum(members) / len(members) * 100), top)
    return best_f / 100.0, best_s, exp_score(mean_f)


def cmd_ens(args):
    """Print ensemble uncertainty (spread) and the score-optimal precipitation value by date."""
    lat, lon = get_station_coords(args.icao)
    pool = get_ensemble_daily_members(lat, lon)
    for name in OM_ENSEMBLE_MODELS:
        print(f"  {name}: {_OM_STATUS.get(name, '-')}")
    if not pool:
        print("Could not get ensemble data.")
        return
    for date_str in sorted(pool):
        d = pool[date_str]
        print(f"\n--- {date_str} ---")
        for key, label in (("high", "high_F"), ("low", "low_F"), ("wind", "wind_kt")):
            v = d[key]
            if v:
                sd = _std(v)
                print(f"  {label}: mean {sum(v)/len(v):.1f}  σ={sd:.1f}  range {min(v):.0f}~{max(v):.0f}  (members {len(v)})"
                      if sd is not None else f"  {label}: {v[0]:.1f}")
        p = d["precip"]
        if p:
            opt, es, es_mean = optimal_precip_forecast(p)
            wet = sum(1 for x in p if x >= 0.01) / len(p) * 100
            sp = sorted(p)
            med = sp[len(sp) // 2]
            print(f"  precip_in: {len(p)} members, chance of rain (≥0.01) {wet:.0f}%, mean {sum(p)/len(p):.2f}, median {med:.2f}, max {max(p):.2f}")
            print(f"    -> score-optimal forecast = {opt:.2f} (expected score {es:.2f} / {es_mean:.2f} if the mean were used)")



# ---------------------------------------------------------------------------
# A "mixed-layer (mix) high temperature" source made by adiabatically mixing the 925/850hPa temperature down to the surface
# ---------------------------------------------------------------------------

MIX_MODELS = ["ecmwf_ifs025", "gfs_global"]  # tried in order; the first one that succeeds is used
MIX_MIN_SFC_GAP_HPA = 30       # surface pressure must exceed that pressure level by at least this much for the level to be used (protects high-elevation sites)
MIX_AFTERNOON_SOLAR_HOURS = (11, 19)  # afternoon heating window in local solar time
BIAS_CAP_MULT = {"mix": 2.0}   # mix has a large structural bias, so its correction cap is allowed to be 2x


def get_mix_high_values(lat: float, lon: float, forecast_days: int = 7) -> pd.DataFrame:
    """
    Classic high-temperature technique: the value obtained by bringing the 925hPa (or 850hPa if unavailable) temperature down dry-adiabatically to the surface pressure
    is an approximate upper bound for the high under "full mixing". T_sfc = T_lvl * (p_sfc / p_lvl)^0.2857 (Kelvin).
    The maximum of the hourly values within 11-19 local solar time is used as that day's mix high.
    On cloudy or humid days full mixing does not occur and this tends to overestimate, so bias correction/weights
    adjust automatically from the track record (it is a new source, so it starts with warm-up weights).
    Columns: date, om_mix_high_F
    """
    last_err = "no model tried"
    for model in MIX_MODELS:
        params = {
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_925hPa,temperature_850hPa,surface_pressure",
            "models": model, "forecast_days": forecast_days, "timezone": "UTC",
        }
        try:
            data = _om_get(OM_FORECAST_URL, params)
        except (requests.RequestException, ValueError) as e:
            last_err = f"{model} request failed: {e}"
            continue
        h = data.get("hourly") or {}
        times = h.get("time")
        if not times:
            last_err = f"{model}: no hourly.time in the response"
            continue

        def first(var):
            s = _om_series(h, var)
            return (s.get(var) or next(iter(s.values()))) if s else None

        t925, t850, psfc = first("temperature_925hPa"), first("temperature_850hPa"), first("surface_pressure")
        if psfc is None or (t925 is None and t850 is None):
            last_err = f"{model}: no pressure-level temperature / surface pressure variables"
            continue

        by_day = {}
        for i, t in enumerate(times):
            dt = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
            solar_hour = (dt.hour + lon / 15.0) % 24
            if not (MIX_AFTERNOON_SOLAR_HOURS[0] <= solar_hour <= MIX_AFTERNOON_SOLAR_HOURS[1]):
                continue
            p = psfc[i]
            if p is None:
                continue
            for lvl, series in ((925, t925), (850, t850)):
                if series is None or series[i] is None or p - lvl < MIX_MIN_SFC_GAP_HPA:
                    continue
                tk = series[i] + 273.15
                t_sfc_c = tk * (p / lvl) ** 0.2857 - 273.15
                by_day.setdefault(wx_day_label(dt), []).append(t_sfc_c * 9 / 5 + 32)
                break
        rows = [{"date": d, "om_mix_high_F": round(max(v), 1)} for d, v in sorted(by_day.items()) if len(v) >= 6]
        if rows:
            _OM_STATUS["mix"] = f"OK ({model}, {len(rows)} days)"
            return pd.DataFrame(rows)
        last_err = f"{model}: not enough valid values in the afternoon hours"
    _OM_STATUS["mix"] = last_err
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Run-to-run trend: each time a forecast is run, save the final values and show the change versus previous runs
# ---------------------------------------------------------------------------

TREND_MIN_GAP_HOURS = 3.0


def record_run(conn, icao, date_str, param, value):
    conn.execute(
        "INSERT INTO forecast_runs (icao, date, parameter, value, run_at) VALUES (?, ?, ?, ?, ?)",
        (icao, date_str, param, float(value), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()


def get_trend(conn, icao, date_str, param, now=None, max_runs=3):
    """
    For the same date/parameter, return the (hours ago, value) of previous runs, newest first.
    Only runs at least TREND_MIN_GAP_HOURS apart are picked; repeated runs within the same time window are ignored.
    """
    now = now or datetime.now(timezone.utc)
    rows = conn.execute(
        "SELECT run_at, value FROM forecast_runs WHERE icao=? AND date=? AND parameter=? ORDER BY run_at DESC",
        (icao, date_str, param),
    ).fetchall()
    kept, last_t = [], now
    for run_at, value in rows:
        t = datetime.fromisoformat(run_at)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        if (last_t - t).total_seconds() / 3600.0 >= TREND_MIN_GAP_HOURS:
            kept.append(((now - t).total_seconds() / 3600.0, value))
            last_t = t
            if len(kept) >= max_runs:
                break
    return kept


def format_trend(param, current, prev_runs):
    """A string of the form 'high_F: previous (6h ago) 88→89(+1), 30h ago 87 | steadily rising'."""
    if not prev_runs:
        return None
    fmt = (lambda v: f"{v:.2f}") if param == "precip_in" else (lambda v: f"{v:.0f}")
    parts = []
    for hrs, val in prev_runs:
        parts.append(f"{hrs:.0f}h ago {fmt(val)}({current - val:+.2f})" if param == "precip_in"
                     else f"{hrs:.0f}h ago {fmt(val)}({current - val:+.0f})")
    seq = [current] + [v for _, v in prev_runs]  # newest -> oldest
    note = ""
    if len(seq) >= 3:
        if all(seq[i] > seq[i + 1] for i in range(len(seq) - 1)):
            note = " | rising with every recent run"
        elif all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)):
            note = " | falling with every recent run"
    return f"{param}: now {fmt(current)} vs " + ", ".join(parts) + note


def cmd_trend(args):
    """Print the saved final forecast values per run, by date/item, in chronological order."""
    conn = init_db()
    df = pd.read_sql_query(
        "SELECT date, parameter, run_at, value FROM forecast_runs WHERE icao=? ORDER BY date, parameter, run_at",
        conn, params=(args.icao,),
    )
    if df.empty:
        print("No saved run records yet. Run forecast several times (with time gaps between them).")
        return
    df["run_at"] = df["run_at"].str.slice(0, 16).str.replace("T", " ")
    print(df.to_string(index=False))



# ---------------------------------------------------------------------------
# Radiational cooling candidate adjustment: record the low_F candidate value and validate it against the track record
# ---------------------------------------------------------------------------

# (cloud cover % upper bound, wind kt upper bound, adjustment °F). The first matching rule from the top applies. All are candidate rules, not yet validated.
RAD_RULES = [
    (20.0, 4.0, -3.0, "clear + nearly calm"),
    (40.0, 6.0, -1.5, "mostly clear + light wind"),
]
RAD_NIGHT_SOLAR_HOURS = (22.0, 7.0)  # local solar time 22:00 to 07:00 the next day (crosses midnight)


def get_night_conditions(lat: float, lon: float, forecast_days: int = 7) -> dict:
    """
    From Open-Meteo (best_match) hourly cloud cover/wind speed, compute the mean cloud cover (%) and mean wind speed (kt)
    for the "night" (local solar time 22-07) within each wx day (06Z-06Z).
    Returns: {date: {"cloud": %, "wind": kt, "n": number of hours}}
    """
    params = {
        "latitude": lat, "longitude": lon, "hourly": "cloud_cover,wind_speed_10m",
        "forecast_days": forecast_days, "timezone": "UTC", "wind_speed_unit": "kn",
    }
    try:
        data = _om_get(OM_FORECAST_URL, params)
    except (requests.RequestException, ValueError) as e:
        _OM_STATUS["rad"] = f"request failed: {e}"
        return {}
    h = data.get("hourly") or {}
    times = h.get("time")
    cloud = _om_series(h, "cloud_cover")
    wind = _om_series(h, "wind_speed_10m")
    if not times or not cloud or not wind:
        _OM_STATUS["rad"] = "no cloud_cover/wind_speed_10m in the response"
        return {}
    cloud = cloud.get("cloud_cover") or next(iter(cloud.values()))
    wind = wind.get("wind_speed_10m") or next(iter(wind.values()))

    by_day = {}
    lo, hi = RAD_NIGHT_SOLAR_HOURS
    for i, t in enumerate(times):
        dt = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
        sh = (dt.hour + lon / 15.0) % 24
        if not (sh >= lo or sh <= hi):
            continue
        if cloud[i] is None or wind[i] is None:
            continue
        d = by_day.setdefault(wx_day_label(dt), {"c": [], "w": []})
        d["c"].append(cloud[i])
        d["w"].append(wind[i])
    out = {
        day: {"cloud": sum(v["c"]) / len(v["c"]), "wind": sum(v["w"]) / len(v["w"]), "n": len(v["c"])}
        for day, v in by_day.items() if len(v["c"]) >= 6
    }
    _OM_STATUS["rad"] = f"OK ({len(out)} days)" if out else "not enough valid values in the night hours"
    return out


def rad_adjustment(cloud: float, wind: float) -> tuple:
    """(adjustment in °F, description). If no rule matches, (0.0, 'not applicable')."""
    for c_max, w_max, adj, label in RAD_RULES:
        if cloud <= c_max and wind <= w_max:
            return adj, label
    return 0.0, "not applicable"


# ---------------------------------------------------------------------------
# Candidate vs. baseline validation: rad_low vs blend(low_F), ens_opt vs blend(precip_in)
# ---------------------------------------------------------------------------

CANDIDATE_PAIRS = [
    ("rad_low", "blend", "low_F"),
    ("ens_opt", "blend", "precip_in"),
    ("pop_opt", "blend", "precip_in"),
    ("pop_opt", "ens_opt", "precip_in"),
    ("gfs_mos_exp", "gfs_mos", "precip_in"),
    ("nbs_mos_exp", "nbs_mos", "precip_in"),
]


def _err_points(param, fc, obs):
    if param == "precip_in":
        return _precip_error_points(fc, obs)
    return abs(_round_half_up(fc) - _round_half_up(obs))


def cmd_candidates(args):
    """Check whether a candidate rule actually lowered the score compared with the baseline (the blended result)."""
    conn = init_db()
    printed = False
    for cand, base, param in CANDIDATE_PAIRS:
        rows = conn.execute(
            """
            SELECT c.date, c.icao, c.value, b.value, o.observed_value
            FROM source_forecasts c
            JOIN source_forecasts b
              ON c.icao=b.icao AND c.date=b.date AND c.parameter=b.parameter AND b.source=?
            JOIN observations o
              ON c.icao=o.icao AND c.date=o.date AND c.parameter=o.parameter
            WHERE c.source=? AND c.parameter=?
              AND c.value IS NOT NULL AND b.value IS NOT NULL AND o.observed_value IS NOT NULL
            """,
            (base, cand, param),
        ).fetchall()
        print(f"\n=== {cand} vs {base} ({param}) ===")
        if not rows:
            print("  No verified pairs yet (verify is needed after forecast).")
            continue
        printed = True
        e_base = [_err_points(param, b, o) for _, _, _, b, o in rows]
        e_cand = [_err_points(param, c, o) for _, _, c, _, o in rows]
        n = len(rows)
        print(f"  Overall n={n}: baseline mean score {sum(e_base)/n:.2f} / candidate {sum(e_cand)/n:.2f}")
        diff_idx = [i for i, (_, _, c, b, _) in enumerate(rows) if abs(c - b) > 1e-9]
        if not diff_idx:
            print("  The candidate has not yet produced a value different from the baseline on any day.")
            continue
        k = len(diff_idx)
        b_sum = sum(e_base[i] for i in diff_idx) / k
        c_sum = sum(e_cand[i] for i in diff_idx) / k
        wins = sum(1 for i in diff_idx if e_cand[i] < e_base[i])
        losses = sum(1 for i in diff_idx if e_cand[i] > e_base[i])
        print(f"  Days with different values n={k}: baseline {b_sum:.2f} / candidate {c_sum:.2f}  (candidate wins {wins}, losses {losses}, ties {k-wins-losses})")
        if k < 10:
            print("  → Not enough samples (fewer than 10 days with different values): do not draw conclusions yet.")
        elif c_sum < b_sum - 0.3:
            print("  → The candidate is clearly better. Worth considering applying it.")
        elif c_sum > b_sum + 0.3:
            print("  → The candidate is worse. Do not apply it.")
        else:
            print("  → No big difference.")
    if not printed:
        print("\nRun forecast to record the candidates, then save the observations with verify the next day, and the results will accumulate here.")


# ---------------------------------------------------------------------------
# Fetching the NWS AFD (Area Forecast Discussion)
# ---------------------------------------------------------------------------

AFD_KEYWORDS = [
    ("fog/low clouds", ["fog", "low stratus", "low clouds"]),
    ("frost/freeze", ["frost", "freeze", "freezing"]),
    ("sea breeze", ["sea breeze", "seabreeze", "lake breeze"]),
    ("thunderstorms/strong convection", ["thunderstorm", "severe", "convection", "tstm"]),
    ("frontal passage", ["cold front", "frontal passage", "front will", "fropa"]),
    ("strong wind/gusts", ["gust", "windy", "wind advisory", "breezy"]),
    ("uncertainty", ["uncertain", "low confidence", "lower confidence", "model differences", "timing differences"]),
    ("records/departure from normal", ["record high", "record low", "above normal", "below normal", "well above", "well below"]),
    ("radiational cooling/calm", ["radiational cooling", "radiational", "decoupl", "calm"]),
]
AFD_SECTION_PREF = ["KEY MESSAGES", "SYNOPSIS", "SHORT TERM", "NEAR TERM", "DISCUSSION"]


def get_afd_text(office: str) -> tuple:
    """Return (issuance time, body text). On failure, (None, reason)."""
    try:
        r = requests.get(f"https://api.weather.gov/products/types/AFD/locations/{office}",
                         headers=NWS_HEADERS, timeout=20)
        r.raise_for_status()
        graph = r.json().get("@graph") or []
        if not graph:
            return None, f"AFD list for {office} is empty"
        first = graph[0]
        r2 = requests.get(first["@id"], headers=NWS_HEADERS, timeout=20)
        r2.raise_for_status()
        j = r2.json()
        return j.get("issuanceTime", first.get("issuanceTime")), j.get("productText", "")
    except (requests.RequestException, ValueError, KeyError) as e:
        return None, f"request failed: {e}"


def parse_afd_sections(text: str) -> dict:
    """Split into sections as {title: body}, based on headers such as '.SHORT TERM...'."""
    # Header example: '.SHORT TERM (Tonight through Wednesday)...' (lowercase is allowed inside the parentheses)
    parts = re.split(r"\n\.([A-Z][A-Z0-9 /&,\-]*?(?: \([^)\n]*\))?)\.\.\.", "\n" + text)
    sections = {}
    for i in range(1, len(parts) - 1, 2):
        body = parts[i + 1].split("\n&&")[0].strip()
        sections.setdefault(parts[i].strip(), body)
    return sections


def afd_keyword_hits(text: str) -> list:
    low = text.lower()
    hits = []
    for label, pats in AFD_KEYWORDS:
        found = [p for p in pats if p in low]
        if found:
            hits.append(f"{label}({', '.join(found[:2])})")
    return hits


def print_afd(office: str, full: bool = False, max_chars: int = 1500):
    issued, text = get_afd_text(office)
    if issued is None:
        print(f"  AFD: could not fetch - {text}")
        return
    print(f"  AFD ({office}) issued: {issued}")
    hits = afd_keyword_hits(text)
    print(f"  AFD keywords: {', '.join(hits) if hits else 'no notable keywords'}")
    if full:
        print("\n" + text)
        return
    secs = parse_afd_sections(text)
    shown = 0
    for pref in AFD_SECTION_PREF:
        for title, body in secs.items():
            if pref in title and shown < 2:
                snippet = body if len(body) <= max_chars else body[:max_chars].rsplit(" ", 1)[0] + " ..."
                print(f"\n  [{title}]\n{snippet}")
                shown += 1
                break
    if shown == 0:
        print("  (Could not recognize the section headers. Check the full text with `afd --full`.)")


def cmd_afd(args):
    lat, lon = get_station_coords(args.icao)
    info = get_gridpoint_office(lat, lon)
    print_afd(info["office"], full=args.full)



# ---------------------------------------------------------------------------
# Precipitation: combine P(rain) + conditional amount distribution -> forecast minimizing expected score, plus logging for calibration
# ---------------------------------------------------------------------------

WET_THRESHOLD_IN = 0.01           # the criterion for "it rained" (WxChallenge's minimum recorded unit)
POP_WEIGHTS = {"nbm": 0.4, "mos": 0.3, "ens": 0.3}   # initial weights before validation (check with precipcal)


def _pct(v):
    """Convert a percent value (0-100) to a 0-1 probability. None if missing."""
    if v is None or pd.isna(v):
        return None
    return max(0.0, min(1.0, float(v) / 100.0))


def combine_pop(p_nbm, p_mos_list, p_ens):
    """
    Take a weighted average of NBM PoP, MOS PoP (mean of GFS/NBS), and the fraction of ensemble members with rain into a single P(rain).
    Sources that are missing are dropped and the remaining weights are renormalized. Returns: (probability or None, dict of inputs used)
    """
    mos_vals = [p for p in (p_mos_list or []) if p is not None]
    p_mos = sum(mos_vals) / len(mos_vals) if mos_vals else None
    used = {"nbm": p_nbm, "mos": p_mos, "ens": p_ens}
    num = sum(POP_WEIGHTS[k] * v for k, v in used.items() if v is not None)
    den = sum(POP_WEIGHTS[k] for k, v in used.items() if v is not None)
    return (num / den if den else None), used


def build_precip_sample(p_wet: float, wet_amounts: list, fallback: float, n: int = 200) -> list:
    """
    Synthesize "probability of a rainy day p_wet" + "distribution of the amount if it rains" into a single sample.
    (1-p)*n samples are 0.00, and the rest are evenly spaced quantiles of wet_amounts. If there is no amount distribution, fallback is used.
    """
    n_wet = int(round(p_wet * n))
    n_dry = n - n_wet
    amounts = sorted(wet_amounts) if wet_amounts else [max(fallback, WET_THRESHOLD_IN)]
    sample = [0.0] * n_dry
    for i in range(n_wet):
        sample.append(amounts[min(len(amounts) - 1, int((i + 0.5) / max(n_wet, 1) * len(amounts)))])
    return sample


def pop_precip_forecast(p_wet: float, wet_amounts: list, fallback: float) -> tuple:
    """Return the forecast value that minimizes the expected score, and that expected score, given P(rain) and the conditional amount distribution."""
    sample = build_precip_sample(p_wet, wet_amounts, fallback)
    opt, es, _ = optimal_precip_forecast(sample)
    return opt, es


def log_precip(conn, icao, date_str, members, p_nbm, p_mos, p_comb, blend_val, ens_opt_val, pop_opt_val):
    """
    Save a summary of this run's precipitation-related predictions, for use in probability calibration (precipcal) after verify.
    p_ens01/03/10: fraction of ensemble members whose daily precipitation is >= 0.01/0.03/0.10in (for threshold tuning)
    """
    def frac(th):
        return sum(1 for x in members if x >= th) / len(members) if members else None

    sm = sorted(members)
    conn.execute(
        """
        INSERT INTO precip_log (icao, date, run_at, n_members, p_ens01, p_ens03, p_ens10,
                                ens_median, ens_mean, p_nbm, p_mos, p_comb, blend, ens_opt, pop_opt)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (icao, date_str, datetime.now(timezone.utc).isoformat(), len(members),
         frac(0.01), frac(0.03), frac(0.10),
         sm[len(sm) // 2] if sm else None, (sum(sm) / len(sm)) if sm else None,
         p_nbm, p_mos, p_comb, blend_val, ens_opt_val, pop_opt_val),
    )
    conn.commit()


def cmd_precipcal(args):
    """
    A reliability table and Brier score comparing the saved predicted probability vs. whether it actually rained (>=0.01in).
    Uses only the most recent run per date. Computed across all stations combined (since the station changes every week).
    A lower Brier is better, and it only means something if it beats the baseline that always forecasts just the "climatological base rate".
    """
    conn = init_db()
    df = pd.read_sql_query(
        """
        SELECT p.*, o.observed_value AS obs
        FROM precip_log p
        JOIN (SELECT icao, date, MAX(run_at) AS mx FROM precip_log GROUP BY icao, date) l
          ON p.icao=l.icao AND p.date=l.date AND p.run_at=l.mx
        JOIN observations o ON p.icao=o.icao AND p.date=o.date AND o.parameter='precip_in'
        WHERE o.observed_value IS NOT NULL
        """,
        conn,
    )
    if df.empty:
        print("No verified precipitation records yet (verify is needed after forecast).")
        return
    df["wet"] = (df["obs"] >= WET_THRESHOLD_IN).astype(int)
    n = len(df)
    base = df["wet"].mean()
    print(f"Verified dates n={n}, share that actually had rain {base*100:.0f}%  (baseline Brier {base*(1-base):.3f})")
    if n < 30:
        print("※ n<30: treat the numbers below as reference only. With few samples they swing a lot by chance.")

    predictors = [
        ("p_comb", "combined P(rain)"), ("p_nbm", "NBM PoP"), ("p_mos", "MOS PoP"),
        ("p_ens01", "ensemble ≥0.01in"), ("p_ens03", "ensemble ≥0.03in"), ("p_ens10", "ensemble ≥0.10in"),
    ]
    print("\n=== Brier score (lower is better) ===")
    for col, label in predictors:
        sub = df.dropna(subset=[col])
        if sub.empty:
            continue
        brier = ((sub[col] - sub["wet"]) ** 2).mean()
        print(f"  {label:<14} n={len(sub):<4} Brier={brier:.3f}  (mean predicted {sub[col].mean()*100:.0f}% / actual {sub['wet'].mean()*100:.0f}%)")

    bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    labels = ["0-10%", "10-30%", "30-50%", "50-70%", "70-90%", "90-100%"]
    for col, label in (("p_comb", "combined P(rain)"), ("p_ens01", "ensemble ≥0.01in")):
        sub = df.dropna(subset=[col]).copy()
        if sub.empty:
            continue
        sub["bin"] = pd.cut(sub[col], bins=bins, labels=labels, right=False)
        g = sub.groupby("bin", observed=True).agg(n=("wet", "size"), mean_pred=(col, "mean"), obs_freq=("wet", "mean"))
        g["mean_pred"] = (g["mean_pred"] * 100).round(0)
        g["obs_freq"] = (g["obs_freq"] * 100).round(0)
        print(f"\n=== Reliability table: {label} (share that actually had rain, %, by predicted probability bin) ===")
        print(g.to_string())
    cal = load_precip_calibration(conn)
    print("\n=== Automatic calibration status (the settings forecast actually uses) ===")
    for line in cal["info"]:
        print(f"  {line}")
    print("\n[How to read] If the prediction is 70% but the actual is 40%, it is over-predicting. If such a bias is clear and n is large enough, "
          "adjust POP_WEIGHTS or the ensemble threshold (whichever of 0.01/0.03/0.10 has the lowest Brier).")



# ---------------------------------------------------------------------------
# Source-redundancy (correlation) correction: so that adding several sources from the same family does not double-count the same information
# ---------------------------------------------------------------------------

# Prior estimates of the "error correlation" for each source pair (my own estimates, not yet validated; gradually replaced by measured correlations as data accumulates)
#  - NBS MOS is derived from NBM, NBM is a blend of GFS/ECMWF and others, and GFS MOS is based on GFS
#  - mix/mixwind are based on ECMWF (925hPa), so they are different variables of the same model as ecmwf
SOURCE_RHO = {
    frozenset(("nbm", "nbs_mos")): 0.70,
    frozenset(("nbm", "gfs_mos")): 0.50,
    frozenset(("nbs_mos", "gfs_mos")): 0.40,
    frozenset(("hrrr", "nbm")): 0.25,
    frozenset(("hrrr", "gfs_mos")): 0.30,
    frozenset(("hrrr", "nbs_mos")): 0.25,
    frozenset(("ecmwf", "mix")): 0.60,
    frozenset(("ecmwf", "mixwind")): 0.60,
    frozenset(("mix", "mixwind")): 0.50,
    frozenset(("ecmwf", "nbm")): 0.25,
    frozenset(("ecmwf", "nbs_mos")): 0.20,
}
DEFAULT_RHO = 0.15          # default correlation for pairs not in the table
RHO_MIN_N = 15              # to use the measured error correlation, at least this many same-day pairs are needed
RHO_SHRINK_K = 25           # strength of pulling the measured correlation toward the prior


def prior_rho(a: str, b: str) -> float:
    return SOURCE_RHO.get(frozenset((a, b)), DEFAULT_RHO)


def empirical_rho(conn, a, b, parameter, lookback_days=60):
    """Pearson correlation of the (forecast - observed) errors of two sources at the same station/date. (None, n) if samples are insufficient."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date().isoformat()
    rows = conn.execute(
        """
        SELECT sa.value - o.observed_value, sb.value - o.observed_value
        FROM source_forecasts sa
        JOIN source_forecasts sb
          ON sa.icao=sb.icao AND sa.date=sb.date AND sa.parameter=sb.parameter
        JOIN observations o
          ON sa.icao=o.icao AND sa.date=o.date AND sa.parameter=o.parameter
        WHERE sa.source=? AND sb.source=? AND sa.parameter=? AND sa.date>=?
          AND sa.value IS NOT NULL AND sb.value IS NOT NULL AND o.observed_value IS NOT NULL
        """,
        (a, b, parameter, cutoff),
    ).fetchall()
    n = len(rows)
    if n < RHO_MIN_N:
        return None, n
    xs, ys = [r[0] for r in rows], [r[1] for r in rows]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 1e-12 or syy <= 1e-12:
        return None, n
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)
    return max(0.0, min(0.95, r)), n


def pair_rho(conn, a, b, parameter, lookback_days=60):
    """A mix of the prior correlation and the measured correlation, proportional to the sample count."""
    prior = prior_rho(a, b)
    emp, n = empirical_rho(conn, a, b, parameter, lookback_days)
    if emp is None:
        return prior
    return (n * emp + RHO_SHRINK_K * prior) / (n + RHO_SHRINK_K)


def cmd_corr(args):
    """Print the error correlation per source pair (prior vs. measured). It replaces the prior as measured data accumulates."""
    conn = init_db()
    names = ["nbm", "nbs_mos", "gfs_mos", "usl", "hrrr", "ecmwf", "icon", "gem", "mix", "mixwind"]
    print(f"=== {args.param}: error correlation per source pair (prior / measured(n) / applied) ===")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            emp, n = empirical_rho(conn, a, b, args.param)
            if n == 0 and frozenset((a, b)) not in SOURCE_RHO:
                continue
            emp_txt = f"{emp:.2f}" if emp is not None else "-"
            print(f"  {a:>8} - {b:<8} prior {prior_rho(a, b):.2f} / measured {emp_txt} (n={n}) / applied {pair_rho(conn, a, b, args.param):.2f}")
    print(f"\n[Note] The measured correlation is used only when there are at least {RHO_MIN_N} verified pairs where both sources' forecasts exist on the same day.")


# ---------------------------------------------------------------------------
# Wind: multiplicative (ratio) correction + a 925/850hPa mixed-layer wind source
# ---------------------------------------------------------------------------

RATIO_PARAMS = {"wind_kt"}   # items to correct with a ratio (observed/forecast) instead of an additive bias
RATIO_SHRINK_K = 6           # strength of pulling the ratio toward 1.0: applied = 1 + (ratio-1) * n/(n+K)
RATIO_MIN, RATIO_MAX = 0.7, 1.8
RATIO_MIN_FC = 1.0           # samples whose forecast is below this are excluded from the ratio computation (prevents blow-ups near 0)
# Sources expected to have a large structural bias get a wider ratio-correction tolerance around 1.0
# (a ratio-mode version in the same spirit as the additive BIAS_CAP_MULT). For mixwind, the 925hPa mean wind -> surface
# max wind conversion factor (MIXWIND_FACTOR=0.7) is a not-yet-validated estimate, so it may be especially far off.
RATIO_CAP_MULT = {"mix": 2.0, "mixwind": 2.0}

MIXWIND_FACTOR = 0.7         # conversion factor from mixed-layer mean wind -> surface max wind (my estimate, not yet validated)
MIXWIND_RAMP_K = 3.0         # range (K) over which to smoothly reflect how "nearly" the mixing reaches 925hPa
MIXWIND_MIN_FRAC = 0.35      # keep a floor (this fraction of the 925hPa wind speed) even on weak-mixing days -> prevents a 0 kt estimate


def _fetch_pairs(conn, source, parameter, lookback_days, icao=None, region=None, month=None, lead_bucket=None):
    cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).date().isoformat()
    conditions = ["sf.source = ?", "sf.parameter = ?", "sf.date >= ?"]
    params = [source, parameter, cutoff]
    if icao is not None:
        conditions.append("sf.icao = ?"); params.append(icao)
    if region is not None:
        conditions.append("sf.region = ?"); params.append(region)
    if month is not None:
        conditions.append("sf.month = ?"); params.append(month)
    table = "source_forecasts"
    if lead_bucket is not None:
        table = "source_forecast_leads"
        conditions.append("sf.lead_bucket = ?"); params.append(lead_bucket)
    cur = conn.execute(
        f"""
        SELECT sf.value, o.observed_value FROM {table} sf
        JOIN observations o ON sf.icao=o.icao AND sf.date=o.date AND sf.parameter=o.parameter
        WHERE {' AND '.join(conditions)}
        """,
        params,
    )
    return [(v, o) for v, o in cur.fetchall() if v is not None and o is not None]


def compute_group_ratio_stats(conn, source, parameter, lookback_days=21, icao=None, region=None,
                              month=None, lead_bucket=None):
    """
    The ratio version of compute_group_stats. Returns: (ratio, residual MAE after ratio correction, n) or None.
    ratio = sum of observed / sum of forecast (pairs whose forecast is below RATIO_MIN_FC or whose error is beyond the outlier limit are excluded).
    _shrink_estimate mixes the first value (here the ratio) linearly, so the hierarchical shrinkage is reused as-is.
    """
    pairs = _fetch_pairs(conn, source, parameter, lookback_days, icao, region, month, lead_bucket)
    lim = MAX_OUTLIER_DIFF.get(parameter)
    pairs = [(v, o) for v, o in pairs
             if v >= RATIO_MIN_FC and (lim is None or abs(v - o) <= lim * 2)]
    if not pairs:
        return None
    sf, so = sum(v for v, _ in pairs), sum(o for _, o in pairs)
    ratio = max(RATIO_MIN, min(RATIO_MAX, so / sf)) if sf > 0 else 1.0
    resid = sum(abs(o - ratio * v) for v, o in pairs) / len(pairs)
    return ratio, resid, len(pairs)


def get_mix_wind_values(lat: float, lon: float, forecast_days: int = 7) -> pd.DataFrame:
    """
    Mixed-layer-based surface max wind estimate (a simplification of Skew-T judgment):
      For each afternoon hour (local solar time 11-19), smoothly judge whether surface heating (T2m) can mix adiabatically up to 925hPa (or 850hPa)
      (T2m >= that level's temperature brought down adiabatically to the surface), and estimate by multiplying the wind speed of the level reached by MIXWIND_FACTOR.
      The maximum over that day's afternoon hours is mixwind. Columns: date, om_mixwind_wind_kt
    """
    params = {
        "latitude": lat, "longitude": lon, "forecast_days": forecast_days, "timezone": "UTC",
        "hourly": "temperature_2m,temperature_925hPa,temperature_850hPa,wind_speed_925hPa,wind_speed_850hPa,surface_pressure",
        "models": MIX_MODELS[0], "wind_speed_unit": "kn",
    }
    try:
        data = _om_get(OM_FORECAST_URL, params)
    except (requests.RequestException, ValueError) as e:
        _OM_STATUS["mixwind"] = f"request failed: {e}"
        return pd.DataFrame()
    h = data.get("hourly") or {}
    times = h.get("time")

    def first(var):
        s = _om_series(h, var)
        return (s.get(var) or next(iter(s.values()))) if s else None

    t2, t925, t850 = first("temperature_2m"), first("temperature_925hPa"), first("temperature_850hPa")
    w925, w850, psfc = first("wind_speed_925hPa"), first("wind_speed_850hPa"), first("surface_pressure")
    if not times or any(x is None for x in (t2, t925, w925, psfc)):
        _OM_STATUS["mixwind"] = "required variables (2m temperature / 925hPa temperature and wind / surface pressure) missing"
        return pd.DataFrame()

    def ramp(x):
        return max(0.0, min(1.0, x))

    by_day = {}
    for i, t in enumerate(times):
        dt = datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
        sh = (dt.hour + lon / 15.0) % 24
        if not (MIX_AFTERNOON_SOLAR_HOURS[0] <= sh <= MIX_AFTERNOON_SOLAR_HOURS[1]):
            continue
        vals = (t2[i], t925[i], w925[i], psfc[i])
        if any(v is None for v in vals) or psfc[i] - 925 < MIX_MIN_SFC_GAP_HPA:
            continue
        tmix925 = (t925[i] + 273.15) * (psfc[i] / 925.0) ** 0.2857 - 273.15
        f925 = ramp((t2[i] - tmix925 + MIXWIND_RAMP_K) / MIXWIND_RAMP_K)
        wtop = w925[i]
        if t850 is not None and w850 is not None and t850[i] is not None and w850[i] is not None \
                and psfc[i] - 850 >= MIX_MIN_SFC_GAP_HPA:
            tmix850 = (t850[i] + 273.15) * (psfc[i] / 850.0) ** 0.2857 - 273.15
            f850 = ramp((t2[i] - tmix850 + MIXWIND_RAMP_K) / MIXWIND_RAMP_K)
            wtop = w925[i] * (1 - f850) + 0.5 * (w925[i] + w850[i]) * f850
        by_day.setdefault(wx_day_label(dt), []).append(
            MIXWIND_FACTOR * wtop * (MIXWIND_MIN_FRAC + (1 - MIXWIND_MIN_FRAC) * f925))
    rows = [{"date": d, "om_mixwind_wind_kt": round(max(v), 1)} for d, v in sorted(by_day.items()) if len(v) >= 6]
    _OM_STATUS["mixwind"] = f"OK ({MIX_MODELS[0]}, {len(rows)} days)" if rows else "not enough valid values in the afternoon hours"
    return pd.DataFrame(rows)



# ---------------------------------------------------------------------------
# Automatic precipitation probability calibration: once there are enough samples, automatically apply (1) ensemble threshold selection and (2) Platt calibration
# ---------------------------------------------------------------------------

AUTO_CAL_MIN_N = 30            # automatic calibration starts only once there are at least this many verified dates (until then nothing is changed)
ENS_COLS = {"p_ens01": 0.01, "p_ens03": 0.03, "p_ens10": 0.10}
ENS_COL_MIN_GAIN = 0.005       # a different threshold is chosen only if its Brier is better than the default (0.01) by at least this much
PLATT_MIN_GAIN = 0.003         # Platt calibration is applied only if it lowers Brier by at least this much
PLATT_RIDGE = 5.0              # strength of pulling toward (a=1, b=0) (the fewer the samples, the closer to the original probability)


def _logit(p):
    p = max(0.02, min(0.98, p))
    return math.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def fit_platt(probs, outcomes, ridge=PLATT_RIDGE, iters=30):
    """Fit p_cal = sigmoid(a*logit(p) + b) with Newton's method, ridge-regularized toward (a=1, b=0)."""
    xs = [_logit(p) for p in probs]
    a, b = 1.0, 0.0
    for _ in range(iters):
        ga, gb, haa, hab, hbb = ridge * (a - 1.0), ridge * b, ridge, 0.0, ridge
        for x, y in zip(xs, outcomes):
            pr = _sigmoid(a * x + b)
            w = max(pr * (1 - pr), 1e-6)
            ga += (pr - y) * x
            gb += (pr - y)
            haa += w * x * x
            hab += w * x
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (-hab * ga + haa * gb) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-8:
            break
    return a, b


def apply_platt(p, a, b):
    return _sigmoid(a * _logit(p) + b)


def _load_precip_pairs(conn):
    return pd.read_sql_query(
        """
        SELECT p.*, o.observed_value AS obs
        FROM precip_log p
        JOIN (SELECT icao, date, MAX(run_at) AS mx FROM precip_log GROUP BY icao, date) l
          ON p.icao=l.icao AND p.date=l.date AND p.run_at=l.mx
        JOIN observations o ON p.icao=o.icao AND p.date=o.date AND o.parameter='precip_in'
        WHERE o.observed_value IS NOT NULL
        """,
        conn,
    )


def load_precip_calibration(conn) -> dict:
    """
    Build the calibration settings from the saved precipitation predictions and the observations. Returns a dict:
      n, ens_col (the ensemble threshold column to use), ens_th, platt ((a,b) or None), info (list of description strings)
    If there are fewer than AUTO_CAL_MIN_N samples, the default settings (ens ≥0.01in, no calibration) are returned as-is.
    """
    cal = {"n": 0, "ens_col": "p_ens01", "ens_th": 0.01, "platt": None, "info": []}
    try:
        df = _load_precip_pairs(conn)
    except Exception as e:  # on a DB problem, continue without calibration
        cal["info"].append(f"Could not read the calibration data: {e}")
        return cal
    cal["n"] = len(df)
    if len(df) < AUTO_CAL_MIN_N:
        cal["info"].append(f"Verified precipitation dates n={len(df)} < {AUTO_CAL_MIN_N}: automatic calibration not applied (using default settings)")
        return cal
    df["wet"] = (df["obs"] >= WET_THRESHOLD_IN).astype(int)

    # (1) Ensemble threshold: compare Brier on the same set of rows
    sub = df.dropna(subset=list(ENS_COLS))
    if len(sub) >= AUTO_CAL_MIN_N:
        briers = {c: ((sub[c] - sub["wet"]) ** 2).mean() for c in ENS_COLS}
        best = min(briers, key=briers.get)
        if best != "p_ens01" and briers["p_ens01"] - briers[best] >= ENS_COL_MIN_GAIN:
            cal["ens_col"], cal["ens_th"] = best, ENS_COLS[best]
        cal["info"].append("Ensemble threshold Brier: " + ", ".join(f"≥{ENS_COLS[c]:.2f}in {v:.3f}" for c, v in briers.items())
                           + f" -> using ≥{cal['ens_th']:.2f}in")
    else:
        cal["info"].append("Not enough samples for the ensemble columns -> using the default threshold")

    # (2) Recompute the raw probability with the same definition (default weights, the selected ensemble column), then apply Platt calibration
    raw, y = [], []
    for _, r in df.iterrows():
        p, _used = combine_pop(_pct_frac(r["p_nbm"]), [_pct_frac(r["p_mos"])], _pct_frac(r[cal["ens_col"]]))
        if p is not None:
            raw.append(p)
            y.append(int(r["wet"]))
    if len(raw) >= AUTO_CAL_MIN_N:
        a, b = fit_platt(raw, y)
        base = sum((p - o) ** 2 for p, o in zip(raw, y)) / len(raw)
        cald = sum((apply_platt(p, a, b) - o) ** 2 for p, o in zip(raw, y)) / len(raw)
        if base - cald >= PLATT_MIN_GAIN:
            cal["platt"] = (a, b)
            cal["info"].append(f"Platt calibration applied: a={a:.2f}, b={b:+.2f} (Brier {base:.3f} -> {cald:.3f}, n={len(raw)})")
        else:
            cal["info"].append(f"Platt calibration gain too small (Brier {base:.3f} -> {cald:.3f}) -> not applied")
    return cal


def _pct_frac(v):
    """precip_log already stores probabilities as 0-1. None if missing."""
    if v is None or pd.isna(v):
        return None
    return float(v)



# ---------------------------------------------------------------------------
# Blending-method comparison records / source checks (doctor) / verify status (observations)
# ---------------------------------------------------------------------------

BLEND_VARIANTS = [
    ("blend_robust", {"blend_mode": "robust", "dedupe": True}),
    ("blend_mean", {"blend_mode": "mean", "dedupe": True}),
    ("blend_median", {"blend_mode": "median", "dedupe": True}),
    ("blend_nodedupe", {"blend_mode": "robust", "dedupe": False}),
]


def record_blend_variants(conn, icao, region, month, date_str, param, source_values, lookback, lead_bucket):
    """
    Record the results of every blending method (robust/mean/median/no dedupe) on the same inputs.
    Once verify accumulates, `candidates` can show which method actually had the lower score.
    """
    for name, kw in BLEND_VARIANTS:
        val, _ = blend_sources(conn, icao, region, month, param, source_values, lookback,
                               lead_bucket=lead_bucket, **kw)
        if val is not None:
            record_source_forecast(conn, icao, date_str, name, param, float(val), region=region, month=month)


for _p in ("high_F", "low_F", "wind_kt"):
    for _name in ("blend_mean", "blend_median", "blend_nodedupe"):
        CANDIDATE_PAIRS.append((_name, "blend_robust", _p))


DOCTOR_SPREAD = {"high_F": 8.0, "low_F": 8.0, "wind_kt": 8.0, "precip_in": 0.6}
DOCTOR_COLS = {
    "nbm": {"high_F": "nbm_high_F", "low_F": "nbm_low_F", "wind_kt": "nbm_peak_wind_kt", "precip_in": "nbm_precip_in"},
    "gfs_mos": {"high_F": "mos_gfs_high_F", "low_F": "mos_gfs_low_F", "wind_kt": "mos_gfs_wind_kt", "precip_in": "mos_gfs_precip_in"},
    "nbs_mos": {"high_F": "mos_nbs_high_F", "low_F": "mos_nbs_low_F", "wind_kt": "mos_nbs_wind_kt", "precip_in": "mos_nbs_precip_in"},
    "usl": {"high_F": "mos_usl_high_F", "low_F": "mos_usl_low_F", "wind_kt": "mos_usl_wind_kt", "precip_in": "mos_usl_precip_in"},
    "hrrr": {p: f"om_hrrr_{p}" for p in ("high_F", "low_F", "wind_kt", "precip_in")},
    "ecmwf": {p: f"om_ecmwf_{p}" for p in ("high_F", "low_F", "wind_kt", "precip_in")},
    "icon": {p: f"om_icon_{p}" for p in ("high_F", "low_F", "wind_kt", "precip_in")},
    "gem": {p: f"om_gem_{p}" for p in ("high_F", "low_F", "wind_kt", "precip_in")},
    "mix": {"high_F": "om_mix_high_F"},
    "mixwind": {"wind_kt": "om_mixwind_wind_kt"},
}


def cmd_doctor(args):
    """
    Fetch every source once and check (1) success/failure and date range, (2) value differences between sources (signs of unit/date misalignment),
    and (3) DB state (unverified dates, odd observations). Meant for finding data problems before issuing a forecast.
    """
    import sys
    print(f"python {sys.version.split()[0]}, pandas {pd.__version__}, requests {requests.__version__}")
    conn = init_db()
    lat, lon = get_station_coords(args.icao)
    info = get_gridpoint_office(lat, lon)
    print(f"Station {args.icao}: lat {lat:.3f}, lon {lon:.3f}, NWS office {info['office']}\n")

    frames = {}

    def attempt(name, fn):
        try:
            df = fn()
        except Exception as e:  # this is a diagnostic tool, so catch any error and show it
            print(f"  [FAILED] {name}: {type(e).__name__}: {e}")
            return
        if df is None or df.empty:
            print(f"  [EMPTY] {name}")
            return
        frames[name] = df
        dates = sorted(df["date"].astype(str))
        print(f"  [OK] {name}: {len(df)} days, {dates[0]} ~ {dates[-1]}")

    print("=== Source reception check ===")
    attempt("nbm", lambda: get_nbm_daily_values(info["office"], info["gridX"], info["gridY"]))
    attempt("gfs_mos", lambda: get_mos_daily_values(args.icao, "GFS"))
    attempt("nbs_mos", lambda: get_mos_daily_values(args.icao, "NBS"))
    usl12, usl22 = get_usl_daily_values(args.icao, 12), get_usl_daily_values(args.icao, 22)
    for rh in (12, 22):
        print(f"  [USL{rh}Z] {_USL_STATUS.get(rh, '-')}")
    usl = _combine_usl_runs(usl12, usl22)
    if not usl.empty:
        frames["usl"] = usl
    for src in ("hrrr", "ecmwf", "icon", "gem"):
        attempt(src, lambda s=src: get_om_model_values(lat, lon, s))
    attempt("mix", lambda: get_mix_high_values(lat, lon))
    attempt("mixwind", lambda: get_mix_wind_values(lat, lon))
    ens = get_ensemble_daily_members(lat, lon)
    print(f"  [Ensemble] {', '.join(f'{k}: {v}' for k, v in _OM_STATUS.items() if k in OM_ENSEMBLE_MODELS) or '-'}  ({len(ens)} days)")
    night = get_night_conditions(lat, lon)
    print(f"  [Radiative cooling inputs] {_OM_STATUS.get('rad', '-')}")

    # --- Value/date checks ---
    print("\n=== Value comparison across sources (up to 3 wx days not yet started) ===")
    all_dates = sorted({str(d) for df in frames.values() for d in df["date"]})
    future = [d for d in all_dates if lead_hours_for(d) >= 0][:3]
    warnings = []
    for d in future:
        print(f"\n--- {d} (lead {lead_hours_for(d):.0f} h) ---")
        for param in ("high_F", "low_F", "wind_kt", "precip_in"):
            vals = {}
            for name, df in frames.items():
                col = DOCTOR_COLS.get(name, {}).get(param)
                if col and col in df.columns:
                    row = df[df["date"].astype(str) == d]
                    if not row.empty and not pd.isna(row.iloc[0][col]):
                        vals[name] = float(row.iloc[0][col])
            if not vals:
                continue
            txt = " / ".join(f"{k}={v:.2f}" if param == "precip_in" else f"{k}={v:.1f}" for k, v in vals.items())
            spread = max(vals.values()) - min(vals.values())
            flag = ""
            if spread > DOCTOR_SPREAD[param] and len(vals) >= 2:
                hi = max(vals, key=vals.get); lo = min(vals, key=vals.get)
                flag = f"  ⚠ spread across sources {spread:.1f} ({lo} vs {hi})"
                warnings.append(f"{d} {param}: {lo} vs {hi} spread {spread:.1f}")
            print(f"  {param}: {txt}{flag}")
        for name, df in frames.items():
            cols = DOCTOR_COLS.get(name, {})
            row = df[df["date"].astype(str) == d]
            if row.empty or "high_F" not in cols or "low_F" not in cols:
                continue
            hi, lo = row.iloc[0].get(cols["high_F"]), row.iloc[0].get(cols["low_F"])
            if pd.notna(hi) and pd.notna(lo) and hi < lo:
                warnings.append(f"{d} {name}: high({hi}) < low({lo})")
                print(f"  ⚠ {name}: high < low")
    if not future:
        print("  There is no wx day that has not yet started (all source dates have passed or are empty).")
        warnings.append("no dates available to forecast")
    core = [n for n in ("nbm", "gfs_mos", "nbs_mos") if n in frames]
    if len(core) < 3:
        warnings.append(f"failed to receive some core sources: {sorted({'nbm','gfs_mos','nbs_mos'} - set(core))}")

    # --- DB checks ---
    print("\n=== DB check ===")
    obs_n = conn.execute("SELECT COUNT(*) FROM observations WHERE icao=?", (args.icao,)).fetchone()[0]
    print(f"  {args.icao} observation records: {obs_n}")
    fdates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM source_forecasts WHERE icao=?", (args.icao,))]
    odates = {r[0] for r in conn.execute("SELECT DISTINCT date FROM observations WHERE icao=?", (args.icao,))}
    unverified = sorted(d for d in fdates if lead_hours_for(d) < -24 and d not in odates)
    if unverified:
        print(f"  Past dates missing verify: {len(unverified)}: {', '.join(unverified[-7:])}")
        warnings.append(f"missing verify: {len(unverified)} days")
    bad = conn.execute(
        """
        SELECT h.date, h.observed_value, l.observed_value FROM observations h
        JOIN observations l ON h.icao=l.icao AND h.date=l.date AND h.parameter='high_F' AND l.parameter='low_F'
        WHERE h.icao=? AND h.observed_value < l.observed_value
        """, (args.icao,)).fetchall()
    for d, hi, lo in bad:
        print(f"  ⚠ {d}: observed high({hi}) < low({lo}) - verify may have been run before the day ended")
        warnings.append(f"{d} observed high<low")

    print("\n=== Summary ===")
    if warnings:
        for w in warnings:
            print(f"  ⚠ {w}")
    else:
        print("  Nothing unusual")


def cmd_observations(args):
    """Show the observations saved by verify as a date x item table, and list past dates that have a forecast but are missing verify."""
    conn = init_db()
    df = pd.read_sql_query(
        "SELECT date, parameter, observed_value, recorded_at FROM observations WHERE icao=? ORDER BY date",
        conn, params=(args.icao,),
    )
    if df.empty:
        print("No observations saved. Run verify after the day has ended.")
    else:
        pivot = df.pivot(index="date", columns="parameter", values="observed_value")
        for c in ("high_F", "low_F", "wind_kt", "precip_in"):
            if c not in pivot.columns:
                pivot[c] = None
        pivot = pivot[["high_F", "low_F", "wind_kt", "precip_in"]]
        print(f"=== {args.icao} observation records ({len(pivot)} days) ===")
        print(pivot.to_string(na_rep="-"))
        incomplete = pivot[pivot.isna().any(axis=1)]
        if not incomplete.empty:
            print(f"\n[Note] Dates with some items missing: {', '.join(incomplete.index)}")
    fdates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM source_forecasts WHERE icao=? ORDER BY date", (args.icao,))]
    odates = set(df["date"]) if not df.empty else set()
    missing = [d for d in fdates if lead_hours_for(d) < -24 and d not in odates]
    if missing:
        print(f"\n[verify needed] Past dates that have a forecast but no observation: {', '.join(missing)}")
        print(f"  e.g.: python wxchallenge_forecast.py verify --icao {args.icao} --date {missing[0]}")



def cmd_diag(args):
    """Print the forecast-observation pairs as they are, to find outliers (date alignment errors, partial-day observations, etc.)."""
    conn = init_db()
    rows = conn.execute(
        """
        SELECT sf.date, sf.source, sf.value, o.observed_value
        FROM source_forecasts sf
        JOIN observations o
          ON sf.icao = o.icao AND sf.date = o.date AND sf.parameter = o.parameter
        WHERE sf.icao = ? AND sf.parameter = ?
        ORDER BY sf.date, sf.source
        """,
        (args.icao, args.param),
    ).fetchall()
    if not rows:
        print("No verified pairs.")
        return
    df = pd.DataFrame(rows, columns=["date", "source", "forecast", "observed"])
    df["diff(F-O)"] = (df["forecast"] - df["observed"]).round(2)
    print(df.to_string(index=False))
    lim = MAX_OUTLIER_DIFF.get(args.param)
    if lim is not None:
        bad = df[df["diff(F-O)"].abs() > lim]
        if not bad.empty:
            print(f"\n[Suspicious] {len(bad)} row(s) with |error| > {lim}: the observation date may have been matched wrongly, or "
                  "verify was most likely run before that day ended (before 06Z). "
                  "Re-run verify for the same date with the official --high/--low/--wind values.")


def cmd_usl(args):
    """Try USL12Z / USL22Z (no data if that week's contest city has not yet been added to the site)."""
    frames = []
    for run_hour in (12, 22):
        label = f"USL{run_hour}Z"
        print(f"[Fetching] {label}...")
        df = get_usl_daily_values(args.icao, run_hour, debug=args.debug)
        if df.empty:
            print(f"  {label}: no data (this week's city has most likely not been added to the site yet)")
        frames.append(df)

    merged = pd.DataFrame()
    for df in frames:
        if df.empty:
            continue
        merged = df if merged.empty else merged.merge(df, on="date", how="outer")

    if merged.empty:
        print(
            f"\nCould not find USL data for {args.icao}. "
            "This site (microclimates.org) works by the operator adding the station's page later, "
            "once that season's WxChallenge cities are confirmed. "
            "This week's station may not have been added yet, so try again in a day or two."
        )
        return

    print("\n=== USL12Z / USL22Z ===")
    print(merged.to_string(index=False))


def cmd_runs(args):
    """Compare specific run cycles side by side: GFS12Z / GFS18Z / NBS12Z / NBS18Z."""
    combos = [("GFS", 12), ("GFS", 18), ("NBS", 12), ("NBS", 18)]
    frames = []
    for model, run_hour in combos:
        label = f"{model}{run_hour}Z"
        print(f"[Fetching] {label}...")
        try:
            df = get_mos_daily_values(args.icao, model, run_hour=run_hour, debug=args.debug)
            if df.empty:
                print(f"  {label}: no data (that run is not yet published, or missing)")
            frames.append(df)
        except requests.HTTPError as e:
            print(f"  {label} request failed: {e}")

    merged = pd.DataFrame()
    for df in frames:
        if df.empty:
            continue
        merged = df if merged.empty else merged.merge(df, on="date", how="outer")

    if merged.empty:
        print("No data was fetched.")
        return

    merged = merged.sort_values("date").reset_index(drop=True)
    print("\n=== GFS12Z / GFS18Z / NBS12Z / NBS18Z comparison ===")
    print(merged.to_string(index=False))
    print(
        "\n[Note] USL12Z/USL22Z can be tried with the separate `usl` command. However, this site "
        "seems to work by the operator adding pages after that week's contest cities are confirmed, "
        "so early in the contest season or right after the cities are announced there may be no data. "
        "As for NWS23Z (a snapshot of the evening issuance), the NWS API only gives the 'always latest' value, "
        "so there is not yet a feature to fetch a specific issuance-time version after the fact."
    )


def cmd_compare(args):
    """Compare NBM vs GFS MOS vs NBS MOS side by side. Meant to give a feel for which source is more trustworthy."""
    lat, lon = get_station_coords(args.icao)
    info = get_gridpoint_office(lat, lon)

    print(f"[1/3] Fetching NBM guidance for {args.icao}...")
    try:
        nbm = get_nbm_daily_values(info["office"], info["gridX"], info["gridY"])
    except requests.HTTPError as e:
        print(f"  NBM request failed: {e}")
        nbm = pd.DataFrame()

    print(f"[2/3] Fetching GFS MOS for {args.icao}...")
    try:
        gfs_mos = get_mos_daily_values(args.icao, "GFS", debug=args.debug)
    except requests.HTTPError as e:
        print(f"  GFS MOS request failed: {e}")
        gfs_mos = pd.DataFrame()

    print(f"[3/3] Fetching NBS MOS for {args.icao}...")
    try:
        nbs_mos = get_mos_daily_values(args.icao, "NBS", debug=args.debug)
    except requests.HTTPError as e:
        print(f"  NBS MOS request failed: {e}")
        nbs_mos = pd.DataFrame()

    frames = [df for df in (nbm, gfs_mos, nbs_mos) if not df.empty and "date" in df.columns]
    if not frames:
        print("No data was fetched.")
        return
    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)

    cols_of_interest = [
        c
        for c in merged.columns
        if c != "date" and ("high_F" in c or "low_F" in c or "wind_kt" in c or "precip_in" in c)
    ]
    print("\n=== NBM vs GFS MOS vs NBS MOS comparison ===")
    print(merged[["date"] + cols_of_interest].to_string(index=False))
    print(
        "\n[Note] IEM is not an official NWS channel but an archive that redistributes the raw MOS data, "
        "so a particular run may occasionally be missing. If empty values keep showing up, check the cause with --debug."
    )


def main():
    parser = argparse.ArgumentParser(description="WxChallenge precision forecasting helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Check station info (optional)")
    p_setup.add_argument("--icao", required=True)
    p_setup.set_defaults(func=cmd_setup)

    p_forecast = sub.add_parser("forecast", help="Generate today's forecast (bias correction applied)")
    p_forecast.add_argument("--icao", required=True)
    p_forecast.add_argument("--lookback", type=int, default=14, help="Number of recent days to use for the bias computation")
    p_forecast.add_argument(
        "--models", default=",".join(DEFAULT_OM_SOURCES),
        help="Additional sources (comma-separated): choose from hrrr,ecmwf,icon,gem,mix,mixwind (mix=925hPa mixed-layer high temperature, mixwind=mixed-layer wind). If empty, none are added",
    )
    p_forecast.add_argument(
        "--precip-mode", choices=["ens", "blend", "pop"], default="pop",
        help="pop: optimize using P(rain) combining NBM·MOS PoP + ensemble (default) / ens: optimize using only the ensemble member distribution / "
             "blend: the existing weighted-blend value (ens_opt and pop_opt are always recorded as candidates regardless of mode)",
    )
    p_forecast.add_argument(
        "--rad-low", choices=["record", "apply", "off"], default="record",
        help="Radiative-cooling adjustment (low): record=record as a candidate only (default) / apply=apply to the final value / off=do not use",
    )
    p_forecast.add_argument(
        "--blend-mode", choices=["robust", "mean", "median"], default="robust",
        help="robust: weighted average excluding outliers far from the weighted median (default) / mean: simple weighted average / median: weighted median",
    )
    p_forecast.add_argument(
        "--no-variants", action="store_true",
        help="Skip the records for comparing blending methods (robust/mean/median/no dedupe) (the run gets slightly faster)",
    )
    p_forecast.add_argument(
        "--no-precip-cal", action="store_true",
        help="Turn off automatic precipitation probability calibration (ensemble threshold selection, Platt)",
    )
    p_forecast.add_argument(
        "--no-dedupe", action="store_true",
        help="Turn off the redundancy-weight correction for same-family sources (for comparison)",
    )
    p_forecast.add_argument(
        "--include-started", action="store_true",
        help="Also show/record wx days that have already started or ended (excluded by default so lead-time statistics are not contaminated)",
    )
    p_forecast.add_argument("--afd", action="store_true", help="Also print the NWS AFD summary for that area at the end")
    p_forecast.set_defaults(func=cmd_forecast)

    p_pcal = sub.add_parser("precipcal", help="Reliability table / Brier score of precipitation probability predictions (after verify has accumulated)")
    p_pcal.set_defaults(func=cmd_precipcal)

    p_cand = sub.add_parser("candidates", help="Check whether the candidate rules (rad_low, ens_opt) did better than the baseline")
    p_cand.set_defaults(func=cmd_candidates)

    p_afd = sub.add_parser("afd", help="Summary of the AFD (forecaster discussion) from the NWS office responsible for the station")
    p_afd.add_argument("--icao", required=True)
    p_afd.add_argument("--full", action="store_true", help="Print the full text instead of a summary")
    p_afd.set_defaults(func=cmd_afd)

    p_doc = sub.add_parser("doctor", help="Check source reception/dates/values/DB all at once")
    p_doc.add_argument("--icao", required=True)
    p_doc.set_defaults(func=cmd_doctor)

    p_obs = sub.add_parser("observations", help="Table of observations saved by verify, and dates missing verify")
    p_obs.add_argument("--icao", required=True)
    p_obs.set_defaults(func=cmd_observations)

    p_corr = sub.add_parser("corr", help="Check the error correlation (redundancy) between source pairs")
    p_corr.add_argument("--param", default="high_F", choices=["high_F", "low_F", "wind_kt", "precip_in"])
    p_corr.set_defaults(func=cmd_corr)

    p_trend = sub.add_parser("trend", help="Chronological view of the saved final forecast values per run (run-to-run trend)")
    p_trend.add_argument("--icao", required=True)
    p_trend.set_defaults(func=cmd_trend)

    p_ens = sub.add_parser("ens", help="Check ensemble spread (uncertainty) and the score-optimal precipitation value")
    p_ens.add_argument("--icao", required=True)
    p_ens.set_defaults(func=cmd_ens)

    p_verify = sub.add_parser("verify", help="Record actual observations (updates the bias DB)")
    p_verify.add_argument("--icao", required=True)
    p_verify.add_argument("--date", required=True, help="YYYY-MM-DD (wx day label, the 06Z-06Z start date)")
    p_verify.add_argument("--debug", action="store_true", help="Print the raw API response to find the cause of a problem")
    p_verify.add_argument("--high", type=float, help="Override with the official high temperature (F)")
    p_verify.add_argument("--low", type=float, help="Override with the official low temperature (F)")
    p_verify.add_argument("--wind", type=float, help="Override with the official max wind speed (kt)")
    p_verify.add_argument("--precip", type=float, help="Override with the official precipitation (in)")
    p_verify.add_argument("--force", action="store_true", help="Save the automatic values even before the wx day has ended (not recommended)")
    p_verify.set_defaults(func=cmd_verify)

    p_history = sub.add_parser("history", help="Check the forecast vs. observed error history")
    p_history.add_argument("--icao", required=True)
    p_history.set_defaults(func=cmd_history)

    p_score = sub.add_parser("score", help="Compute the official score for a specific date (raw model value vs. bias-corrected)")
    p_score.add_argument("--icao", required=True)
    p_score.add_argument("--date", required=True)
    p_score.set_defaults(func=cmd_score)

    p_compare = sub.add_parser("compare", help="Compare NBM vs GFS MOS vs NBS MOS side by side")
    p_compare.add_argument("--icao", required=True)
    p_compare.add_argument("--debug", action="store_true", help="Print the raw API request/response")
    p_compare.set_defaults(func=cmd_compare)

    p_runs = sub.add_parser("runs", help="Compare specific run cycles of GFS12Z/GFS18Z/NBS12Z/NBS18Z")
    p_runs.add_argument("--icao", required=True)
    p_runs.add_argument("--debug", action="store_true", help="Print the raw API request/response")
    p_runs.set_defaults(func=cmd_runs)

    p_usl = sub.add_parser("usl", help="Try USL12Z/USL22Z (no data if that week's city has not been added to the site)")
    p_usl.add_argument("--icao", required=True)
    p_usl.add_argument("--debug", action="store_true", help="Print the raw request/response")
    p_usl.set_defaults(func=cmd_usl)

    p_skill = sub.add_parser("skill", help="Compare recent accuracy per source (nbm/gfs_mos/nbs_mos)")
    p_skill.add_argument("--icao", required=True)
    p_skill.add_argument("--lookback", type=int, default=21)
    p_skill.set_defaults(func=cmd_skill)

    p_diag = sub.add_parser("diag", help="Print raw forecast-observation pairs (for outlier checks)")
    p_diag.add_argument("--icao", required=True)
    p_diag.add_argument("--param", required=True, choices=["high_F", "low_F", "wind_kt", "precip_in"])
    p_diag.set_defaults(func=cmd_diag)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
