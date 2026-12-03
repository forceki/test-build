# -*- coding: utf-8 -*-
"""NIL_DGR_ML_Generation_Tool — Colab notebook exported as a script (cells marked with # %%)."""

# %% [markdown]
# # NIL Geothermal Power Plant — ML Generation, Diagnosis, Forecast & Ambient Tool (DGR workbook)
#
# Engineering decision support for the Sarulla NIL units, rebuilt for the DGR chart workbook
# (`14_Nil_DGR_Charts_-_202610_SOL.xlsx`, sheets `DGR_Hourly` and `DGR_Daily`).
#
# ```
# NIL-1 ── STG-10 ──exhaust steam + NCG──► OEC-11  OEC-12  OEC-13  OEC-14   (OEC bottoming)
#       └─ brine supply ────────────────► OEC-1   OEC-2                    (OEC brine)
# NIL-2 ── STG-20 ──exhaust steam + NCG──► OEC-21  OEC-22  OEC-23  OEC-24   (OEC bottoming)
#       └─ brine supply ────────────────► OEC-3   OEC-4                    (OEC brine)
# ```
#
# What the notebook does, in order:
# 1. reads either sheet straight from the workbook (hourly 2024→, daily 2017→), rebuilds the
#    four-row hierarchical header, repairs corrupted numeric tokens and rebuilds the timestamp;
# 2. cleans every channel with a staged, logged pipeline (physical limits, ambient sanity, Hampel
#    spikes, frozen sensors, zero-while-running, cross-channel consistency, short-gap interpolation,
#    steady-state filtering);
# 3. trains a model zoo per unit and per target, keeps the lowest-validation-error model, then runs
#    a robust second pass that removes training rows the first model flags as data faults;
# 4. exposes a Gradio app: unit run with expected power and data-fault diagnosis, forecast vs the
#    previous N days with a 7-week generation probability, Tarutung ambient / weather-API analysis
#    with 3-D Plotly views, and power-vs-temperature / flow / enthalpy charts.
#
# Run the cells in order. Building from the hourly sheet takes roughly 4–8 minutes on a standard
# Colab CPU runtime (use *fast mode* to halve that).

# %% [markdown]
# ## 1. Install and import libraries

# %%
import importlib.util, subprocess, sys

for pkg, mod in [("gradio", "gradio"), ("plotly", "plotly"), ("xgboost", "xgboost"),
                 ("iapws", "iapws"), ("openpyxl", "openpyxl")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import platform
import numpy, pandas, sklearn, scipy
print("python      ", platform.python_version())
for m in (numpy, pandas, sklearn, scipy):
    print(f"{m.__name__:12s}", m.__version__)
for name in ("gradio", "plotly", "xgboost", "iapws"):
    try:
        print(f"{name:12s}", importlib.import_module(name).__version__)
    except Exception as exc:                                   # noqa: BLE001
        print(f"{name:12s} missing ({exc})")

# %% [markdown]
# ## 2. Configuration
# Every tunable constant lives here.

# %%
import datetime as _dt
import hashlib
import json
import math
import os
import pickle
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

RANDOM_STATE: int = 42
MODEL_TAG = "NIL-ML v2.0 (DGR)"

# --- workbook ---------------------------------------------------------------------------------
SHEETS = {"Hourly": "DGR_Hourly", "Daily": "DGR_Daily"}
CACHE_DIR = "/content/nil_cache" if os.path.isdir("/content") else os.path.join(os.getcwd(), "nil_cache")

# --- plant topology -----------------------------------------------------------------------------
PLANT: Dict[str, Dict[str, Any]] = {
    "NIL-1": {"side": 1, "stg": "STG10",
              "steam_oecs": ["OEC11", "OEC12", "OEC13", "OEC14"], "brine_oecs": ["OEC1", "OEC2"]},
    "NIL-2": {"side": 2, "stg": "STG20",
              "steam_oecs": ["OEC21", "OEC22", "OEC23", "OEC24"], "brine_oecs": ["OEC3", "OEC4"]},
}
ALL_UNITS: List[str] = [u for cfg in PLANT.values()
                        for u in [cfg["stg"]] + cfg["steam_oecs"] + cfg["brine_oecs"]]
GROUP_LABELS = {"stg": "STG", "steam_oec": "OEC bottoming", "brine_oec": "OEC brine"}
GROUP_KEYS = {v: k for k, v in GROUP_LABELS.items()}
OEC_LIMITER_MW: float = 8.04        # power limiter on the bottoming OECs (flag, never a clip)

# --- operating state ------------------------------------------------------------------------------
MIN_RUN_MW: float = 0.5
MIN_OUTAGE_HOURS: int = 72          # >= this many consecutive stopped hours = outage
MIN_OUTAGE_DAYS: int = 3
SHORT_STOP_LABEL = "TRIP/LOW-LOAD"
TRANSIENT_BUFFER = {"Hourly": 3, "Daily": 1}   # samples excluded either side of a state change

# --- cleaning ---------------------------------------------------------------------------------------
PHYS_LIMITS: Dict[str, Tuple[float, float]] = {
    "pressure_barg": (-1.0, 60.0), "temperature_c": (0.0, 400.0), "flow_tph": (-1.0, 8000.0),
    "power_mw": (-5.0, 250.0), "mvar": (-50.0, 50.0), "service_hours": (0.0, 24.0),
    "ambient_c": (5.0, 45.0),      # Tarutung highland climate; 0 °C readings are instrument fails
}
HAMPEL = {"Hourly": dict(window=25, k=8.0, max_run=2), "Daily": dict(window=15, k=10.0, max_run=1)}
FROZEN = {"Hourly": 24, "Daily": 7}            # identical non-zero samples in a row
GAP_INTERP = {"Hourly": 3, "Daily": 1}         # longest gap interpolated on input channels
NET_OVER_GROSS_TOL_MW: float = 0.25
STEADY_RAMP_FRAC: float = 0.15                 # |dMW| / unit p99 above this = transient sample
ROBUST_RESID_K: float = 5.0                    # pass-2 removal: |resid| > k * 1.4826 * MAD

# --- split & selection ------------------------------------------------------------------------------
TRAIN_END_FRAC: float = 0.70
VAL_END_FRAC: float = 0.85
MIN_SPLIT_ROWS = {"Hourly": 24 * 14, "Daily": 60}
MIN_TRAIN_ROWS = {"Hourly": 24 * 30, "Daily": 100}
MAX_RETRIES: int = 2                           # stricter-cleaning retries when a model misses tolerance
ACCEPT_REL_MAE: float = 0.06                   # accepted if val MAE <= 6 % of the unit's median output
MAPE_FLOOR_MW: float = 1.0
AMBIENT_MONOTONE: bool = True                  # output may not rise with ambient (air-cooled condensing)

# --- support / extrapolation -------------------------------------------------------------------------
KNN_K: int = 10
SUPPORT_BANDS: Tuple[float, float, float] = (0.50, 0.90, 0.99)
RANGE_PCTL: Tuple[float, float] = (1.0, 99.0)
SUPPORT_MAX_ROWS: int = 6000

# --- diagnosis ---------------------------------------------------------------------------------------
DIAG_K_MAE: float = 3.0            # a residual beyond max(k*val MAE, val P95) is investigated

# --- forecast / probability --------------------------------------------------------------------------
FORECAST_WEEKS: int = 7
MC_SAMPLES_DEFAULT: int = 150

# --- Tarutung weather ---------------------------------------------------------------------------------
TARUTUNG = {"name": "Tarutung, North Tapanuli", "lat": 2.0167, "lon": 98.9667}
TZ = "Asia/Jakarta"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
P_ATM_BAR: float = 1.01325          # gauge → absolute conversion (stated assumption; ~0.3 kJ/kg effect)

# --- calculator --------------------------------------------------------------------------------------
URC_NET_MW: float = 123.64          # plant URC used for the "% of URC" tile (edit to your current value)
CALC_BASELINE_DAYS: int = 30        # "Reset to the last 30 days"
MATCH_DAYS: int = 7                 # "Match current output": bias over the last 7 full days

# --- plotting (fixed categorical order; colour follows the unit, never its rank) ----------------------
DARK: bool = True                   # dark navy GUI and charts
if DARK:   # dark-surface steps of the same eight hues
    SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
    INK, INK2, GRID, PANEL = "#eef1f6", "#9aa3b5", "#2a3654", "#13203a"
else:
    SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    INK, INK2, GRID, PANEL = "#191919", "#666666", "#e6e6e6", "#ffffff"


def unit_color(u: str) -> str:
    for cfg in PLANT.values():
        if u == cfg["stg"]:
            return SERIES[6]
        if u in cfg["steam_oecs"]:
            return SERIES[cfg["steam_oecs"].index(u)]
        if u in cfg["brine_oecs"]:
            return SERIES[4 + cfg["brine_oecs"].index(u)]
    return INK2


def unit_kind(u: str) -> str:
    for cfg in PLANT.values():
        if u == cfg["stg"]:
            return "stg"
        if u in cfg["steam_oecs"]:
            return "steam_oec"
        if u in cfg["brine_oecs"]:
            return "brine_oec"
    return "other"


def unit_nil(u: str) -> str:
    for nil, cfg in PLANT.items():
        if u in [cfg["stg"]] + cfg["steam_oecs"] + cfg["brine_oecs"]:
            return nil
    return ""


# %% [markdown]
# ## 3. Workbook reader
# The sheet is read cell-by-cell with `openpyxl` (read-only). The header block is the rows above the
# numeric index row (`1, 2, 3 …`); leading columns before the index start are dropped, which aligns
# `DGR_Daily` (4 leading helper columns) with `DGR_Hourly`.

# %%
import openpyxl


@dataclass
class RawSheet:
    path: str
    sheet: str
    resolution: str
    header_rows: List[List[str]]
    values: List[List[Any]]
    n_cols: int
    offset: int
    index_row: int
    n_lines: int
    bad_tokens: pd.DataFrame
    repaired_tokens: pd.DataFrame
    notes: List[str] = field(default_factory=list)


_NUM_RE = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")


def repair_token(tok: str) -> Tuple[Optional[float], str]:
    """Parse a text cell. Returns (value, status) with status 'ok' | 'repaired' | 'bad'.

    Repairs seen in this workbook: numbers stored as text ('93.78'), a thousands separator
    written as a dot ('1.301.1020509' → 1301.1020509) and decimal commas.
    """
    t = str(tok).strip().replace(" ", "")
    if t == "":
        return None, "blank"
    if _NUM_RE.match(t):
        return float(t), "repaired"
    if t.count(".") > 1 and re.fullmatch(r"-?[\d.]+", t):
        head, tail = t.rsplit(".", 1)
        return float(head.replace(".", "") + "." + tail), "repaired"
    if re.fullmatch(r"-?\d+,\d+", t):
        return float(t.replace(",", ".")), "repaired"
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+,\d+", t):
        return float(t.replace(".", "").replace(",", ".")), "repaired"
    return None, "bad"


def read_dgr_sheet(path: str, sheet: str, resolution: str) -> RawSheet:
    os.makedirs(CACHE_DIR, exist_ok=True)
    st = os.stat(path)
    key = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{sheet}|v2".encode()).hexdigest()
    cache = os.path.join(CACHE_DIR, f"{key}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            return pickle.load(fh)

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet not in wb.sheetnames:
        raise ValueError(f"Sheet '{sheet}' not found. Available: {wb.sheetnames}")
    rows = [list(r) for r in wb[sheet].iter_rows(values_only=True)]
    wb.close()
    if not rows:
        raise ValueError(f"Sheet '{sheet}' is empty.")

    # --- locate the 1..N index row and the column offset
    index_row, offset = None, 0
    for i, r in enumerate(rows[:20]):
        toks = [str(v).strip() for v in r]
        if "1" in toks:
            j = toks.index("1")
            seq = toks[j:j + 10]
            if seq == [str(k) for k in range(1, 11)]:
                index_row, offset = i, j
                break
    if index_row is None:
        raise ValueError("Could not find the numeric index row (1, 2, 3 …) under the header.")

    width = max(len(r) for r in rows[:index_row + 1])
    hdr = [[("" if v is None else str(v).strip()) for v in (r + [None] * width)[offset:width]]
           for r in rows[:index_row]]
    n_cols = width - offset

    bad: Dict[str, int] = {}
    rep: Dict[str, int] = {}
    data: List[List[Any]] = []
    for r in rows[index_row + 1:]:
        r = (r + [None] * width)[offset:width]
        if not isinstance(r[0], (_dt.datetime, _dt.date)):
            continue
        out = r[:3]
        for v in r[3:]:
            if v is None or isinstance(v, (int, float)):
                out.append(None if v is None else float(v))
            elif isinstance(v, (_dt.datetime, _dt.time)):
                out.append(None)
            else:
                val, status = repair_token(v)
                if status == "bad":
                    bad[str(v)] = bad.get(str(v), 0) + 1
                elif status == "repaired":
                    rep[str(v)] = rep.get(str(v), 0) + 1
                out.append(val)
        data.append(out)

    notes = [f"Sheet '{sheet}': {len(rows):,} lines, {len(hdr)} header rows, index row at line "
             f"{index_row + 1}, {offset} leading helper column(s) dropped.",
             f"{len(data):,} dated observation rows read."]
    raw = RawSheet(path=path, sheet=sheet, resolution=resolution, header_rows=hdr, values=data,
                   n_cols=n_cols, offset=offset, index_row=index_row, n_lines=len(rows),
                   bad_tokens=pd.DataFrame(sorted(bad.items(), key=lambda kv: -kv[1]),
                                           columns=["token", "count"]),
                   repaired_tokens=pd.DataFrame(sorted(rep.items(), key=lambda kv: -kv[1])[:50],
                                                columns=["token", "count"]),
                   notes=notes)
    with open(cache, "wb") as fh:
        pickle.dump(raw, fh)
    return raw


# %% [markdown]
# ## 4. Header reconstruction
# Two conventions live in one sheet: the upstream block (wells, separators, injection, WJR) names the
# equipment on header row 2, while the equipment block (STG / OEC / Total Plant …) names it on row 1.

# %%
EQUIP_SLUG = {
    "STG 10": "STG10", "STG 20": "STG20", "BOP": "BOP",
    "OEC 11": "OEC11", "OEC 12": "OEC12", "OEC 13": "OEC13", "OEC 14": "OEC14",
    "OEC 21": "OEC21", "OEC 22": "OEC22", "OEC 23": "OEC23", "OEC 24": "OEC24",
    "OEC 1": "OEC1", "OEC 2": "OEC2", "OEC 3": "OEC3", "OEC 4": "OEC4",
    "Total Plant": "TotalPlant", "Steam Rate": "SteamRate",
    "Dilution Cond. Flow": "DilutionCondFlow", "Pump Seal Water Flow": "PumpSealWaterFlow",
    "Cond. from Bottoming Flow": "CondFromBottomingFlow", "LP Steam": "LPSteam",
    "STG Inlet": "STGInlet", "Amb, Temp,": "AmbTemp", "Brine (Common Header)": "BrineHeader",
}
EQUIP_TOKENS = set(EQUIP_SLUG)
SIDE_SCOPED = {"BOP", "TotalPlant", "SteamRate", "DilutionCondFlow", "PumpSealWaterFlow",
               "CondFromBottomingFlow", "LPSteam", "STGInlet", "AmbTemp", "BrineHeader"}
PARAM_SLUG = {
    "Gross": "Gross", "Net": "Net", "Cond.Disc.Temp": "CondDiscTemp", "Cond. Disc. Flow": "CondDiscFlow",
    "Brine Inlet Flow": "BrineInletFlow", "In Press": "InPress", "In. Temp.": "InTemp",
    "Ex. Press.": "ExPress", "Ex. Temp": "ExTemp", "Steam Flow, tph": "SteamFlow", "Pressure": "Press",
    "Press.": "Press", "Temp,": "Temp", "Temp.": "Temp", "Flow": "Flow", "Total NIL": "TotalNIL",
}


def _slug(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z]+", " ", str(text)).strip()
    return "".join(w[:1].upper() + w[1:] for w in text.split())


def _ffill(seq: Sequence[str], reset_at: Optional[Sequence[bool]] = None) -> List[str]:
    out, last = [], ""
    for i, c in enumerate(seq):
        if reset_at is not None and reset_at[i]:
            last = ""
        if str(c).strip():
            last = str(c).strip()
        out.append(last)
    return out


def classify_role(name: str) -> str:
    n = name.lower()
    if re.search(r"(gross|net)_mw$", n):
        return "power_gross" if "gross" in n else "power_net"
    if n.endswith("_mvar"):
        return "reactive"
    if "servicehours" in n:
        return "service_hours"
    if n.startswith("meter_"):
        return "energy_meter"
    if "steamrate" in n:
        return "derived_ratio"
    if "totalplant" in n or "totalnil" in n or "generationnil" in n:
        return "derived_total"
    if "ambtemp" in n:
        return "ambient"
    if re.search(r"flow|t_?hr$|tph|steamout|brineout|condensate|_th$", n):
        return "flow"
    if re.search(r"press|whp|barg", n):
        return "pressure"
    if re.search(r"temp|wht|_oc$|_cw$|_ccw$", n):
        return "temperature"
    if "open" in n:
        return "valve"
    return "other"


@dataclass
class ColumnMap:
    frame: pd.DataFrame
    canonical: List[str]


def build_column_map(raw: RawSheet) -> ColumnMap:
    hdr = [list(h) for h in raw.header_rows]
    while len(hdr) < 4:
        hdr.append([""] * raw.n_cols)
    l0, l1, l2, l3 = hdr[0], hdr[1], hdr[2], hdr[3]
    n = raw.n_cols
    eq_idx = [i for i, v in enumerate(l0) if v in EQUIP_TOKENS]
    if not eq_idx:
        raise ValueError("No equipment block (STG / OEC) detected on header row 1.")
    eq_start = min(eq_idx)
    side2 = next((i for i, v in enumerate(l0) if v == "STG 20"), n)
    meter_start = next((i for i in range(eq_start, n)
                        if re.search(r"Service Hours|MWH|Gross-HL", l1[i], flags=re.I)), n)
    new_equip = [bool(l0[i]) for i in range(n)]
    eq_ff, param_ff = _ffill(l0), _ffill(l1, reset_at=new_equip)
    grp_ff, item_ff = _ffill(l1), _ffill(l2)

    records, canon, seen = [], [], {}
    for i in range(n):
        equip = parameter = unit = ""
        side = None
        if i < 3:
            block, name = "time", ["Date", "Hour", "DateHour"][i]
        elif i < eq_start:
            block = "upstream"
            if i < 7 and "Generation NIL" in grp_ff[i]:
                block, equip = "generation", grp_ff[i].replace(" ", "")
                parameter = l2[i] or ""
                name = "_".join(x for x in (_slug(equip), _slug(parameter)) if x)
            else:
                equip, parameter, unit = grp_ff[i], item_ff[i], l3[i]
                name = "_".join(x for x in (_slug(equip), _slug(parameter), _slug(unit)) if x)
        elif i < meter_start:
            block = "equipment"
            side = 1 if i < side2 else 2
            equip = EQUIP_SLUG.get(eq_ff[i], _slug(eq_ff[i]))
            parameter = PARAM_SLUG.get(param_ff[i], _slug(param_ff[i]))
            unit = l2[i]
            if equip == "BrineHeader" and parameter == "TotalNIL":
                equip, parameter, side = "Plant", "TotalNIL", None
            prefix = f"NIL{side}_" if (equip in SIDE_SCOPED and side) else ""
            name = prefix + "_".join(x for x in (equip, parameter, _slug(unit)) if x)
        else:
            block, equip = "meter", "PlantMeter"
            parameter, unit = grp_ff[i] or l2[i], l2[i]
            name = "Meter_" + "_".join(x for x in (_slug(parameter), _slug(unit)) if x) if parameter else ""
        if not name or name == "Meter_":
            name = f"UNMAPPED_{i}"
        if name in seen:
            seen[name] += 1
            name = f"{name}__{seen[name]}"
        else:
            seen[name] = 0
        canon.append(name)
        records.append({"raw_col": i + 1 + raw.offset, "block": block, "canonical": name,
                        "meaning": " / ".join(p for p in (l0[i], l1[i], l2[i], l3[i]) if p),
                        "equipment": equip, "parameter": parameter, "unit": unit, "nil_side": side})
    frame = pd.DataFrame(records)
    frame["role"] = frame["canonical"].map(classify_role)
    return ColumnMap(frame=frame, canonical=canon)


# %% [markdown]
# ## 5. Numeric frame and timestamp reconstruction
# Hourly blocks run 01:00 → 24:00 per date. The 24:00 reading is written as `00:00` or `23:59:59`
# (one row at `00:59:59.995`), so each reading is stamped by its position inside its date block
# (hour-ending convention). The daily sheet keeps one row per date.

# %%
@dataclass
class TimeReport:
    start: pd.Timestamp
    end: pd.Timestamp
    n_obs: int
    interval: str
    n_duplicates: int
    n_missing: int
    missing_examples: List[str]
    rule: str


def build_frame(raw: RawSheet, cmap: ColumnMap) -> Tuple[pd.DataFrame, TimeReport]:
    df = pd.DataFrame(raw.values, columns=cmap.canonical)
    date = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
    if raw.resolution == "Hourly":
        pos = df.groupby(date).cumcount() + 1
        size = date.map(date.value_counts())
        hr = pd.to_datetime(df["DateHour"], errors="coerce")
        hour_val = (hr - hr.dt.normalize()).dt.total_seconds() / 3600.0
        hour_val = np.where(hour_val.round() == 0, 24, hour_val.round())
        ts = np.where(size == 24, date + pd.to_timedelta(pos, unit="h"),
                      date + pd.to_timedelta(hour_val, unit="h"))
        ts = pd.to_datetime(pd.Series(ts, index=df.index))
        rule = "hour-ending: position inside each 24-row date block (00:00 / 23:59:59 = 24:00)"
        freq = "h"
    else:
        ts = date
        rule = "one row per calendar date"
        freq = "D"
    df = df.drop(columns=["Date", "Hour", "DateHour"])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.index = pd.DatetimeIndex(ts, name="timestamp")
    df = df[df.index.notna()].sort_index()
    dup = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="first")]
    full = pd.date_range(df.index.min(), df.index.max(), freq=freq)
    missing = full.difference(df.index)
    rep = TimeReport(start=df.index.min(), end=df.index.max(), n_obs=len(df), interval=freq,
                     n_duplicates=dup, n_missing=len(missing),
                     missing_examples=[str(m) for m in missing[:10]], rule=rule)
    df = df.reindex(full)          # regular grid; missing stamps stay NaN, never invented
    df.index.name = "timestamp"
    return df, rep

# %% [markdown]
# ## 6. Schema resolver — maps plant units onto reconstructed column names
# Steam-fed (bottoming) OECs have no inlet P/T or steam-flow element. Their throughput is the
# condensate discharge flow (CW + CCW), used as a proxy and labelled as such everywhere.

# %%
@dataclass
class UnitSchema:
    unit: str
    kind: str
    nil: str
    side: int
    gross: Optional[str]
    net: Optional[str]
    flow: Optional[str] = None
    flow_is_proxy: bool = False
    flow_parts: List[str] = field(default_factory=list)
    temps: List[str] = field(default_factory=list)
    press: List[str] = field(default_factory=list)
    inputs: List[str] = field(default_factory=list)      # own process inputs (for consistency checks)


@dataclass
class Schema:
    units: Dict[str, UnitSchema]
    shared: Dict[int, Dict[str, str]]
    missing: List[str]


def resolve_schema(cols: Sequence[str]) -> Schema:
    have = set(cols)
    missing: List[str] = []

    def pick(name: str) -> Optional[str]:
        if name in have:
            return name
        missing.append(name)
        return None

    units: Dict[str, UnitSchema] = {}
    for nil, cfg in PLANT.items():
        side, stg = cfg["side"], cfg["stg"]
        units[stg] = UnitSchema(stg, "stg", nil, side, gross=pick(f"{stg}_Gross_MW"), net=None,
                                flow=pick(f"{stg}_SteamFlow"),
                                press=[c for c in (f"NIL{side}_STGInlet_Press_Barg",) if c in have],
                                temps=[c for c in (f"NIL{side}_STGInlet_Temp_OC",) if c in have])
        units[stg].inputs = [c for c in [units[stg].flow] + units[stg].press + units[stg].temps if c]
        for u in cfg["steam_oecs"]:
            parts = [c for c in (f"{u}_CondDiscFlow_CW", f"{u}_CondDiscFlow_CCW") if c in have]
            temps = [c for c in (f"{u}_CondDiscTemp_CW", f"{u}_CondDiscTemp_CCW") if c in have]
            units[u] = UnitSchema(u, "steam_oec", nil, side, gross=pick(f"{u}_Gross_MW"),
                                  net=pick(f"{u}_Net_MW"), flow=f"{u}_CondDiscFlow_TOT" if parts else None,
                                  flow_is_proxy=True, flow_parts=parts, temps=temps, inputs=parts + temps)
            missing += [f"{u} inlet pressure (not instrumented)", f"{u} inlet temperature (not instrumented)",
                        f"{u} steam-flow element (not instrumented; condensate proxy used)"]
        for u in cfg["brine_oecs"]:
            units[u] = UnitSchema(u, "brine_oec", nil, side, gross=pick(f"{u}_Gross_MW"),
                                  net=pick(f"{u}_Net_MW"), flow=pick(f"{u}_BrineInletFlow_Tph"),
                                  temps=[c for c in (f"{u}_InTemp_OC", f"{u}_ExTemp_OC") if c in have],
                                  press=[c for c in (f"{u}_InPress_Barg", f"{u}_ExPress_Barg") if c in have])
            units[u].inputs = [c for c in (units[u].flow, f"{u}_InPress_Barg", f"{u}_InTemp_OC") if c and c in have]

    shared: Dict[int, Dict[str, str]] = {}
    for side in (1, 2):
        d = {}
        for role, col in [
            ("stg_press", f"NIL{side}_STGInlet_Press_Barg"), ("stg_temp", f"NIL{side}_STGInlet_Temp_OC"),
            ("amb_temp_raw", f"NIL{side}_AmbTemp_OC"), ("brine_hdr_flow", f"NIL{side}_BrineHeader_Flow_TH"),
            ("brine_hdr_press", f"NIL{side}_BrineHeader_Press_Barg"),
            ("brine_hdr_in_temp", f"NIL{side}_BrineHeader_InTemp_OC"),
            ("brine_hdr_ex_temp", f"NIL{side}_BrineHeader_ExTemp_OC"),
            ("lp_steam_temp", f"NIL{side}_LPSteam_Temp_OC"), ("lp_steam_press", f"NIL{side}_LPSteam_Press_Barg"),
            ("dilution_cond", f"NIL{side}_DilutionCondFlow_TPH"), ("pump_seal", f"NIL{side}_PumpSealWaterFlow_TPH"),
            ("cond_bottoming", f"NIL{side}_CondFromBottomingFlow_TH"),
        ]:
            if col in have:
                d[role] = col
        d["amb_temp"] = "Plant_AmbTemp_OC"           # consensus channel built by the cleaner
        d["amb_roll"] = "Plant_AmbTemp_roll"
        shared[side] = d
    return Schema(units=units, shared=shared, missing=sorted(set(missing)))


def unit_flow_series(df: pd.DataFrame, u: UnitSchema) -> Optional[pd.Series]:
    if u.flow_parts:
        parts = [df[c] for c in u.flow_parts if c in df.columns]
        if not parts:
            return None
        s = pd.concat(parts, axis=1).sum(axis=1, min_count=1)
        return s
    if u.flow and u.flow in df.columns:
        return df[u.flow]
    return None


# %% [markdown]
# ## 7. Advanced cleaning pipeline
# Every cell that is changed is recorded in a fault-code mask, so later diagnosis can say *why* a
# value is missing or reconstructed. Values are voided only for physically defensible reasons;
# statistically unusual but physically possible operation is kept.
#
# | code | stage | action |
# |---:|---|---|
# | 1 | missing in source (blank / `#VALUE!` / `n/a` / `#REF!`) | stays NaN |
# | 2 | outside physical limit for the variable | voided |
# | 3 | ambient sensor outside the site climate band, or disagreeing with its twin | voided |
# | 4 | isolated spike (Hampel, robust MAD) | voided |
# | 5 | frozen sensor (identical non-zero value for 24 h hourly / 7 d daily) | voided (power: flagged) |
# | 6 | zero reading while the unit is generating (instrument fail written as 0) | voided |
# | 7 | net output above gross output | net voided |
# | +20 | short gap on an input channel, time-interpolated (code = reason + 20) | reconstructed |

# %%
FAULT_LABEL = {0: "ok", 1: "missing in source", 2: "outside physical limit", 3: "ambient sanity",
               4: "isolated spike", 5: "frozen sensor", 6: "zero while running", 7: "net > gross",
               8: "interpolated short gap", 9: "frozen (flag only)"}


def fault_text(code: int) -> str:
    code = int(code)
    base = FAULT_LABEL.get(code % 20, "?")
    return base + (" → reconstructed" if code >= 20 else "")
ROLE_LIMIT = {"power_gross": "power_mw", "power_net": "power_mw", "reactive": "mvar", "flow": "flow_tph",
              "pressure": "pressure_barg", "temperature": "temperature_c", "service_hours": "service_hours",
              "ambient": "ambient_c"}
PROCESS_ROLES = ("flow", "pressure", "temperature", "ambient")


@dataclass
class CleanReport:
    log: pd.DataFrame
    stage_totals: pd.DataFrame
    n_rows: int
    missing_pct_before: float
    missing_pct_after: float
    ambient_note: str
    notes: List[str] = field(default_factory=list)


def _hampel(s: pd.Series, window: int, k: float, max_run: int) -> pd.Series:
    med = s.rolling(window, center=True, min_periods=max(3, window // 3)).median()
    resid = (s - med).abs()
    mad = resid.rolling(window * 2 + 1, center=True, min_periods=window // 2).median()
    scale = (1.4826 * mad).clip(lower=1e-6)
    out = (resid / scale) > k
    # also require a material absolute jump so tiny-noise channels are not over-flagged
    out &= resid > 0.02 * (s.abs().rolling(window * 4, center=True, min_periods=5).median() + 1e-6)
    grp = (out != out.shift()).cumsum()
    run = out.groupby(grp).transform("size")
    return (out & (run <= max_run)).fillna(False)


def _frozen(s: pd.Series, n_min: int) -> pd.Series:
    nz = s.where(s.abs() > 1e-9)
    grp = (nz != nz.shift()).cumsum()
    run = nz.groupby(grp).transform("size")
    return (nz.notna() & (run >= n_min)).fillna(False)


def clean_frame(df: pd.DataFrame, cmap: ColumnMap, resolution: str,
                strict: float = 1.0) -> Tuple[pd.DataFrame, pd.DataFrame, CleanReport]:
    """Staged cleaning. `strict` < 1 tightens spike and frozen thresholds (used by retries)."""
    out = df.copy()
    roles = dict(zip(cmap.frame["canonical"], cmap.frame["role"]))
    mask = pd.DataFrame(np.zeros(out.shape, dtype=np.int8), index=out.index, columns=out.columns)
    miss_before = float(out.isna().mean().mean() * 100)
    mask[out.isna()] = 1
    hp = HAMPEL[resolution]
    frz_n = max(3, int(round(FROZEN[resolution] * strict)))
    counts: Dict[str, Dict[str, int]] = {}

    def bump(col: str, code: int, n: int) -> None:
        if n:
            counts.setdefault(col, {}).setdefault(FAULT_LABEL[code], 0)
            counts[col][FAULT_LABEL[code]] += int(n)

    def void(col: str, m: pd.Series, code: int) -> None:
        m = m.fillna(False) & out[col].notna()
        if m.any():
            out.loc[m, col] = np.nan
            mask.loc[m, col] = code
            bump(col, code, m.sum())

    for col in out.columns:
        role = roles.get(col, "other")
        s = out[col]
        lim = ROLE_LIMIT.get(role)
        if lim:
            lo, hi = PHYS_LIMITS[lim]
            void(col, (s < lo) | (s > hi), 3 if role == "ambient" else 2)
        if role in PROCESS_ROLES + ("power_gross", "power_net") and out[col].notna().sum() > 100:
            void(col, _hampel(out[col], hp["window"], hp["k"] * strict, hp["max_run"]), 4)
        if role in PROCESS_ROLES and out[col].notna().sum() > 100:
            void(col, _frozen(out[col], frz_n), 5)
        elif role in ("power_gross", "power_net") and out[col].notna().sum() > 100:
            fz = _frozen(out[col], frz_n)
            mask.loc[fz & (mask[col] == 0), col] = 9
            bump(col, 9, fz.sum())

    # --- ambient consensus: two sensors measure the same air; disagreement > 3 °C voids the outlier
    a1, a2 = "NIL1_AmbTemp_OC", "NIL2_AmbTemp_OC"
    amb_note = ""
    if a1 in out.columns and a2 in out.columns:
        both = out[a1].notna() & out[a2].notna()
        dis = both & ((out[a1] - out[a2]).abs() > 3.0)
        if dis.any():
            w = HAMPEL[resolution]["window"]
            m1 = out[a1].rolling(w, center=True, min_periods=3).median()
            m2 = out[a2].rolling(w, center=True, min_periods=3).median()
            bad1 = dis & ((out[a1] - m1).abs() >= (out[a2] - m2).abs())
            void(a1, bad1, 3)
            void(a2, dis & ~bad1, 3)
        out["Plant_AmbTemp_OC"] = out[[a1, a2]].mean(axis=1)
        amb_note = (f"Ambient consensus: NIL-1 vs NIL-2 sensors differ by median "
                    f"{(df[a1] - df[a2]).abs()[both].median():.2f} °C; {int(dis.sum())} sample(s) "
                    "disagreeing by more than 3 °C had the outlying sensor voided.")
    else:
        col = a1 if a1 in out.columns else a2
        out["Plant_AmbTemp_OC"] = out[col] if col in out.columns else np.nan
    mask["Plant_AmbTemp_OC"] = np.where(out["Plant_AmbTemp_OC"].isna(), 1, 0).astype(np.int8)

    schema = resolve_schema(list(out.columns))
    # --- unit-level consistency
    for name, u in schema.units.items():
        if not u.gross or u.gross not in out.columns:
            continue
        running = out[u.gross] > MIN_RUN_MW
        for c in u.inputs:
            if c in out.columns:
                void(c, running & (out[c].abs() < 1e-6), 6)
        if u.kind != "stg":                       # shared STG inputs are checked under the STG
            pass
        if u.net and u.net in out.columns:
            void(u.net, out[u.net] > out[u.gross] + NET_OVER_GROSS_TOL_MW, 7)
    for side, d in schema.shared.items():
        stg = PLANT[f"NIL-{side}"]["stg"]
        g = schema.units[stg].gross
        if g in out.columns:
            run = out[g] > MIN_RUN_MW
            for role in ("lp_steam_temp", "lp_steam_press"):
                c = d.get(role)
                if c and c in out.columns:
                    void(c, run & (out[c].abs() < 1e-6), 6)
        bo = [schema.units[u].gross for u in PLANT[f"NIL-{side}"]["brine_oecs"]]
        brun = pd.concat([out[c] > MIN_RUN_MW for c in bo if c in out.columns], axis=1).any(axis=1)
        for role in ("brine_hdr_flow", "brine_hdr_press", "brine_hdr_in_temp"):
            c = d.get(role)
            if c and c in out.columns:
                void(c, brun & (out[c].abs() < 1e-6), 6)

    # --- short-gap interpolation on process inputs only (targets are never filled)
    lim = GAP_INTERP[resolution]
    for col in list(out.columns):
        if roles.get(col, "other") in PROCESS_ROLES or col == "Plant_AmbTemp_OC":
            s = out[col]
            if s.notna().sum() < 10:
                continue
            filled = s.interpolate(method="time", limit=lim, limit_area="inside")
            # only fill gaps whose total length is <= lim
            isn = s.isna()
            grp = (isn != isn.shift()).cumsum()
            glen = isn.groupby(grp).transform("size")
            ok = isn & (glen <= lim) & filled.notna()
            if ok.any():
                out.loc[ok, col] = filled[ok]
                # keep the original reason and add 20: "reason, then reconstructed"
                mask.loc[ok, col] = (mask.loc[ok, col].astype(int) + 20).astype(np.int8)
                bump(col, 8, ok.sum())

    # --- backward-looking ambient smoothing (6 h hourly / 7 d daily)
    win = 6 if resolution == "Hourly" else 7
    out["Plant_AmbTemp_roll"] = out["Plant_AmbTemp_OC"].shift(1).rolling(win, min_periods=2).mean()
    mask["Plant_AmbTemp_roll"] = 0

    rows = [{"column": c, "role": roles.get(c, "derived"), **v} for c, v in counts.items()]
    log = pd.DataFrame(rows).fillna(0)
    if len(log):
        num = [c for c in log.columns if c not in ("column", "role")]
        log[num] = log[num].astype(int)
        log = log.sort_values("column").reset_index(drop=True)
    vc = pd.Series(mask.to_numpy().ravel()).value_counts()
    reason = vc.groupby(vc.index % 20).sum().rename(index=FAULT_LABEL)
    stage = reason.rename("cells").reset_index().rename(columns={"index": "stage"})
    stage = stage[stage["stage"] != "ok"]
    stage = pd.concat([stage, pd.DataFrame([{"stage": "of which reconstructed by short-gap interpolation",
                                             "cells": int(vc[vc.index >= 20].sum())}])], ignore_index=True)
    rep = CleanReport(log=log, stage_totals=stage, n_rows=len(out), missing_pct_before=miss_before,
                      missing_pct_after=float(out.isna().mean().mean() * 100), ambient_note=amb_note,
                      notes=["Zeros are not treated as missing on their own: a zero on a unit's process "
                             "input is voided only while that unit is generating.",
                             "Targets (MW) are never interpolated; only process inputs with short gaps are.",
                             "Power channels that are frozen are flagged, not deleted (a flat output at the "
                             "limiter is real)."])
    return out, mask, rep


# %% [markdown]
# ## 8. Operating state, transients and steady-state filter

# %%
@dataclass
class StateReport:
    flags: pd.DataFrame
    segments: pd.DataFrame
    summary: pd.DataFrame


def build_operating_state(df: pd.DataFrame, schema: Schema, resolution: str) -> Tuple[pd.DataFrame, StateReport]:
    flags = pd.DataFrame(index=df.index)
    segs, summ = [], []
    min_out = MIN_OUTAGE_HOURS if resolution == "Hourly" else MIN_OUTAGE_DAYS
    buf = TRANSIENT_BUFFER[resolution]
    for name, u in schema.units.items():
        g = df[u.gross] if u.gross in df.columns else pd.Series(np.nan, index=df.index)
        running = (g > MIN_RUN_MW).fillna(False)
        state = pd.Series(np.where(g.isna(), "NO-DATA", np.where(running, "RUNNING", "STOPPED")), index=df.index)
        stopped = state.eq("STOPPED")
        grp = (stopped != stopped.shift()).cumsum()
        size = stopped.groupby(grp).transform("size")
        state = state.mask(stopped & (size >= min_out), "OUTAGE").mask(stopped & (size < min_out), SHORT_STOP_LABEL)
        flags[f"{name}_state"] = state
        flags[f"{name}_running"] = state.eq("RUNNING")
        # transient: near a state change or a large ramp
        change = running.ne(running.shift()).fillna(False)
        near = change.copy()
        for k in range(1, buf + 1):
            near |= change.shift(k, fill_value=False) | change.shift(-k, fill_value=False)
        p99 = float(g[running].quantile(0.99)) if running.any() else 1.0
        ramp = g.diff().abs() > STEADY_RAMP_FRAC * max(p99, 1.0)
        flags[f"{name}_steady"] = running & ~near & ~ramp.fillna(False)
        k = (state != state.shift()).cumsum()
        for _, blk in pd.DataFrame({"s": state, "k": k}).query("s == 'OUTAGE'").groupby("k"):
            segs.append({"unit": name, "start": blk.index.min(), "end": blk.index.max(), "samples": len(blk)})
        vc = state.value_counts()
        summ.append({"unit": name, "group": GROUP_LABELS[u.kind], "nil": u.nil,
                     "running": int(vc.get("RUNNING", 0)), "steady": int(flags[f"{name}_steady"].sum()),
                     "trip/low-load": int(vc.get(SHORT_STOP_LABEL, 0)), "outage": int(vc.get("OUTAGE", 0)),
                     "no data": int(vc.get("NO-DATA", 0)),
                     "availability %": round(100 * float(running.mean()), 1),
                     "last running": state[state.eq("RUNNING")].index.max()})
    for nil, cfg in PLANT.items():
        side = cfg["side"]
        flags[f"NIL{side}_n_steam_oec"] = flags[[f"{u}_running" for u in cfg["steam_oecs"]]].sum(axis=1)
        flags[f"NIL{side}_n_brine_oec"] = flags[[f"{u}_running" for u in cfg["brine_oecs"]]].sum(axis=1)
    segdf = pd.DataFrame(segs, columns=["unit", "start", "end", "samples"]).sort_values("samples", ascending=False)
    return flags, StateReport(flags=flags, segments=segdf, summary=pd.DataFrame(summ))


# %% [markdown]
# ## 9. Steam / water properties (IAPWS-IF97) and enthalpy features
# Lookup tables are built once with `iapws` and then interpolated, so enthalpy for 25 000 hourly rows
# costs milliseconds. Gauge pressures are converted with `P_ATM_BAR` (stated assumption).

# %%
class SteamTables:
    def __init__(self) -> None:
        self.ok = False
        self.source = "approximate correlations (iapws unavailable)"
        try:
            from iapws import IAPWS97
            self.P = np.geomspace(0.05, 60.0, 160)                     # bar abs
            self.Tsat = np.array([IAPWS97(P=p / 10, x=1).T - 273.15 for p in self.P])
            self.hg = np.array([IAPWS97(P=p / 10, x=1).h for p in self.P])
            self.T = np.linspace(1.0, 300.0, 300)
            self.hf = np.array([IAPWS97(T=t + 273.15, x=0).h for t in self.T])
            self.vf = np.array([IAPWS97(T=t + 273.15, x=0).v for t in self.T])
            self.psat = np.array([IAPWS97(T=t + 273.15, x=0).P * 10 for t in self.T])
            Ps, Ts = np.geomspace(0.05, 60.0, 45), np.linspace(40.0, 350.0, 63)
            H = np.full((len(Ps), len(Ts)), np.nan)
            for i, p in enumerate(Ps):
                tsat = IAPWS97(P=p / 10, x=1).T - 273.15
                for j, t in enumerate(Ts):
                    if t > tsat:
                        H[i, j] = IAPWS97(P=p / 10, T=t + 273.15).h
            from scipy.interpolate import RegularGridInterpolator
            Hf = pd.DataFrame(H).T.bfill().T.to_numpy()                  # fill sub-saturation cells
            self._sup = RegularGridInterpolator((np.log(Ps), Ts), Hf, bounds_error=False, fill_value=None)
            self.ok, self.source = True, "IAPWS-IF97 (iapws), interpolated tables"
        except Exception:                                             # noqa: BLE001
            pass

    def tsat(self, p_abs):
        p = np.asarray(p_abs, float)
        return np.interp(np.log(np.clip(p, 0.05, 60)), np.log(self.P), self.Tsat) if self.ok else 100 + 26.6 * np.log(np.clip(p, 0.05, 60))

    def h_vapour(self, p_abs, t_c=None):
        """Steam enthalpy: saturated vapour unless measured T is > 2 K above saturation."""
        p = np.asarray(p_abs, float)
        if not self.ok:
            return 2675.0 + 18.0 * np.log(np.clip(p, 0.05, 60))
        hg = np.interp(np.log(np.clip(p, 0.05, 60)), np.log(self.P), self.hg)
        if t_c is None:
            return np.where(np.isfinite(p), hg, np.nan)
        t = np.asarray(t_c, float)
        sup = (t > self.tsat(p) + 2.0) & np.isfinite(t) & np.isfinite(p)
        h = hg.copy()
        if sup.any():
            pts = np.column_stack([np.log(np.clip(p[sup], 0.05, 60)), np.clip(t[sup], 40, 350)])
            h[sup] = self._sup(pts)
        return np.where(np.isfinite(p), h, np.nan)

    def h_liquid(self, t_c, p_abs=None):
        t = np.asarray(t_c, float)
        if not self.ok:
            return 4.186 * t
        tt = np.clip(t, 1, 300)
        h = np.interp(tt, self.T, self.hf)
        if p_abs is not None:
            p = np.asarray(p_abs, float)
            dp = np.clip(p - np.interp(tt, self.T, self.psat), 0, None)
            h = h + np.interp(tt, self.T, self.vf) * dp * 100.0       # v·ΔP, bar→kPa
        return np.where(np.isfinite(t), h, np.nan)


STEAM: Optional[SteamTables] = None


def steam_tables() -> SteamTables:
    global STEAM
    if STEAM is None:
        STEAM = SteamTables()
    return STEAM


def add_thermo_features(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Inlet enthalpy and thermal input per unit (chart variables, not model inputs)."""
    stp = steam_tables()
    out = df.copy()
    for name, u in schema.units.items():
        if u.flow_parts:
            out[u.flow] = unit_flow_series(df, u)
            if u.temps:
                out[f"{name}_CondDiscTemp_AVG"] = df[u.temps].mean(axis=1)
    for nil, cfg in PLANT.items():
        side, sh = cfg["side"], schema.shared[cfg["side"]]
        stg = schema.units[cfg["stg"]]
        p, t = sh.get("stg_press"), sh.get("stg_temp")
        if p and t:
            h = stp.h_vapour(out[p] + P_ATM_BAR, out[t])
            out[f"{stg.unit}_InH_kJkg"] = h
            out[f"{stg.unit}_InT_C"] = out[t]
            if stg.flow in out.columns:
                out[f"{stg.unit}_Qin_MWth"] = out[stg.flow] / 3.6 * h / 1000.0
        lp_p, lp_t = sh.get("lp_steam_press"), sh.get("lp_steam_temp")
        h_lp = stp.h_vapour(out[lp_p] + P_ATM_BAR, out[lp_t]) if (lp_p and lp_t) else None
        for o in cfg["steam_oecs"]:
            uo = schema.units[o]
            if h_lp is not None:
                out[f"{o}_InH_kJkg"] = h_lp
                out[f"{o}_InT_C"] = out[lp_t]
                if uo.flow in out.columns and f"{o}_CondDiscTemp_AVG" in out.columns:
                    dh = h_lp - stp.h_liquid(out[f"{o}_CondDiscTemp_AVG"])
                    out[f"{o}_Qin_MWth"] = out[uo.flow] / 3.6 * dh / 1000.0
        for o in cfg["brine_oecs"]:
            ti, pi_ = f"{o}_InTemp_OC", f"{o}_InPress_Barg"
            te, pe = f"{o}_ExTemp_OC", f"{o}_ExPress_Barg"
            if ti in out.columns:
                hin = stp.h_liquid(out[ti], out[pi_] + P_ATM_BAR if pi_ in out.columns else None)
                out[f"{o}_InH_kJkg"] = hin
                out[f"{o}_InT_C"] = out[ti]
                if te in out.columns and schema.units[o].flow in out.columns:
                    hex_ = stp.h_liquid(out[te], out[pe] + P_ATM_BAR if pe in out.columns else None)
                    out[f"{o}_Qin_MWth"] = out[schema.units[o].flow] / 3.6 * (hin - hex_) / 1000.0
    out = out.copy()
    for c in [c for c in out.columns if c.endswith(("_Qin_MWth", "_InH_kJkg"))]:
        out.loc[(out[c] <= 0) | ~np.isfinite(out[c]), c] = np.nan
    return out


# %% [markdown]
# ## 10. Feature engineering and leakage registry

# %%
LEAKAGE_PATTERNS = [
    (r"_Gross_MW$|_Net_MW$", "unit electrical output — target-side quantity"),
    (r"_MVAR$|_BOP_MW$", "electrical quantity measured at the generator / BOP bus"),
    (r"TotalPlant|TotalNIL|GenerationNIL", "algebraic sum of the unit outputs"),
    (r"SteamRate", "flow / MW ratio — contains the target"),
    (r"^Meter_", "post-hoc energy accounting and service hours"),
    (r"_Qin_MWth$|_ExTemp|_ExPress", "outcome of operation (outlet state), chart use only"),
]


def leakage_registry(cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        for pat, why in LEAKAGE_PATTERNS:
            if re.search(pat, c):
                rows.append({"column": c, "excluded_because": why})
                break
    return pd.DataFrame(rows)


def add_calendar(df: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    idx = out.index
    out["cal_month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    out["cal_month_cos"] = np.cos(2 * np.pi * idx.month / 12)
    out["cal_years_since_start"] = (idx - t0).days / 365.25
    return out


def build_feature_frame(df: pd.DataFrame, flags: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    out = add_thermo_features(df, schema)
    out = add_calendar(out, df.index.min())
    extra = {}
    for nil, cfg in PLANT.items():
        side = cfg["side"]
        for u in [cfg["stg"]] + cfg["steam_oecs"] + cfg["brine_oecs"]:
            extra[f"cfg_{u}_active"] = flags[f"{u}_running"].astype(int)
        extra[f"cfg_NIL{side}_n_steam_oec"] = flags[f"NIL{side}_n_steam_oec"]
        extra[f"cfg_NIL{side}_n_brine_oec"] = flags[f"NIL{side}_n_brine_oec"]
    return pd.concat([out, pd.DataFrame(extra, index=out.index)], axis=1)


def feature_set_for(unit: str, schema: Schema, cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    u = schema.units[unit]
    side, sh, cfg = u.side, schema.shared[u.side], PLANT[u.nil]
    have = set(cols)
    feats: List[str] = []
    notes: List[str] = []

    def add(c: Optional[str]) -> None:
        if c and c in have and c not in feats:
            feats.append(c)

    stg = schema.units[cfg["stg"]]
    if u.kind in ("stg", "steam_oec"):
        add(stg.flow); add(sh.get("stg_press")); add(sh.get("stg_temp"))
        notes.append("STG inlet conditions drive the steam-fed train.")
    if u.kind == "steam_oec":
        add(u.flow)
        for t in u.temps:
            add(t)
        for sib in cfg["steam_oecs"]:
            add(f"cfg_{sib}_active")
        add(f"cfg_NIL{side}_n_steam_oec")
        add(sh.get("lp_steam_press")); add(sh.get("lp_steam_temp"))
        add(sh.get("dilution_cond")); add(sh.get("cond_bottoming"))
        notes.append(f"{unit} throughput = condensate discharge flow (CW + CCW), a proxy: no steam-flow "
                     "element or inlet P/T exists on this unit.")
    if u.kind == "brine_oec":
        add(u.flow); add(f"{unit}_InPress_Barg"); add(f"{unit}_InTemp_OC")
        add(sh.get("brine_hdr_flow")); add(sh.get("brine_hdr_press")); add(sh.get("brine_hdr_in_temp"))
        for sib in cfg["brine_oecs"]:
            add(f"cfg_{sib}_active")
        add(f"cfg_NIL{side}_n_brine_oec")
        notes.append(f"{unit} outlet P/T excluded: outcome of operation, not a settable input.")
    if u.kind == "stg":
        add(sh.get("lp_steam_press")); add(sh.get("lp_steam_temp"))
        add(sh.get("cond_bottoming")); add(sh.get("dilution_cond"))
        add(f"cfg_NIL{side}_n_steam_oec")
        for sib in cfg["steam_oecs"]:
            add(f"cfg_{sib}_active")
    add(sh.get("amb_temp")); add(sh.get("amb_roll"))
    for c in ("cal_month_sin", "cal_month_cos", "cal_years_since_start"):
        add(c)
    notes.append("Ambient = consensus of the NIL-1 / NIL-2 sensors after cleaning.")
    notes.append("cal_years_since_start carries slow resource / equipment drift; it extrapolates beyond "
                 "the data window and is flagged by the support check.")
    return feats, notes

# %% [markdown]
# ## 11. Chronological split, model zoo and lowest-error selection
# * Global calendar split (70 / 15 / 15 %). Rows used for training and scoring are steady running
#   points only (no start-up / shut-down samples, no outages).
# * Pass 1 trains every candidate and ranks them on the untouched validation window. A blend of the
#   two best non-baseline models is also scored.
# * Pass 2 (robust refit) computes out-of-fold residuals of the winner on the training window, drops
#   rows whose residual exceeds 5 robust sigma (rows the model itself identifies as data faults),
#   refits, and keeps whichever pass has the lower validation MAE.
# * A model is **accepted** only if validation MAE ≤ 6 % of the unit's median output. If not, the
#   unit is retrained on a stricter re-cleaning of the data (up to two retries) and the lowest-error
#   attempt is kept and labelled.

# %%
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:                                                # noqa: BLE001
    HAS_XGB = False


@dataclass
class SplitSpec:
    train_end: pd.Timestamp
    val_end: pd.Timestamp

    def masks(self, idx: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
        return {"train": idx <= self.train_end, "val": (idx > self.train_end) & (idx <= self.val_end),
                "test": idx > self.val_end}


def make_global_split(idx: pd.DatetimeIndex) -> SplitSpec:
    days = pd.DatetimeIndex(sorted(idx.unique()))
    return SplitSpec(train_end=days[int(len(days) * TRAIN_END_FRAC) - 1],
                     val_end=days[int(len(days) * VAL_END_FRAC) - 1])


def model_zoo(fast: bool = False, feats: Optional[Sequence[str]] = None) -> Dict[str, Tuple[Any, bool]]:
    """Candidates. With `feats`, tree models get a physical monotone constraint: output non-increasing in
    ambient temperature (air-cooled condensers lose capacity as the air warms)."""
    cst = None
    if feats is not None and AMBIENT_MONOTONE:
        cst = [-1 if f in ("Plant_AmbTemp_OC", "Plant_AmbTemp_roll") else 0 for f in feats]
        if not any(cst):
            cst = None
    zoo: Dict[str, Tuple[Any, bool]] = {
        "Median Baseline": (DummyRegressor(strategy="median"), False),
        "Ridge Regression": (Ridge(alpha=1.0), True),
        "HistGradientBoosting": (HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=1.0, random_state=RANDOM_STATE, monotonic_cst=cst), False),
    }
    if not fast:
        zoo["Extra Trees"] = (ExtraTreesRegressor(
            n_estimators=160, min_samples_leaf=3, max_features=0.7, max_depth=22,
            n_jobs=-1, random_state=RANDOM_STATE, monotonic_cst=cst), False)
    if HAS_XGB:
        zoo["XGBoost"] = (XGBRegressor(
            n_estimators=450, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.8,
            min_child_weight=3, reg_lambda=1.0, n_jobs=-1, random_state=RANDOM_STATE,
            tree_method="hist", verbosity=0,
            monotone_constraints=("(" + ",".join(str(c) for c in cst) + ")") if cst else None), False)
    return zoo


def make_pipeline(est: Any, scale: bool) -> Pipeline:
    steps: List[Tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", clone(est)))
    return Pipeline(steps)


class BlendModel:
    """Equal-weight average of two fitted pipelines."""

    def __init__(self, parts: List[Any], names: List[str]):
        self.parts, self.names = parts, names

    def fit(self, X, y):
        for p in self.parts:
            p.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([p.predict(X) for p in self.parts], axis=0)


def build_estimator(spec: str, zoo: Dict[str, Tuple[Any, bool]]) -> Any:
    if spec.startswith("Blend: "):
        names = spec[len("Blend: "):].split(" + ")
        return BlendModel([make_pipeline(*zoo[n]) for n in names], names)
    return make_pipeline(*zoo[spec])


def metrics(y_true, y_pred) -> Dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if y_true.size == 0:
        return {k: np.nan for k in ("MAE", "RMSE", "R2", "MAPE", "MaxAE", "P95AE", "Bias", "n")}
    err = y_true - y_pred
    ae = np.abs(err)
    big = np.abs(y_true) >= MAPE_FLOOR_MW
    return {"MAE": float(ae.mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": float(r2_score(y_true, y_pred)) if y_true.size > 1 else np.nan,
            "MAPE": float(np.mean(ae[big] / np.abs(y_true[big])) * 100) if big.any() else np.nan,
            "MaxAE": float(ae.max()), "P95AE": float(np.percentile(ae, 95)), "Bias": float(err.mean()),
            "n": int(y_true.size)}


# %% [markdown]
# ## 12. Historical support (extrapolation detection)

# %%
@dataclass
class SupportEngine:
    features: List[str]
    center: np.ndarray
    scale: np.ndarray
    nn: NearestNeighbors
    y_train: np.ndarray
    dist_cuts: Tuple[float, float, float]
    lo: np.ndarray
    hi: np.ndarray

    def assess_many(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.asarray(X, float)
        Xf = np.where(np.isfinite(X), X, self.center)
        Z = (Xf - self.center) / self.scale
        d, idx = self.nn.kneighbors(Z, n_neighbors=min(KNN_K, len(self.y_train)))
        dmean = d.mean(axis=1)
        oor = ((Xf < self.lo) | (Xf > self.hi)).any(axis=1)
        level = np.where(oor | (dmean > self.dist_cuts[2]), "OUTSIDE HISTORICAL RANGE",
                         np.where(dmean <= self.dist_cuts[0], "HIGH",
                                  np.where(dmean <= self.dist_cuts[1], "MEDIUM", "LOW")))
        w = 1.0 / np.maximum(d, 1e-6)
        local = (w * self.y_train[idx]).sum(axis=1) / w.sum(axis=1)
        return level, dmean, local

    def assess(self, x: np.ndarray) -> Dict[str, Any]:
        x = np.asarray(x, float).reshape(1, -1)
        level, dmean, local = self.assess_many(x)
        xf = np.where(np.isfinite(x), x, self.center)[0]
        oor = [(self.features[i], float(xf[i]), float(self.lo[i]), float(self.hi[i]))
               for i in range(len(self.features)) if xf[i] < self.lo[i] or xf[i] > self.hi[i]]
        return {"level": str(level[0]), "knn_distance": float(dmean[0]), "local_estimate": float(local[0]),
                "out_of_range": oor}


def fit_support(X: pd.DataFrame, y: pd.Series) -> SupportEngine:
    if len(X) > SUPPORT_MAX_ROWS:
        sel = np.linspace(0, len(X) - 1, SUPPORT_MAX_ROWS).astype(int)
        X, y = X.iloc[sel], y.iloc[sel]
    Xv = X.to_numpy(dtype=float)
    center = np.nanmedian(Xv, axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    Xv = np.where(np.isfinite(Xv), Xv, center)
    iqr = np.subtract(*np.nanpercentile(Xv, [75, 25], axis=0))
    scale = np.where(iqr > 1e-9, iqr, np.nanstd(Xv, axis=0))
    scale = np.where(scale > 1e-9, scale, 1.0)
    Z = (Xv - center) / scale
    nn = NearestNeighbors(n_neighbors=min(KNN_K + 1, len(Z))).fit(Z)
    d, _ = nn.kneighbors(Z, n_neighbors=min(KNN_K + 1, len(Z)))
    self_d = d[:, 1:].mean(axis=1)
    cuts = tuple(float(np.quantile(self_d, q)) for q in SUPPORT_BANDS)
    lo = np.nanpercentile(Xv, RANGE_PCTL[0], axis=0)
    hi = np.nanpercentile(Xv, RANGE_PCTL[1], axis=0)
    for i, f in enumerate(X.columns):
        if f.startswith("cal_") or f.startswith("cfg_"):         # calendar / line-up: not an operating range
            lo[i], hi[i] = -np.inf, np.inf
    return SupportEngine(features=list(X.columns), center=center, scale=scale, nn=nn,
                         y_train=y.to_numpy(dtype=float), dist_cuts=cuts, lo=lo, hi=hi)


# %% [markdown]
# ## 13. Unit model bundle and training

# %%
@dataclass
class ModelBundle:
    unit: str
    kind: str
    nil: str
    target_name: str
    target_col: str
    features: List[str]
    notes: List[str]
    comparison: pd.DataFrame
    best_name: str
    best_reason: str
    pipeline: Any                       # production model (refit on all steady samples)
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    n_train: int
    n_val: int
    n_test: int
    n_removed_robust: int
    robust_used: bool
    accepted: bool
    attempt: int
    warnings: List[str]
    support: SupportEngine
    defaults: pd.Series
    ranges: pd.DataFrame
    importance: pd.DataFrame
    resid_q: Dict[str, float]           # validation residual quantiles (y - p)
    diag_threshold: float
    median_output: float
    diagnostics: Dict[str, Any]


def representative_mask(unit: str, F: pd.DataFrame, flags: pd.DataFrame, feats: Sequence[str], target: str) -> pd.Series:
    m = flags[f"{unit}_steady"].reindex(F.index).fillna(False)
    m &= F[target].notna()
    if feats:
        m &= F[feats].notna().mean(axis=1) >= 0.8
    return m


def _oof_residuals(spec: str, zoo, X: pd.DataFrame, y: pd.Series, n_splits: int = 4) -> np.ndarray:
    res = np.full(len(y), np.nan)
    for tr, te in KFold(n_splits=n_splits, shuffle=False).split(X):
        est = build_estimator(spec, zoo)
        est.fit(X.iloc[tr], y.iloc[tr])
        res[te] = y.iloc[te].to_numpy() - est.predict(X.iloc[te])
    return res


def train_unit_model(unit: str, target_col: str, target_name: str, F: pd.DataFrame, flags: pd.DataFrame,
                     schema: Schema, split: SplitSpec, resolution: str, fast: bool = False,
                     attempt: int = 0) -> Optional[ModelBundle]:
    feats, notes = feature_set_for(unit, schema, list(F.columns))
    if target_col not in F.columns or not feats:
        return None
    rep = representative_mask(unit, F, flags, feats, target_col)
    mk = split.masks(F.index)
    tr, va, te = rep & mk["train"], rep & mk["val"], rep & mk["test"]
    warns: List[str] = []
    if tr.sum() < MIN_TRAIN_ROWS[resolution]:
        return None
    for nm, m in (("validation", va), ("test", te)):
        if m.sum() < MIN_SPLIT_ROWS[resolution]:
            warns.append(f"Only {int(m.sum())} steady {nm} sample(s) for {unit}: {nm} metrics are indicative "
                         f"(long outage inside the {nm} window).")
    Xtr, ytr = F.loc[tr, feats], F.loc[tr, target_col]
    Xva, yva = F.loc[va, feats], F.loc[va, target_col]
    Xte, yte = F.loc[te, feats], F.loc[te, target_col]
    val_ok = len(Xva) >= max(30, MIN_SPLIT_ROWS[resolution] // 4)
    if not val_ok:                       # fall back to the last 15 % of training as validation
        cut = int(len(Xtr) * 0.85)
        Xva, yva = Xtr.iloc[cut:], ytr.iloc[cut:]
        Xtr, ytr = Xtr.iloc[:cut], ytr.iloc[:cut]
        warns.append("Validation window nearly empty: the last 15 % of the training window was used for ranking.")

    zoo = model_zoo(fast, feats)
    rows, preds, fitted = [], {}, {}
    for name in zoo:
        try:
            est = build_estimator(name, zoo)
            est.fit(Xtr, ytr)
            p = est.predict(Xva)
            fitted[name], preds[name] = est, p
            m = metrics(yva, p)
            rows.append({"Model": name, **{k: m[k] for k in ("MAE", "RMSE", "R2", "MAPE", "Bias")}})
        except Exception as exc:                                  # noqa: BLE001
            warns.append(f"{name} failed: {exc}")
    cand = sorted([r for r in rows if r["Model"] != "Median Baseline" and np.isfinite(r["MAE"])],
                  key=lambda r: r["MAE"])
    if len(cand) >= 2:
        a, b = cand[0]["Model"], cand[1]["Model"]
        p = (preds[a] + preds[b]) / 2
        m = metrics(yva, p)
        rows.append({"Model": f"Blend: {a} + {b}", **{k: m[k] for k in ("MAE", "RMSE", "R2", "MAPE", "Bias")}})
    comp = pd.DataFrame(rows).sort_values("MAE", na_position="last").reset_index(drop=True)
    if comp.empty or not np.isfinite(comp.loc[0, "MAE"]):
        return None
    best = comp.loc[0, "Model"]
    if best == "Median Baseline" and len(comp) > 1:
        best = comp.loc[1, "Model"]
    best_mae = float(comp.loc[comp["Model"] == best, "MAE"].iloc[0])
    if best.startswith("Blend: "):
        names = best[len("Blend: "):].split(" + ")
        fitted[best] = BlendModel([fitted[n] for n in names], names)

    # --- pass 2: robust refit without rows the model flags as data faults
    robust_used, n_removed = False, 0
    keep = np.ones(len(ytr), bool)
    try:
        oof = _oof_residuals(best, zoo, Xtr, ytr)
        med = np.nanmedian(oof)
        mad = np.nanmedian(np.abs(oof - med)) * 1.4826
        if mad > 1e-6:
            keep = ~(np.abs(oof - med) > ROBUST_RESID_K * mad)
            n_removed = int((~keep).sum())
            if 0 < n_removed < 0.1 * len(ytr):
                est2 = build_estimator(best, zoo)
                est2.fit(Xtr[keep], ytr[keep])
                mae2 = metrics(yva, est2.predict(Xva))["MAE"]
                if mae2 <= best_mae:
                    robust_used, best_mae = True, mae2
                    fitted[best] = est2
                else:
                    keep = np.ones(len(ytr), bool)
            else:
                keep = np.ones(len(ytr), bool)
    except Exception as exc:                                      # noqa: BLE001
        warns.append(f"Robust pass skipped: {exc}")

    base = comp.loc[comp["Model"] == "Median Baseline", "MAE"]
    median_out = float(np.nanmedian(ytr))
    accepted = best_mae <= ACCEPT_REL_MAE * max(abs(median_out), 1.0)
    reason = (f"Lowest validation MAE among {len(comp)} candidates ({best_mae:.3f} MW"
              f"{', after robust refit' if robust_used else ''}).")
    if len(base) and np.isfinite(base.iloc[0]) and base.iloc[0] > 0:
        reason += f" {100 * (1 - best_mae / base.iloc[0]):.1f}% below the median baseline."
    if robust_used:
        reason += f" Robust pass removed {n_removed} training sample(s) with |residual| > {ROBUST_RESID_K:.0f} robust σ."

    # validation diagnostics with the selected estimator
    p_val = fitted[best].predict(Xva)
    val_m = metrics(yva, p_val)
    r_val = yva.to_numpy() - p_val
    resid_q = {f"q{int(q * 100):02d}": float(np.nanquantile(r_val, q)) for q in (0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95)}
    thr = float(max(DIAG_K_MAE * val_m["MAE"], val_m["P95AE"]))

    # final: refit on train (robust-kept) + validation, score the untouched test window
    Xfit = pd.concat([Xtr[keep], Xva])
    yfit = pd.concat([ytr[keep], yva])
    final = build_estimator(best, zoo)
    final.fit(Xfit, yfit)
    p_test = final.predict(Xte) if len(Xte) else np.array([])
    test_m = metrics(yte, p_test) if len(Xte) else {}

    # production model: after the honest test score, refit on every steady sample (train + val + test)
    # so expected-power, diagnosis and forecasts use the most recent plant behaviour.
    Xall = pd.concat([Xfit, Xte]) if len(Xte) else Xfit
    yall = pd.concat([yfit, yte]) if len(yte) else yfit
    if len(Xte):
        r_te = yte.to_numpy() - p_test
        med = np.nanmedian(r_te)
        mad = np.nanmedian(np.abs(r_te - med)) * 1.4826
        if mad > 1e-6:
            kt = ~(np.abs(r_te - med) > ROBUST_RESID_K * max(mad, val_m["MAE"]))
            Xall, yall = pd.concat([Xfit, Xte[kt]]), pd.concat([yfit, yte[kt]])
    production = build_estimator(best, zoo)
    production.fit(Xall, yall)

    try:
        sub = np.linspace(0, len(Xfit) - 1, min(2500, len(Xfit))).astype(int)
        pi = permutation_importance(production, Xfit.iloc[sub], yfit.iloc[sub], n_repeats=3,
                                    random_state=RANDOM_STATE, scoring="neg_mean_absolute_error")
        imp = pd.DataFrame({"feature": feats, "importance_MW": pi.importances_mean,
                            "std": pi.importances_std}).sort_values("importance_MW", ascending=False)
    except Exception:                                             # noqa: BLE001
        imp = pd.DataFrame(columns=["feature", "importance_MW", "std"])

    recent = Xall.tail(min(24 * 60 if resolution == "Hourly" else 365, len(Xall)))
    ranges = pd.DataFrame({"p1": Xall.quantile(0.01), "p50": Xall.median(), "p99": Xall.quantile(0.99),
                           "min": Xall.min(), "max": Xall.max()})
    if not accepted:
        warns.append(f"Validation MAE {best_mae:.3f} MW exceeds the acceptance tolerance "
                     f"({ACCEPT_REL_MAE * 100:.0f}% of median output = {ACCEPT_REL_MAE * median_out:.3f} MW).")
    return ModelBundle(
        unit=unit, kind=schema.units[unit].kind, nil=schema.units[unit].nil, target_name=target_name,
        target_col=target_col, features=feats, notes=notes, comparison=comp, best_name=best,
        best_reason=reason, pipeline=production, val_metrics=val_m, test_metrics=test_m,
        n_train=int(keep.sum()), n_val=int(len(yva)), n_test=int(len(yte)), n_removed_robust=n_removed,
        robust_used=robust_used, accepted=accepted, attempt=attempt, warnings=warns,
        support=fit_support(Xall, yall), defaults=recent.median(numeric_only=True), ranges=ranges,
        importance=imp, resid_q=resid_q, diag_threshold=thr, median_output=median_out,
        diagnostics={"y_val": yva, "p_val": pd.Series(p_val, index=yva.index),
                     "y_test": yte, "p_test": pd.Series(p_test, index=yte.index)})


def train_all(F: pd.DataFrame, flags: pd.DataFrame, schema: Schema, split: SplitSpec, resolution: str,
              fast: bool = False, progress=None, retry_frames: Optional[Any] = None,
              log: Optional[List[str]] = None) -> Dict[Tuple[str, str], ModelBundle]:
    """Train every (unit, target). `retry_frames(level)` returns (F, flags) re-cleaned more strictly."""
    out: Dict[Tuple[str, str], ModelBundle] = {}
    jobs = []
    for name, u in schema.units.items():
        if u.gross:
            jobs.append((name, u.gross, "Gross MW"))
        if u.net:
            jobs.append((name, u.net, "Net MW"))
    for i, (unit, col, tname) in enumerate(jobs):
        if progress is not None:
            try:
                progress(i / len(jobs), desc=f"Training {unit} · {tname}")
            except Exception:                                     # noqa: BLE001
                pass
        best: Optional[ModelBundle] = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                if attempt == 0:
                    Fa, fa = F, flags
                elif retry_frames is not None:
                    Fa, fa = retry_frames(attempt)
                else:
                    break
                b = train_unit_model(unit, col, tname, Fa, fa, schema, split, resolution, fast, attempt)
            except Exception as exc:                              # noqa: BLE001
                if log is not None:
                    log.append(f"{unit}/{tname} attempt {attempt}: {exc}")
                b = None
            if b is not None and (best is None or b.val_metrics["MAE"] < best.val_metrics["MAE"]):
                best = b
            if best is not None and best.accepted:
                break
            if log is not None and b is not None:
                log.append(f"{unit}/{tname}: attempt {attempt} not accepted (val MAE {b.val_metrics['MAE']:.3f} MW) "
                           "→ retrying on a stricter re-cleaning.")
        if best is not None:
            if best.attempt > 0:
                best.warnings.append(f"Selected from retry {best.attempt} (stricter cleaning).")
            out[(unit, tname)] = best
    return out


# %% [markdown]
# ## 14. Prediction helpers

# %%
def predict_frame(b: ModelBundle, X: pd.DataFrame) -> np.ndarray:
    Xb = X.reindex(columns=b.features)
    return b.pipeline.predict(Xb)


def interval(b: ModelBundle, p: np.ndarray, lo: str = "q10", hi: str = "q90") -> Tuple[np.ndarray, np.ndarray]:
    return p + b.resid_q[lo], p + b.resid_q[hi]


@dataclass
class UnitPrediction:
    unit: str
    target_name: str
    value: float
    support_level: str
    knn_distance: float
    local_estimate: float
    out_of_range: List[Tuple[str, float, float, float]]
    defaulted: List[str]
    model: str
    lo: float
    hi: float


def predict_unit(b: ModelBundle, overrides: Dict[str, float]) -> UnitPrediction:
    row = b.defaults.reindex(b.features).astype(float).copy()
    defaulted = [f for f in b.features if f not in overrides]
    for k, v in overrides.items():
        if k in row.index and v is not None and np.isfinite(v):
            row[k] = float(v)
    X = pd.DataFrame([row.values], columns=b.features)
    pred = float(b.pipeline.predict(X)[0])
    sup = b.support.assess(row.values)
    return UnitPrediction(b.unit, b.target_name, pred, sup["level"], sup["knn_distance"], sup["local_estimate"],
                          sup["out_of_range"], defaulted, b.best_name, pred + b.resid_q["q10"], pred + b.resid_q["q90"])

# %% [markdown]
# ## 15. Orchestration — one call builds everything

# %%
@dataclass
class AppState:
    path: str
    resolution: str
    raw: RawSheet
    cmap: ColumnMap
    time: TimeReport
    raw_frame: pd.DataFrame
    clean: pd.DataFrame
    mask: pd.DataFrame
    clean_report: CleanReport
    schema: Schema
    flags: pd.DataFrame
    state_report: StateReport
    F: pd.DataFrame
    split: SplitSpec
    models: Dict[Tuple[str, str], ModelBundle]
    leakage: pd.DataFrame
    train_log: List[str]
    reconcile: Optional[pd.DataFrame]
    built_at: pd.Timestamp
    build_seconds: float
    fast: bool
    weather: Dict[str, Any] = field(default_factory=dict)


def _pipeline_frames(df: pd.DataFrame, cmap: ColumnMap, resolution: str, strict: float = 1.0):
    clean, mask, crep = clean_frame(df, cmap, resolution, strict=strict)
    schema = resolve_schema(list(clean.columns))
    flags, srep = build_operating_state(clean, schema, resolution)
    F = build_feature_frame(clean, flags, schema)
    return clean, mask, crep, schema, flags, srep, F


def reconcile_sheets(path: str, primary: str, F: pd.DataFrame, schema: Schema) -> Optional[pd.DataFrame]:
    """Database cross-check: daily mean of the hourly sheet vs the daily sheet, per unit gross MW."""
    try:
        other = "Daily" if primary == "Hourly" else "Hourly"
        raw = read_dgr_sheet(path, SHEETS[other], other)
        cm = build_column_map(raw)
        o, _ = build_frame(raw, cm)
        cols = [u.gross for u in schema.units.values() if u.gross in F.columns and u.gross in o.columns]
        if primary == "Hourly":
            h = F[cols].copy()
            h.index = (h.index - pd.Timedelta(seconds=1)).normalize()   # hour-ending → date
            hd = h.groupby(level=0).mean()
            dd = o[cols]
        else:
            h = o[cols].copy()
            h.index = (h.index - pd.Timedelta(seconds=1)).normalize()
            hd = h.groupby(level=0).mean()
            dd = F[cols]
        j = hd.join(dd, lsuffix="_hourlymean", rsuffix="_daily", how="inner")
        out = pd.DataFrame(index=j.index)
        for c in cols:
            out[c.replace("_Gross_MW", "")] = j[f"{c}_hourlymean"] - j[f"{c}_daily"]
        return out
    except Exception as exc:                                       # noqa: BLE001
        print("[reconcile] skipped:", exc)
        return None


def build_everything(path: str, resolution: str = "Hourly", fast: bool = False, progress=None,
                     train: bool = True) -> AppState:
    t0 = time.time()

    def step(frac: float, msg: str) -> None:
        if progress is not None:
            try:
                progress(frac, desc=msg)
            except Exception:                                      # noqa: BLE001
                pass
        print(f"[{time.time() - t0:6.1f}s] {msg}")

    step(0.01, f"Reading {SHEETS[resolution]} from the workbook (cached after the first read)")
    raw = read_dgr_sheet(path, SHEETS[resolution], resolution)
    step(0.08, "Reconstructing hierarchical headers")
    cmap = build_column_map(raw)
    df, trep = build_frame(raw, cmap)
    step(0.14, "Cleaning (staged, logged)")
    clean, mask, crep, schema, flags, srep, F = _pipeline_frames(df, cmap, resolution)
    split = make_global_split(F.index)
    leak = leakage_registry(list(F.columns))
    step(0.22, "Cross-checking against the other DGR sheet")
    recon = reconcile_sheets(path, resolution, F, schema)

    cache: Dict[int, Tuple[pd.DataFrame, pd.DataFrame]] = {}

    def retry_frames(level: int):
        if level not in cache:
            strict = {1: 0.75, 2: 0.55}.get(level, 0.5)
            step(0.25, f"Re-cleaning with stricter thresholds (retry {level}, factor {strict})")
            _, _, _, _, fl, _, Fx = _pipeline_frames(df, cmap, resolution, strict=strict)
            cache[level] = (Fx, fl)
        return cache[level]

    models: Dict[Tuple[str, str], ModelBundle] = {}
    tlog: List[str] = []
    if train:
        def sub(f, desc=""):
            step(0.28 + 0.70 * f, desc or "Training")
        models = train_all(F, flags, schema, split, resolution, fast=fast, progress=sub,
                           retry_frames=retry_frames, log=tlog)
    step(1.0, f"Ready — {len(models)} unit models")
    return AppState(path=path, resolution=resolution, raw=raw, cmap=cmap, time=trep, raw_frame=df,
                    clean=clean, mask=mask, clean_report=crep, schema=schema, flags=flags, state_report=srep,
                    F=F, split=split, models=models, leakage=leak, train_log=tlog, reconcile=recon,
                    built_at=pd.Timestamp.now(), build_seconds=time.time() - t0, fast=fast)

# %% [markdown]
# ## 16. Expected power and data-fault diagnosis
# For every selected unit and every sample in the chosen window the production model gives the
# expected output from the measured inputs. A sample whose residual exceeds
# `max(3 × validation MAE, validation P95 |error|)` is investigated in this order:
#
# 1. **Power reading** — voided or frozen by the cleaner, missing in the source, net reading that
#    disagrees with a gross reading the model reproduces, or an hourly-vs-daily database mismatch.
# 2. **Inputs** — any model input that was voided, reconstructed or lies outside its historical range is
#    repaired (recent valid median) and the sample is **re-predicted**. If the re-prediction now agrees
#    with the measurement, the deviation is a *data fault on that input*.
# 3. **Common mode** — most running units on the same circuit deviate the same way at the same time:
#    shared supply change or shared instrument (STG inlet / brine header).
# 4. **Model drift** — a persistent same-sign deviation is re-checked with a model refitted on the 60
#    days before the window. If the refit explains it, the plant has moved away from the training
#    behaviour (not a data fault).
# 5. Otherwise: **performance deviation** with valid data (unit genuinely under- or over-performing).

# %%
STATUS = {"OK": "#0aac23", "DATA FAULT": "#dc3c3d", "PERFORMANCE DEVIATION": "#f18a59",
          "COMMON-MODE": "#fbb315", "MODEL DRIFT": "#6a4ce2", "TRANSIENT": "#9c9c9c",
          "NOT RUNNING": "#c8c8c8"}
BAD_INPUT_CODES = {1, 2, 3, 4, 5, 6}


def resolve_target(st: AppState, unit: str, target: str) -> Optional[ModelBundle]:
    b = st.models.get((unit, target))
    if b is None and target == "Net MW":
        b = st.models.get((unit, "Gross MW"))          # STG has no net channel
    return b


def selected_units(nils: Sequence[str], groups: Sequence[str]) -> List[str]:
    keys = {GROUP_KEYS.get(g, g) for g in (groups or [])}
    out = []
    for nil in (nils or []):
        cfg = PLANT[nil]
        if "stg" in keys:
            out.append(cfg["stg"])
        if "steam_oec" in keys:
            out += cfg["steam_oecs"]
        if "brine_oec" in keys:
            out += cfg["brine_oecs"]
    return out


def window_index(st: AppState, start: Any, end: Any) -> pd.DatetimeIndex:
    idx = st.F.index
    s = pd.Timestamp(start) if start not in (None, "") else idx.max() - pd.Timedelta(days=7)
    e = pd.Timestamp(end) if end not in (None, "") else idx.max()
    if e.hour == 0 and e.minute == 0 and st.resolution == "Hourly":
        e = e + pd.Timedelta(hours=24)                 # include the whole end date (hour-ending stamps)
    return idx[(idx > s) & (idx <= e)] if st.resolution == "Hourly" else idx[(idx >= s) & (idx <= e)]


def _repair_inputs(st: AppState, b: ModelBundle, X: pd.DataFrame, bad: pd.DataFrame) -> pd.DataFrame:
    """Replace flagged inputs with the median of the previous valid samples (24 h / 7 d)."""
    Xr = X.copy()
    win = 24 if st.resolution == "Hourly" else 7
    for f in b.features:
        if f not in bad.columns or not bad[f].any():
            continue
        src = st.F[f].where(st.mask[f].reindex(st.F.index).fillna(0).astype(int) % 20 == 0) \
            if f in st.mask.columns else st.F[f]
        roll = src.shift(1).rolling(win * 3, min_periods=3).median()
        fill = roll.reindex(X.index)
        fill = fill.fillna(b.defaults.get(f, np.nan))
        Xr.loc[bad[f], f] = fill[bad[f]]
    return Xr


def unit_expected(st: AppState, unit: str, target: str, idx: pd.DatetimeIndex) -> Optional[pd.DataFrame]:
    b = resolve_target(st, unit, target)
    if b is None:
        return None
    X = st.F.loc[idx, b.features]
    try:
        p = predict_frame(b, X)
    except Exception:                                              # noqa: BLE001  — redo with defaults
        Xd = X.fillna(b.defaults.reindex(b.features))
        p = predict_frame(b, Xd)
    lo, hi = interval(b, p)
    d = pd.DataFrame({"unit": unit, "target": b.target_name, "actual": st.F.loc[idx, b.target_col],
                      "raw_actual": st.raw_frame.loc[idx, b.target_col] if b.target_col in st.raw_frame else np.nan,
                      "expected": p, "lo": lo, "hi": hi,
                      "state": st.flags.loc[idx, f"{unit}_state"], "steady": st.flags.loc[idx, f"{unit}_steady"],
                      "feat_present": X.notna().mean(axis=1)}, index=idx)
    running = d["state"].eq("RUNNING")
    d.loc[~running, ["expected", "lo", "hi"]] = 0.0               # a stopped unit is expected to make 0 MW
    d["resid"] = d["actual"] - d["expected"]
    return d


def diagnose(st: AppState, units: Sequence[str], target: str, start: Any, end: Any,
             adaptive: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (long frame of every sample, per-unit summary, flagged-sample detail)."""
    idx = window_index(st, start, end)
    if len(idx) == 0:
        raise ValueError("The selected window holds no samples.")
    # residuals for every unit on the affected NILs (needed for the common-mode test)
    nils = sorted({unit_nil(u) for u in units})
    pool = [u for n in nils for u in [PLANT[n]["stg"]] + PLANT[n]["steam_oecs"] + PLANT[n]["brine_oecs"]]
    E = {u: unit_expected(st, u, target, idx) for u in pool}
    E = {u: d for u, d in E.items() if d is not None}
    thr = {u: resolve_target(st, u, target).diag_threshold for u in E}
    out = []
    for u in units:
        if u not in E:
            continue
        d = E[u].copy()
        b = resolve_target(st, u, target)
        tcode = st.mask.loc[idx, b.target_col].astype(int) if b.target_col in st.mask else pd.Series(0, index=idx)
        cat = pd.Series("OK", index=idx, dtype=object)
        detail = pd.Series("", index=idx, dtype=object)
        repaired = pd.Series(np.nan, index=idx)
        suspect = pd.Series("", index=idx, dtype=object)
        running = d["state"].eq("RUNNING")
        # --- not running / power reading problems
        nod = d["state"].eq("NO-DATA")
        cat[~running & ~nod] = "NOT RUNNING"
        cat[nod] = "DATA FAULT"
        if nod.any():
            detail[nod] = "power reading: " + tcode[nod].map(
                lambda c: fault_text(c) if c % 20 else "no value recorded at this timestamp").astype(str)
        big = running & (d["resid"].abs() > thr[u])
        cat[running & ~d["steady"] & big] = "TRANSIENT"
        detail[running & ~d["steady"] & big] = "start-up / shut-down / ramp sample: not judged"
        cand = big & d["steady"]
        frz = cand & (tcode % 20 == 9)
        cat[frz] = "DATA FAULT"; detail[frz] = "power reading frozen (identical value for many samples)"
        cand &= ~frz
        # net vs gross consistency
        if b.target_name == "Net MW" and (u, "Gross MW") in st.models:
            g = unit_expected(st, u, "Gross MW", idx)
            gok = (g["resid"].abs() <= st.models[(u, "Gross MW")].diag_threshold)
            m = cand & gok
            cat[m] = "DATA FAULT"; detail[m] = "net reading disagrees while the gross reading matches the model"
            cand &= ~m
        elif b.target_name == "Gross MW" and (u, "Net MW") in st.models:
            nn = unit_expected(st, u, "Net MW", idx)
            nok = (nn["resid"].abs() <= st.models[(u, "Net MW")].diag_threshold)
            m = cand & nok
            cat[m] = "DATA FAULT"; detail[m] = "gross reading disagrees while the net reading matches the model"
            cand &= ~m
        # hourly vs daily database mismatch
        if st.reconcile is not None and u in st.reconcile.columns and b.target_name == "Gross MW":
            day = (idx - pd.Timedelta(seconds=1)).normalize() if st.resolution == "Hourly" else idx
            rec = st.reconcile[u].reindex(day).abs().to_numpy()
            m = cand & pd.Series(rec > 0.5, index=idx).fillna(False)
            cat[m] = "DATA FAULT"; detail[m] = "hourly sheet and daily sheet disagree for this date (database)"
            cand &= ~m
        # input faults → repair and re-predict
        if cand.any():
            X = st.F.loc[idx, b.features]
            bad = pd.DataFrame(False, index=idx, columns=b.features)
            for f in b.features:
                if f in st.mask.columns:
                    bad[f] = (st.mask.loc[idx, f].astype(int) % 20).isin(BAD_INPUT_CODES) | X[f].isna()
                r = b.ranges.loc[f] if f in b.ranges.index else None
                if r is not None and np.isfinite(r["min"]):
                    span = max(r["max"] - r["min"], 1e-6)
                    bad[f] |= (X[f] < r["min"] - 0.1 * span) | (X[f] > r["max"] + 0.1 * span)
            m_in = cand & bad.any(axis=1)
            if m_in.any():
                Xr = _repair_inputs(st, b, X.loc[m_in], bad.loc[m_in])
                pr = predict_frame(b, Xr)
                repaired[m_in] = pr
                fixed = (d.loc[m_in, "actual"] - pr).abs() <= thr[u]
                names = bad.loc[m_in].apply(lambda r: ", ".join(r.index[r.values]), axis=1)
                fi = fixed[fixed].index
                cat[fi] = "DATA FAULT"
                detail[fi] = "input fault on " + names[fi] + " (re-predicted after repair: " + \
                    pd.Series(pr, index=m_in[m_in].index)[fi].round(2).astype(str) + " MW)"
                cand[fi] = False
                nf = fixed[~fixed].index
                suspect[nf] = names[nf]
        # common mode on the same circuit
        if cand.any():
            kind = b.kind
            circuit = ([PLANT[b.nil]["stg"]] + PLANT[b.nil]["steam_oecs"]) if kind in ("stg", "steam_oec") \
                else PLANT[b.nil]["brine_oecs"]
            sibs = [s for s in circuit if s != u and s in E]
            if sibs:
                sgn = np.sign(d["resid"])
                agree = sum(((E[s]["resid"].abs() > thr[s]) & (np.sign(E[s]["resid"]) == sgn)
                             & E[s]["state"].eq("RUNNING")).astype(int) for s in sibs)
                nrun = sum(E[s]["state"].eq("RUNNING").astype(int) for s in sibs)
                m = cand & (nrun > 0) & (agree >= np.maximum(1, np.ceil(nrun * 2 / 3)))
                cat[m] = "COMMON-MODE"
                detail[m] = ("shared supply or shared instrument: check STG inlet flow / P / T"
                                         if kind != "brine_oec" else "shared supply or shared instrument: check brine header")
                cand &= ~m
        cat[cand] = "PERFORMANCE DEVIATION"
        if cand.any():
            txt = pd.Series(np.where(d.loc[cand, "resid"] < 0, "under-performing", "over-performing"), index=cand[cand].index) + \
                " by " + d.loc[cand, "resid"].abs().round(2).astype(str) + " MW"
            sus = suspect[cand]
            detail[cand] = txt + np.where(sus != "", " (suspect input " + sus + " checked: repairing it did not explain the gap)",
                                          " with valid data")
        # model drift check (adaptive refit on the 60 days before the window)
        if adaptive:
            pdv = cat.eq("PERFORMANCE DEVIATION")
            nrun = int(running.sum())
            if nrun and pdv.sum() > 0.25 * nrun and abs(d.loc[pdv, "resid"].mean()) > thr[u] / 2:
                t0 = idx.min()
                hist = st.F.index[(st.F.index < t0) & (st.F.index >= t0 - pd.Timedelta(days=60))]
                rm = representative_mask(u, st.F.loc[hist], st.flags.loc[hist], b.features, b.target_col)
                if rm.sum() >= (200 if st.resolution == "Hourly" else 30):
                    quick = make_pipeline(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                                                        random_state=RANDOM_STATE), False)
                    quick.fit(st.F.loc[rm[rm].index, b.features], st.F.loc[rm[rm].index, b.target_col])
                    pq = quick.predict(st.F.loc[pdv[pdv].index, b.features])
                    ok = (d.loc[pdv, "actual"] - pq).abs() <= thr[u]
                    oi = ok[ok].index
                    cat[oi] = "MODEL DRIFT"
                    detail[oi] = "plant behaviour has shifted from the training window; a refit on the prior " \
                                 "60 days reproduces the measurement"
        d["category"], d["detail"], d["repaired_expected"], d["threshold"] = cat, detail, repaired, thr[u]
        out.append(d)
    if not out:
        raise ValueError("No trained model for the selected units.")
    long = pd.concat(out)
    rows = []
    for u, d in long.groupby("unit", sort=False):
        run = d["state"].eq("RUNNING")
        vc = d.loc[run | d["category"].eq("DATA FAULT"), "category"].value_counts()
        n = int(vc.sum()) or 1
        b = resolve_target(st, u, target)
        mae = float((d.loc[run, "resid"]).abs().mean()) if run.any() else np.nan
        non_ok = vc.drop([k for k in ("OK", "TRANSIENT") if k in vc.index])
        verdict = "OK — expected and measured agree"
        if len(non_ok) and non_ok.iloc[0] / n > 0.05:
            verdict = non_ok.index[0]
        if not run.any():
            verdict = "NOT RUNNING in window"
        rows.append({"Unit": u, "Group": GROUP_LABELS[unit_kind(u)], "Target": b.target_name,
                     "Samples": len(d), "Running": int(run.sum()),
                     "Mean measured MW": round(float(d.loc[run, "actual"].mean()), 3) if run.any() else np.nan,
                     "Mean expected MW": round(float(d.loc[run, "expected"].mean()), 3) if run.any() else np.nan,
                     "Window MAE": round(mae, 3), "Model val MAE": round(b.val_metrics["MAE"], 3),
                     "Threshold MW": round(b.diag_threshold, 3),
                     **{f"{k} %": round(100 * vc.get(k, 0) / n, 1) for k in
                        ("OK", "DATA FAULT", "PERFORMANCE DEVIATION", "COMMON-MODE", "MODEL DRIFT", "TRANSIENT")},
                     "Verdict": verdict})
    summary = pd.DataFrame(rows)
    flagged = long[~long["category"].isin(["OK", "NOT RUNNING"])].copy()
    flagged = flagged.reset_index().rename(columns={"index": "timestamp"})
    flagged = flagged[["timestamp", "unit", "target", "actual", "expected", "resid", "category", "detail"]].round(3)
    return long, summary, flagged.head(800)


# %% [markdown]
# ## 17. Plot helpers (Plotly, restrained styling, one y-axis per panel)

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def style(fig: go.Figure, title: str = "", x: str = "", y: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(template="plotly_dark" if DARK else "simple_white", paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                      title=dict(text=title, x=0.01, font=dict(size=14, color=INK)),
                      height=height, margin=dict(l=60, r=20, t=50 if title else 20, b=50),
                      font=dict(family="Arial", size=12, color=INK), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, font=dict(size=11)))
    fig.update_layout(margin=dict(l=60, r=20, t=50 if title else 25, b=95))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=INK2, ticks="outside")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor=INK2, ticks="outside")
    if x:
        fig.update_xaxes(title_text=x)
    if y:
        fig.update_yaxes(title_text=y)
    return fig


def hex_rgba(h: str, a: float) -> str:
    if DARK and a < 0.3:
        a = min(0.38, a * 2.0)                       # bands need more weight on the dark surface
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def fig_unit_runs(long: pd.DataFrame, title: str) -> go.Figure:
    units = list(dict.fromkeys(long["unit"]))
    fig = make_subplots(rows=len(units), cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        subplot_titles=[u for u in units])
    for i, u in enumerate(units, start=1):
        d = long[long["unit"] == u]
        c = unit_color(u)
        fig.add_trace(go.Scatter(x=d.index, y=d["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"), i, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d["lo"], fill="tonexty", fillcolor=hex_rgba(c, 0.15),
                                 line=dict(width=0), name="P10–P90 expected", showlegend=(i == 1),
                                 hoverinfo="skip"), i, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d["expected"], line=dict(color=c, width=2, dash="dash"),
                                 name="Expected", showlegend=(i == 1)), i, 1)
        fig.add_trace(go.Scatter(x=d.index, y=d["actual"], line=dict(color=INK, width=1.5),
                                 name="Measured", showlegend=(i == 1)), i, 1)
        if "category" in d:
            for cat in ("DATA FAULT", "PERFORMANCE DEVIATION", "COMMON-MODE", "MODEL DRIFT"):
                f = d[d["category"] == cat]
                if len(f):
                    fig.add_trace(go.Scatter(x=f.index, y=f["actual"], mode="markers", name=cat,
                                             marker=dict(color=STATUS[cat], size=8, line=dict(color=PANEL, width=1)),
                                             showlegend=bool(i == 1 or cat not in [t.name for t in fig.data]),
                                             customdata=f["detail"], hovertemplate="%{customdata}<extra>" + cat + "</extra>"),
                                  i, 1)
        fig.update_yaxes(title_text="P (MW)", row=i, col=1)
    style(fig, title, height=max(320, 210 * len(units)))
    fig.update_layout(hovermode="closest")
    return fig


def fig_unit_bars(summary: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=summary["Unit"], y=summary["Mean measured MW"], name="Measured", marker_color=INK2)
    fig.add_bar(x=summary["Unit"], y=summary["Mean expected MW"], name="Expected",
                marker_color=[unit_color(u) for u in summary["Unit"]])
    style(fig, title, "", "P̄ (MW)", 360)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05, hovermode="x")
    return fig


def fig_group_totals(long: pd.DataFrame, title: str) -> go.Figure:
    long = long.copy()
    long["group"] = long["unit"].map(lambda u: f"{unit_nil(u)} {GROUP_LABELS[unit_kind(u)]}")
    tot = long.groupby([long.index, "group"])[["actual", "expected"]].sum(min_count=1).unstack("group")
    fig = go.Figure()
    groups = list(tot["actual"].columns)
    for j, gname in enumerate(groups):
        c = SERIES[6] if "STG" in gname else (SERIES[0] if "bottoming" in gname else SERIES[4])
        dash = "solid" if gname.startswith("NIL-1") else "dot"
        fig.add_trace(go.Scatter(x=tot.index, y=tot["expected"][gname], name=f"{gname} expected",
                                 line=dict(color=c, width=2, dash="dash" if dash == "solid" else "dashdot")))
        fig.add_trace(go.Scatter(x=tot.index, y=tot["actual"][gname], name=f"{gname} measured",
                                 line=dict(color=c, width=1.3, dash=dash), opacity=0.8))
    return style(fig, title, "", "P (MW)", 380)


# %% [markdown]
# ## 18. Weather — Tarutung (Open-Meteo, no API key) and plant climatology

# %%
import requests


def _om_get(url: str, params: Dict[str, Any], timeout: int = 25) -> Dict[str, Any]:
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def om_to_frame(js: Dict[str, Any]) -> pd.DataFrame:
    h = js.get("hourly", {})
    df = pd.DataFrame({"temp_c": h.get("temperature_2m", [])}, index=pd.to_datetime(h.get("time", [])))
    if "relative_humidity_2m" in h:
        df["rh_pct"] = h["relative_humidity_2m"]
    df.index.name = "timestamp"
    return df.dropna(how="all")


def fetch_forecast(lat: float, lon: float, past_days: int = 14, forecast_days: int = 16) -> Tuple[pd.DataFrame, Dict]:
    js = _om_get(OPEN_METEO_FORECAST, {"latitude": lat, "longitude": lon,
                                       "hourly": "temperature_2m,relative_humidity_2m", "timezone": TZ,
                                       "past_days": int(min(max(past_days, 0), 92)),
                                       "forecast_days": int(min(max(forecast_days, 1), 16))})
    return om_to_frame(js), {"elevation_m": js.get("elevation"), "lat": js.get("latitude"), "lon": js.get("longitude")}


def fetch_archive(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    end = min(pd.Timestamp(end), pd.Timestamp.now().normalize() - pd.Timedelta(days=6))
    js = _om_get(OPEN_METEO_ARCHIVE, {"latitude": lat, "longitude": lon, "hourly": "temperature_2m",
                                      "timezone": TZ, "start_date": f"{pd.Timestamp(start):%Y-%m-%d}",
                                      "end_date": f"{end:%Y-%m-%d}"}, timeout=60)
    return om_to_frame(js)


def plant_ambient(st: AppState) -> pd.Series:
    return st.clean["Plant_AmbTemp_OC"].dropna()


def ambient_climatology(s: pd.Series, resolution: str) -> pd.DataFrame:
    """Month × hour (hourly) or day-of-year (daily) typical ambient: mean, P10, P50, P90."""
    if resolution == "Hourly":
        hh = (s.index - pd.Timedelta(seconds=1)).hour + 1      # hour-ending 1..24
        hh = np.where(hh == 24, 0, hh)
        g = s.groupby([s.index.month, hh])
        c = g.agg(mean="mean", p10=lambda x: x.quantile(0.1), p50="median", p90=lambda x: x.quantile(0.9), n="size")
        c.index.names = ["month", "hour"]
    else:
        g = s.groupby(s.index.month)
        c = g.agg(mean="mean", p10=lambda x: x.quantile(0.1), p50="median", p90=lambda x: x.quantile(0.9), n="size")
        c.index.names = ["month"]
    return c


def bias_model(plant: pd.Series, api: pd.Series) -> Dict[str, Any]:
    """plant ≈ a + b · api, fitted on the overlapping hours (or days)."""
    j = pd.concat([plant.rename("plant"), api.rename("api")], axis=1, join="inner").dropna()
    if len(j) < 48:
        return {"ok": False, "n": len(j)}
    b, a = np.polyfit(j["api"], j["plant"], 1)
    pred = a + b * j["api"]
    return {"ok": True, "a": float(a), "b": float(b), "n": len(j),
            "mae": float((j["plant"] - pred).abs().mean()), "r2": float(r2_score(j["plant"], pred)),
            "mean_offset": float((j["plant"] - j["api"]).mean())}


def apply_bias(api: pd.Series, bm: Dict[str, Any]) -> pd.Series:
    return api * bm["b"] + bm["a"] if bm.get("ok") else api


def refresh_weather(st: AppState, lat: float, lon: float, fetch_archive_too: bool = True) -> Dict[str, Any]:
    w: Dict[str, Any] = {"lat": lat, "lon": lon, "messages": [], "tried": True}
    last = st.F.index.max()
    past = int((pd.Timestamp.now().normalize() - last.normalize()).days) + 2
    try:
        fc, meta = fetch_forecast(lat, lon, past_days=past, forecast_days=16)
        w["forecast"], w["meta"] = fc, meta
        w["messages"].append(f"Open-Meteo forecast: {len(fc)} hourly values {fc.index.min():%Y-%m-%d} → "
                             f"{fc.index.max():%Y-%m-%d} (grid elevation {meta.get('elevation_m')} m).")
    except Exception as exc:                                       # noqa: BLE001
        w["messages"].append(f"Weather forecast API unreachable ({type(exc).__name__}); the forecast uses the "
                             "plant ambient climatology instead.")
    if fetch_archive_too:
        try:
            s = plant_ambient(st)
            arc = fetch_archive(lat, lon, s.index.min(), s.index.max())
            w["archive"] = arc
            api = arc["temp_c"]
            if st.resolution == "Daily":
                api = api.groupby(api.index.normalize()).mean()
            else:
                api.index = api.index + pd.Timedelta(hours=0)
            w["bias"] = bias_model(s, api)
            bm = w["bias"]
            if bm.get("ok"):
                w["messages"].append(f"Bias model plant = {bm['a']:.2f} + {bm['b']:.3f} × Tarutung(API): n = {bm['n']:,}, "
                                     f"R² = {bm['r2']:.3f}, MAE = {bm['mae']:.2f} °C, mean offset {bm['mean_offset']:+.2f} °C.")
        except Exception as exc:                                   # noqa: BLE001
            w["messages"].append(f"Weather archive API unreachable ({type(exc).__name__}); no Tarutung reanalysis "
                                 "comparison or bias correction.")
    st.weather = w
    return w


def future_ambient(st: AppState, fidx: pd.DatetimeIndex, use_api: bool = True) -> Tuple[pd.Series, pd.Series]:
    """P50 ambient path for future stamps + flag of which stamps come from the (bias-corrected) API."""
    clim = ambient_climatology(plant_ambient(st), st.resolution)
    if st.resolution == "Hourly":
        hh = (fidx - pd.Timedelta(seconds=1)).hour + 1
        hh = np.where(hh == 24, 0, hh)
        keys = list(zip(fidx.month, hh))
        base = pd.Series([clim["p50"].get(k, np.nan) for k in keys], index=fidx)
    else:
        base = pd.Series([clim["p50"].get(m, np.nan) for m in fidx.month], index=fidx)
    base = base.fillna(plant_ambient(st).median())
    from_api = pd.Series(False, index=fidx)
    w = st.weather or {}
    if use_api and isinstance(w.get("forecast"), pd.DataFrame) and len(w["forecast"]):
        api = apply_bias(w["forecast"]["temp_c"], w.get("bias", {}))
        if st.resolution == "Daily":
            api = api.groupby(api.index.normalize()).mean()
        api = api[~api.index.duplicated()]
        hit = api.reindex(fidx)
        ok = hit.notna()
        base[ok] = hit[ok]
        from_api = ok
    return base, from_api


# %% [markdown]
# ## 19. Forecast vs the previous N days, and the 7-week generation probability
# * **Previous N days**: measured output against the model's expected output driven by the measured
#   inputs, with the validation-residual P10–P90 band and its empirical coverage.
# * **Next weeks**: Monte-Carlo. Each sample (i) bootstraps whole recent operating days from the last
#   N days (joint inputs, so flows, pressures and unit line-up stay physically consistent), (ii)
#   imposes the future ambient (bias-corrected Open-Meteo for the first 16 days, plant climatology
#   after) plus a block-bootstrapped historical ambient anomaly, (iii) adds model residual noise and
#   (iv) optionally simulates trips and outages with a per-unit two-state Markov chain fitted on the
#   last 365 days. A tripped STG takes its bottoming OECs with it.

# %%
@dataclass
class ForecastResult:
    units: List[str]
    target: str
    hist: pd.DataFrame                  # timestamp × [actual, expected, lo, hi] for the total
    hist_units: Dict[str, pd.DataFrame]
    fidx: pd.DatetimeIndex
    samples: np.ndarray                 # (S, T, U)
    p50_path: pd.DataFrame              # per unit deterministic path (T × U)
    ambient: pd.Series
    from_api: pd.Series
    daily_total: pd.DataFrame           # per day P10/P50/P90 mean MW
    notes: List[str]
    step_hours: float


LONG_OUTAGE_DAYS: int = 30        # longer stops are planned / major outages, not trips


def _daily_up(st: AppState, u: str) -> pd.Series:
    s = st.flags[f"{u}_running"].astype(float)
    if st.resolution == "Hourly":
        s = s.groupby((s.index - pd.Timedelta(seconds=1)).normalize()).mean()
    return s >= 0.5


def _markov_params(st: AppState, u: str) -> Tuple[float, float, bool, int]:
    """Daily trip probability and daily return-to-service probability from the last 365 days.

    Stops longer than LONG_OUTAGE_DAYS are treated as planned / major outages: they are excluded from
    the repair-time estimate so a single overhaul does not dominate the trip model.
    Returns (p_fail, p_repair, up_now, current_down_days)."""
    up = _daily_up(st, u).iloc[-365:]
    v = up.to_numpy()
    runs, cur, k = [], v[0], 0
    for x in v:
        if x == cur:
            k += 1
        else:
            runs.append((cur, k)); cur, k = x, 1
    runs.append((cur, k))
    down = [n for st_, n in runs if not st_]
    n_stops = sum(1 for i, (st_, n) in enumerate(runs) if not st_ and i > 0)
    up_days = int(v.sum())
    trips = [n for n in down if n <= LONG_OUTAGE_DAYS]
    p_fail = (n_stops + 0.5) / (up_days + 1)
    p_rep = float(np.clip(1.0 / np.mean(trips), 0.05, 1.0)) if trips else 0.25
    cur_down = runs[-1][1] if not runs[-1][0] else 0
    return float(p_fail), p_rep, bool(v[-1]), int(cur_down)


def _ensemble_path(b: ModelBundle, R: pd.DataFrame, fidx: pd.DatetimeIndex, amb: pd.Series,
                   amb_roll: pd.Series, cal: pd.DataFrame, hourly: bool, k_max: int = 14) -> np.ndarray:
    """Mean prediction over recent operating samples (same hour of day when hourly) with the future
    ambient and calendar imposed: an ensemble operating point instead of a per-feature median row,
    which would combine values that never occurred together."""
    if len(R) == 0:
        R = pd.DataFrame([b.defaults.reindex(b.features)])
    Rv = R.to_numpy(dtype=float)
    if hourly and len(R) > 1:
        rh = ((R.index - pd.Timedelta(seconds=1)).hour + 1) % 24
        fh = ((fidx - pd.Timedelta(seconds=1)).hour + 1) % 24
        pools = {h: np.where(rh == h)[0][-k_max:] for h in range(24)}
        allp = np.arange(len(R))[-k_max:]
        sel = [pools.get(h) if len(pools.get(h, [])) else allp for h in fh]
    else:
        allp = np.linspace(0, len(R) - 1, min(k_max, len(R))).astype(int)
        sel = [allp] * len(fidx)
    lens = np.array([len(x) for x in sel])
    rows = np.concatenate(sel)
    X = pd.DataFrame(Rv[rows], columns=b.features)
    rep = np.repeat(np.arange(len(fidx)), lens)
    for f in b.features:
        if f == "Plant_AmbTemp_OC":
            X[f] = amb.to_numpy()[rep]
        elif f == "Plant_AmbTemp_roll":
            X[f] = amb_roll.to_numpy()[rep]
        elif f.startswith("cal_"):
            X[f] = cal[f].to_numpy()[rep]
    pr = predict_frame(b, X)
    return np.bincount(rep, weights=pr, minlength=len(fidx)) / np.maximum(np.bincount(rep, minlength=len(fidx)), 1)


def run_forecast(st: AppState, units: Sequence[str], target: str, n_prior: int, horizon_days: int = 49,
                 n_samples: int = MC_SAMPLES_DEFAULT, use_api: bool = True, availability: str = "As at last record",
                 progress=None) -> ForecastResult:
    rng = np.random.default_rng(RANDOM_STATE)
    units = [u for u in units if resolve_target(st, u, target) is not None]
    if not units:
        raise ValueError("No trained model for the selected units.")
    hourly = st.resolution == "Hourly"
    end = st.F.index.max()
    hidx = st.F.index[st.F.index > end - pd.Timedelta(days=int(n_prior))]
    notes: List[str] = []

    # ---- previous N days (hindcast)
    hist_units, H = {}, []
    for u in units:
        d = unit_expected(st, u, target, hidx)
        hist_units[u] = d
        H.append(d[["actual", "expected", "lo", "hi"]].assign(halfw=(d["hi"] - d["lo"]) / 2))
    tot = sum(h[["actual", "expected"]].fillna(0) for h in H)
    halfw = np.sqrt(sum(h["halfw"] ** 2 for h in H))
    hist = pd.DataFrame({"actual": tot["actual"], "expected": tot["expected"],
                         "lo": tot["expected"] - halfw, "hi": tot["expected"] + halfw})

    # ---- future grid
    step_h = 3.0 if hourly else 24.0
    if hourly:
        fidx = pd.date_range(end + pd.Timedelta(hours=1), end + pd.Timedelta(days=horizon_days), freq="h")
        mc_idx = fidx[(fidx.hour % 3) == 0]
    else:
        fidx = pd.date_range(end + pd.Timedelta(days=1), end + pd.Timedelta(days=horizon_days), freq="D")
        mc_idx = fidx
    amb, from_api = future_ambient(st, fidx, use_api)
    if from_api.any():
        notes.append(f"Ambient: bias-corrected Open-Meteo forecast for {int(from_api.sum())} of {len(fidx)} "
                     f"{'hours' if hourly else 'days'}; plant climatology (P50) after that.")
    else:
        notes.append("Ambient: plant climatology (P50 by month and hour); weather API not loaded or unreachable.")
    notes.append("Orange line = mean model output over each unit's last 3 steady operating days (same hour of day) "
                 "with the future ambient imposed, units held as at the last record. The blue P10–P90 band bootstraps "
                 "the last N days with recency weighting and adds ambient, model and availability uncertainty.")
    roll_win = 6 if hourly else 7
    amb_hist = plant_ambient(st)
    amb_full = pd.concat([amb_hist[amb_hist.index > end - pd.Timedelta(days=2)], amb])
    amb_roll = amb_full.shift(1).rolling(roll_win, min_periods=1).mean().reindex(fidx)
    cal = add_calendar(pd.DataFrame(index=fidx), st.F.index.min())

    # ambient anomaly pool (daily blocks)
    clim_now = future_ambient(st, amb_hist.index[-24 * 365:] if hourly else amb_hist.index[-365:], use_api=False)[0]
    anom = (amb_hist.reindex(clim_now.index) - clim_now).dropna()
    anom_days = anom.groupby((anom.index - pd.Timedelta(seconds=1)).normalize() if hourly else anom.index.normalize())
    anom_blocks = [g.to_numpy() for _, g in anom_days if len(g) >= (24 if hourly else 1)]
    if not anom_blocks:
        anom_blocks = [np.zeros(24 if hourly else 1)]

    # ---- deterministic P50 path per unit (recent median inputs + P50 ambient)
    p50 = pd.DataFrame(index=fidx)
    recent_rows: Dict[str, pd.DataFrame] = {}
    for u in units:
        b = resolve_target(st, u, target)
        rm = st.flags.loc[hidx, f"{u}_steady"]
        R = st.F.loc[hidx[rm.values], b.features]
        if len(R) < 5:                                         # unit not running recently → longer lookback
            look = st.F.index[st.F.index > end - pd.Timedelta(days=120)]
            rm2 = st.flags.loc[look, f"{u}_steady"]
            R = st.F.loc[look[rm2.values], b.features]
        recent_rows[u] = R
        p50[u] = _ensemble_path(b, R, fidx, amb, amb_roll, cal, hourly, k_max=3)

    # ---- availability (deterministic path)
    avail_now = {u: bool(st.flags[f"{u}_running"].iloc[-(24 if hourly else 1):].mean() >= 0.5) for u in units}
    if availability != "All selected units available":
        for u in units:
            if not avail_now[u]:
                p50[u] = 0.0
        down = [u for u in units if not avail_now[u]]
        if down and availability == "As at last record":
            notes.append("Units not running at the last record are held at 0 MW: " + ", ".join(down) + ".")

    # ---- Monte-Carlo
    S, T, U = int(n_samples), len(mc_idx), len(units)
    samples = np.zeros((S, T, U))
    pos = fidx.get_indexer(mc_idx)
    if hourly:
        mc_hour = ((mc_idx - pd.Timedelta(seconds=1)).hour + 1) % 24
        day_of = ((mc_idx - pd.Timedelta(seconds=1)).normalize() - (fidx[0] - pd.Timedelta(seconds=1)).normalize()).days
    else:
        mc_hour = np.zeros(T, int)
        day_of = np.arange(T)
    n_days = int(day_of.max()) + 1
    api_scale = np.where(from_api.iloc[pos].to_numpy(), 0.4, 1.0)
    amb_s = np.empty((S, T))
    for s in range(S):
        a = np.empty(T)
        for dd in range(n_days):
            blk = anom_blocks[rng.integers(len(anom_blocks))]
            sel = day_of == dd
            if hourly:
                a[sel] = blk[np.clip(mc_hour[sel] - 1, 0, len(blk) - 1)]
            else:
                a[sel] = blk[0]
        amb_s[s] = amb.iloc[pos].to_numpy() + a * api_scale
    amb_roll_s = pd.DataFrame(amb_s.T).rolling(2 if hourly else 7, min_periods=1).mean().T.to_numpy()

    # availability states (S, days, U)
    up = np.ones((S, n_days, U), bool)
    if availability == "Historical trip / outage risk (Markov)":
        held = []
        for k, u in enumerate(units):
            pf, pr, now, cur_down = _markov_params(st, u)
            if not avail_now[u] and cur_down > LONG_OUTAGE_DAYS:
                up[:, :, k] = False                     # unit in a long outage stays out
                held.append(u)
                continue
            state = np.full(S, avail_now[u])
            for dd in range(n_days):
                r = rng.random(S)
                state = np.where(state, r >= pf, r < pr)
                up[:, dd, k] = state
        if held:
            notes.append("In a long outage at the last record and held at 0 MW: " + ", ".join(held) + ".")
        for nil, cfg in PLANT.items():                          # STG trip takes its bottoming OECs
            if cfg["stg"] in units:
                ks = units.index(cfg["stg"])
                for o in cfg["steam_oecs"]:
                    if o in units:
                        up[:, :, units.index(o)] &= up[:, :, ks]
        notes.append("Availability: per-unit two-state Markov chain on daily run/stop history (last 365 days); "
                     f"stops longer than {LONG_OUTAGE_DAYS} days are treated as planned outages and left out of the "
                     "return-to-service estimate.")
    elif availability == "As at last record":
        for k, u in enumerate(units):
            up[:, :, k] = avail_now[u]
    else:
        notes.append("Availability: every selected unit assumed available for the whole horizon.")

    for k, u in enumerate(units):
        if progress is not None:
            try:
                progress(k / U, desc=f"Monte-Carlo {u}")
            except Exception:                                      # noqa: BLE001
                pass
        b = resolve_target(st, u, target)
        R = recent_rows[u]
        if len(R) == 0:
            R = pd.DataFrame([b.defaults.reindex(b.features)])
        Rv = R.to_numpy(dtype=float)
        if hourly and len(R):
            rh = ((R.index - pd.Timedelta(seconds=1)).hour + 1) % 24
            rd = (R.index - pd.Timedelta(seconds=1)).normalize()
            by_day_hour = {}
            for i_row, (dday, hr) in enumerate(zip(rd, rh)):
                by_day_hour.setdefault(dday, {})[hr] = i_row
            full = [dd_ for dd_, mp_ in by_day_hour.items() if len(mp_) >= 20]   # bootstrap whole operating days
            days_avail = pd.Index(sorted(full if full else list(by_day_hour)))
            age = (days_avail.max() - days_avail).days.to_numpy(dtype=float)
            hl = max(2.0, n_prior / 4.0)                                       # recency half-life (days)
            w_day = 0.5 ** (age / hl)
            w_day = w_day / w_day.sum()
        rows_idx = np.empty((S, T), int)
        for s in range(S):
            if hourly and len(R):
                for dd in range(n_days):
                    dsel = np.where(day_of == dd)[0]
                    dpick = days_avail[rng.choice(len(days_avail), p=w_day)]
                    mp = by_day_hour[dpick]
                    for t in dsel:
                        rows_idx[s, t] = mp.get(int(mc_hour[t]), next(iter(mp.values())))
            else:
                age_r = (R.index.max() - R.index).days.to_numpy(dtype=float) if len(R) > 1 else np.zeros(len(Rv))
                w_r = 0.5 ** (age_r / max(2.0, n_prior / 4.0))
                rows_idx[s] = rng.choice(len(Rv), size=T, p=w_r / w_r.sum())
        X = Rv[rows_idx.ravel()]
        Xd = pd.DataFrame(X, columns=b.features)
        for f in b.features:
            if f == "Plant_AmbTemp_OC":
                Xd[f] = amb_s.ravel()
            elif f == "Plant_AmbTemp_roll":
                Xd[f] = amb_roll_s.ravel()
            elif f.startswith("cal_"):
                Xd[f] = np.tile(cal[f].iloc[pos].to_numpy(), S)
        pr = predict_frame(b, Xd).reshape(S, T)
        resid = np.array([b.resid_q[q] for q in ("q05", "q10", "q25", "q50", "q75", "q90", "q95")])
        pr = pr + rng.choice(resid, size=(S, T))
        upk = up[:, :, k][:, day_of]
        samples[:, :, k] = np.where(upk, np.maximum(pr, 0.0), 0.0)

    total = samples.sum(axis=2)
    days = (mc_idx - pd.Timedelta(seconds=1)).normalize() if hourly else mc_idx
    dmean = pd.DataFrame(total.T, index=days).groupby(level=0).mean()          # day × S
    daily = pd.DataFrame({"p10": dmean.quantile(0.10, axis=1), "p50": dmean.quantile(0.50, axis=1),
                          "p90": dmean.quantile(0.90, axis=1), "mean": dmean.mean(axis=1)})
    notes.append(f"{S} Monte-Carlo samples on a {'3-hourly' if hourly else 'daily'} grid; recent operating "
                 f"days bootstrapped from the last {n_prior} days (recency half-life {max(2.0, n_prior / 4.0):.1f} d).")
    return ForecastResult(units=list(units), target=target, hist=hist, hist_units=hist_units, fidx=fidx,
                          samples=samples, p50_path=p50, ambient=amb, from_api=from_api, daily_total=daily,
                          notes=notes, step_hours=step_h)


def mc_index(fr: ForecastResult, hourly: bool) -> pd.DatetimeIndex:
    return fr.fidx[(fr.fidx.hour % 3) == 0] if hourly else fr.fidx


def probability_tables(fr: ForecastResult, threshold: float, hourly: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Weekly probability (next 7 weeks) and the empirical picture over the previous N days."""
    idx = mc_index(fr, hourly)
    total = fr.samples.sum(axis=2)                                              # S × T
    days = (idx - pd.Timedelta(seconds=1)).normalize() if hourly else idx
    week = ((days - days.min()).days // 7) + 1
    rows = []
    for w in sorted(set(week)):
        sel = week == w
        wmean = total[:, sel].mean(axis=1)
        e_mwh = wmean * 24 * 7 if sel.sum() else np.nan
        rows.append({"Week": int(w), "From": f"{days[sel].min():%Y-%m-%d}", "To": f"{days[sel].max():%Y-%m-%d}",
                     "P(weekly mean ≥ threshold) %": round(100 * float((wmean >= threshold).mean()), 1),
                     "P(every daily mean ≥ threshold) %": round(100 * float(
                         (pd.DataFrame(total[:, sel].T, index=days[sel]).groupby(level=0).mean() >= threshold).all(axis=0).mean()), 1),
                     "P10 mean MW": round(float(np.quantile(wmean, 0.1)), 2),
                     "P50 mean MW": round(float(np.quantile(wmean, 0.5)), 2),
                     "P90 mean MW": round(float(np.quantile(wmean, 0.9)), 2),
                     "P50 energy MWh": round(float(np.quantile(e_mwh, 0.5)), 0)})
    weekly = pd.DataFrame(rows)
    h = fr.hist.dropna(subset=["actual"])
    cover = float(((h["actual"] >= h["lo"]) & (h["actual"] <= h["hi"])).mean() * 100) if len(h) else np.nan
    prev = pd.DataFrame([{
        "Window": f"previous {len(h)} samples", "Share ≥ threshold (measured) %":
            round(100 * float((h["actual"] >= threshold).mean()), 1) if len(h) else np.nan,
        "Share ≥ threshold (expected) %": round(100 * float((h["expected"] >= threshold).mean()), 1) if len(h) else np.nan,
        "Mean measured MW": round(float(h["actual"].mean()), 2), "Mean expected MW": round(float(h["expected"].mean()), 2),
        "MAE MW": round(float((h["actual"] - h["expected"]).abs().mean()), 3),
        "Band coverage (P10–P90) %": round(cover, 1)}])
    return weekly, prev


def probability_at(fr: ForecastResult, when: Any, threshold: float, hourly: bool) -> Tuple[Dict[str, float], go.Figure]:
    idx = mc_index(fr, hourly)
    t = pd.Timestamp(when)
    k = int(np.argmin(np.abs((idx - t).total_seconds())))
    v = fr.samples[:, k, :].sum(axis=1)
    res = {"time": str(idx[k]), "P(≥ threshold) %": round(100 * float((v >= threshold).mean()), 1),
           "P10": round(float(np.quantile(v, 0.1)), 2), "P50": round(float(np.quantile(v, 0.5)), 2),
           "P90": round(float(np.quantile(v, 0.9)), 2)}
    xs = np.sort(v)
    ex = 1.0 - np.arange(len(xs)) / len(xs)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Distribution", "Exceedance"])
    fig.add_trace(go.Histogram(x=v, nbinsx=30, marker_color=SERIES[0], opacity=0.8, name="samples"), 1, 1)
    fig.add_vline(x=threshold, line=dict(color=INK, dash="dash", width=1))
    fig.add_trace(go.Scatter(x=xs, y=100 * ex, line=dict(color=SERIES[0], width=2), name="P(X ≥ x)"), 1, 2)
    fig.add_vline(x=threshold, line=dict(color=INK, dash="dash", width=1), row=1, col=2)
    style(fig, f"Total at {idx[k]:%Y-%m-%d %H:%M}", height=340)
    fig.update_xaxes(title_text="P (MW)")
    fig.update_yaxes(title_text="samples", row=1, col=1)
    fig.update_yaxes(title_text="P(X ≥ x) (%)", row=1, col=2)
    fig.update_layout(showlegend=False, hovermode="closest")
    return res, fig


def fig_forecast(fr: ForecastResult, hourly: bool, threshold: Optional[float] = None) -> go.Figure:
    idx = mc_index(fr, hourly)
    tot = fr.samples.sum(axis=2)
    q = np.quantile(tot, [0.1, 0.5, 0.9], axis=0)
    fig = go.Figure()
    h = fr.hist
    fig.add_trace(go.Scatter(x=h.index, y=h["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h.index, y=h["lo"], fill="tonexty", fillcolor=hex_rgba(INK2, 0.15), line=dict(width=0),
                             name="Previous: P10–P90 expected", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h.index, y=h["expected"], line=dict(color=INK2, width=1.6, dash="dash"),
                             name="Previous: expected"))
    fig.add_trace(go.Scatter(x=h.index, y=h["actual"], line=dict(color=INK, width=1.4), name="Previous: measured"))
    fig.add_trace(go.Scatter(x=idx, y=q[2], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=idx, y=q[0], fill="tonexty", fillcolor=hex_rgba(SERIES[0], 0.18), line=dict(width=0),
                             name="Forecast: P10–P90"))
    fig.add_trace(go.Scatter(x=idx, y=q[1], line=dict(color=SERIES[0], width=2), name="Forecast: P50"))
    fig.add_trace(go.Scatter(x=fr.p50_path.index, y=fr.p50_path.sum(axis=1), line=dict(color=SERIES[1], width=1.2),
                             name="Forecast: last 3 operating days, units as at last record", opacity=0.9))
    if threshold is not None and threshold > 0:
        fig.add_hline(y=threshold, line=dict(color=INK, width=1, dash="dot"))
    fig.add_vline(x=h.index.max(), line=dict(color=INK2, width=1, dash="dot"))
    return style(fig, f"Total {fr.target}: previous {len(h)} samples and the next {len(fr.daily_total)} days",
                 "", "P (MW)", 440)


def fig_forecast_units(fr: ForecastResult, hourly: bool) -> go.Figure:
    """One panel per NIL so units keep their own colour without two NILs sharing a hue on one axis."""
    idx = mc_index(fr, hourly)
    nils = [n for n in PLANT if any(unit_nil(u) == n for u in fr.units)]
    fig = make_subplots(rows=len(nils), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=[f"{n}: measured (previous) and forecast P50" for n in nils])
    for r, n in enumerate(nils, start=1):
        for k, u in enumerate(fr.units):
            if unit_nil(u) != n:
                continue
            c = unit_color(u)
            d = fr.hist_units[u]
            q = np.quantile(fr.samples[:, :, k], 0.5, axis=0)
            fig.add_trace(go.Scatter(x=d.index, y=d["actual"], line=dict(color=c, width=1), opacity=0.6,
                                     name=f"{u} measured", legendgroup=u), r, 1)
            fig.add_trace(go.Scatter(x=idx, y=q, line=dict(color=c, width=2), name=f"{u} P50", legendgroup=u), r, 1)
        fig.update_yaxes(title_text="P (MW)", row=r, col=1)
    return style(fig, "", height=330 * len(nils) + 80)


def fig_probability_weeks(weekly: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=[f"W{w}" for w in weekly["Week"]], y=weekly["P(weekly mean ≥ threshold) %"],
                marker_color=SERIES[0], text=weekly["P(weekly mean ≥ threshold) %"].map(lambda v: f"{v:.0f}%"),
                textposition="outside", name="P(weekly mean ≥ threshold)")
    style(fig, f"Probability that the weekly mean total reaches {threshold:.1f} MW", "", "P (%)", 320)
    fig.update_yaxes(range=[0, 110])
    fig.update_layout(hovermode="x")
    return fig


# %% [markdown]
# ## 20. Ambient analysis — climatology, calculator, 3-D and time–power views

# %%
def ambient_sweep(st: AppState, units: Sequence[str], target: str, n_prior: int,
                  temps: np.ndarray) -> pd.DataFrame:
    """Mean predicted output over each unit's recent operating samples, swept across an ambient range."""
    end = st.F.index.max()
    hidx = st.F.index[st.F.index > end - pd.Timedelta(days=int(n_prior))]
    out = pd.DataFrame(index=temps)
    for u in units:
        b = resolve_target(st, u, target)
        if b is None:
            continue
        rm = st.flags.loc[hidx, f"{u}_running"]
        R = st.F.loc[hidx[rm.values], b.features]
        if len(R) < 5:
            R = pd.DataFrame([b.defaults.reindex(b.features)])
        R = R.iloc[np.linspace(0, len(R) - 1, min(120, len(R))).astype(int)]
        X = pd.DataFrame(np.tile(R.to_numpy(dtype=float), (len(temps), 1)), columns=b.features)
        tt = np.repeat(temps, len(R))
        for f in ("Plant_AmbTemp_OC", "Plant_AmbTemp_roll"):
            if f in X.columns:
                X[f] = tt
        out[u] = predict_frame(b, X).reshape(len(temps), len(R)).mean(axis=1)
    out.index.name = "ambient_c"
    return out


def calculator_table(st: AppState, units: Sequence[str], target: str, n_prior: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Typical-day output by month for P10 / P50 / P90 ambient (plant climatology) and the
    Tarutung API climatology (bias-corrected) when the archive is loaded."""
    s = plant_ambient(st)
    clim = ambient_climatology(s, st.resolution)
    lvl = clim.groupby(level="month")[["p10", "p50", "p90", "mean"]].mean()
    grid = np.round(np.arange(np.floor(s.quantile(0.005)) - 1, np.ceil(s.quantile(0.995)) + 1.01, 0.25), 2)
    sw = ambient_sweep(st, units, target, n_prior, grid)
    tot = sw.sum(axis=1)
    rows = []
    api_lvl = None
    w = st.weather or {}
    if isinstance(w.get("archive"), pd.DataFrame) and len(w["archive"]):
        a = apply_bias(w["archive"]["temp_c"], w.get("bias", {}))
        api_lvl = a.groupby(a.index.month).agg(p10=lambda x: x.quantile(0.1), p50="median", p90=lambda x: x.quantile(0.9))
    for m, r in lvl.iterrows():
        f = lambda t: float(np.interp(t, grid, tot.values))
        row = {"Month": pd.Timestamp(2026, int(m), 1).strftime("%b"),
               "Ambient P10 °C": round(r["p10"], 1), "Ambient P50 °C": round(r["p50"], 1),
               "Ambient P90 °C": round(r["p90"], 1),
               "P @ P10 amb (MW)": round(f(r["p10"]), 2), "P @ P50 amb (MW)": round(f(r["p50"]), 2),
               "P @ P90 amb (MW)": round(f(r["p90"]), 2)}
        if api_lvl is not None and m in api_lvl.index:
            row["Tarutung API P50 °C (corr.)"] = round(api_lvl.loc[m, "p50"], 1)
            row["P @ Tarutung P50 (MW)"] = round(f(api_lvl.loc[m, "p50"]), 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    sens = []
    for u in sw.columns:
        y = sw[u].to_numpy()
        mid = (grid >= s.quantile(0.1)) & (grid <= s.quantile(0.9))
        slope = np.polyfit(grid[mid], y[mid], 1)[0] if mid.sum() > 3 else np.nan
        sens.append({"Unit": u, "Group": GROUP_LABELS[unit_kind(u)], "dP/dT_amb (MW/°C)": round(float(slope), 4),
                     f"P @ {s.quantile(0.1):.1f} °C": round(float(np.interp(s.quantile(0.1), grid, y)), 3),
                     f"P @ {s.median():.1f} °C": round(float(np.interp(s.median(), grid, y)), 3),
                     f"P @ {s.quantile(0.9):.1f} °C": round(float(np.interp(s.quantile(0.9), grid, y)), 3)})
    return table, pd.DataFrame(sens)


def fig_sweep(sw: pd.DataFrame, s_amb: pd.Series) -> go.Figure:
    """STG and OEC on separate panels (an order of magnitude apart in MW)."""
    groups = [("STG", [u for u in sw.columns if unit_kind(u) == "stg"]),
              ("OEC bottoming and brine", [u for u in sw.columns if unit_kind(u) != "stg"])]
    groups = [g for g in groups if g[1]]
    fig = make_subplots(rows=1, cols=len(groups), subplot_titles=[g[0] for g in groups], horizontal_spacing=0.08)
    for c, (_, us) in enumerate(groups, start=1):
        for u in us:
            dash = "solid" if unit_nil(u) == "NIL-1" else "dot"
            fig.add_trace(go.Scatter(x=sw.index, y=sw[u], name=u, line=dict(color=unit_color(u), width=2, dash=dash)), 1, c)
        for q in (0.1, 0.5, 0.9):
            fig.add_vline(x=float(s_amb.quantile(q)), line=dict(color=INK2, width=1, dash="dot"), row=1, col=c)
        fig.update_xaxes(title_text="T_amb (°C)", row=1, col=c)
        fig.update_yaxes(title_text="P (MW)", row=1, col=c)
    return style(fig, "Predicted output vs ambient over the recent operating samples "
                      "(solid NIL-1, dotted NIL-2; vertical lines: plant ambient P10 / P50 / P90)", height=420)


def total_series(st: AppState, units: Sequence[str], target: str) -> pd.Series:
    cols = []
    for u in units:
        b = resolve_target(st, u, target)
        if b is not None:
            cols.append(b.target_col)
    return st.F[cols].sum(axis=1, min_count=1)


def fig_3d(st: AppState, units: Sequence[str], target: str, view: str, fr: Optional[ForecastResult],
           start: Any, end: Any) -> go.Figure:
    hourly = st.resolution == "Hourly"
    idx = window_index(st, start, end)
    p = total_series(st, units, target).reindex(idx)
    a = st.clean["Plant_AmbTemp_OC"].reindex(idx)
    ok = p.notna() & a.notna() & (p > 0)
    p, a = p[ok], a[ok]
    if len(p) > 7000:
        sel = np.linspace(0, len(p) - 1, 7000).astype(int)
        p, a = p.iloc[sel], a.iloc[sel]
    fig = go.Figure()
    lab = f"{'+'.join(units) if len(units) <= 3 else f'{len(units)} units'} {target}"
    if view == "Surface: date × hour, coloured by ambient (forecast)" and fr is not None and hourly:
        tot = fr.p50_path.sum(axis=1)
        dfp = pd.DataFrame({"p": tot, "a": fr.ambient})
        dfp["day"] = (dfp.index - pd.Timedelta(seconds=1)).normalize()
        dfp["hour"] = (dfp.index - pd.Timedelta(seconds=1)).hour + 1
        Z = dfp.pivot_table(index="hour", columns="day", values="p")
        C = dfp.pivot_table(index="hour", columns="day", values="a")
        fig.add_trace(go.Surface(x=[d.strftime("%Y-%m-%d") for d in Z.columns], y=Z.index, z=Z.values,
                                 surfacecolor=C.values, colorscale="Oranges",
                                 colorbar=dict(title="T_amb (°C)", thickness=12)))
        fig.update_layout(scene=dict(xaxis_title="Date", yaxis_title="Hour", zaxis_title="P (MW)", bgcolor=PANEL))
        title = f"Forecast P50 {lab}: date × hour of day, colour = ambient"
    elif view == "Hour of day × ambient × power (history)" and hourly:
        hh = (p.index - pd.Timedelta(seconds=1)).hour + 1
        fig.add_trace(go.Scatter3d(x=hh, y=a, z=p, mode="markers",
                                   marker=dict(size=2.2, color=a, colorscale="Oranges", opacity=0.7,
                                               colorbar=dict(title="T_amb (°C)", thickness=12)), name="history"))
        fig.update_layout(scene=dict(xaxis_title="Hour", yaxis_title="T_amb (°C)", zaxis_title="P (MW)", bgcolor=PANEL))
        title = f"History {lab}: hour of day, ambient and output"
    else:
        fig.add_trace(go.Scatter3d(x=p.index, y=a, z=p, mode="markers", name="history (measured)",
                                   marker=dict(size=2.2, color=a, colorscale="Oranges", opacity=0.7,
                                               colorbar=dict(title="T_amb (°C)", thickness=12))))
        if fr is not None:
            tot = fr.p50_path.sum(axis=1)
            fig.add_trace(go.Scatter3d(x=tot.index, y=fr.ambient, z=tot, mode="markers",
                                       name="forecast (ambient-driven, last 3 operating days)",
                                       marker=dict(size=2.5, color=SERIES[0], opacity=0.8)))
        fig.update_layout(scene=dict(xaxis_title="Time", yaxis_title="T_amb (°C)", zaxis_title="P (MW)", bgcolor=PANEL))
        title = f"{lab}: time, ambient and output"
    fig.update_layout(template="plotly_dark" if DARK else "simple_white", paper_bgcolor=PANEL, height=620,
                      margin=dict(l=0, r=0, t=50, b=0), font=dict(color=INK),
                      title=dict(text=title, x=0.01, font=dict(size=14)), legend=dict(orientation="h"))
    return fig


def fig_time_power_ambient(st: AppState, units: Sequence[str], target: str, fr: Optional[ForecastResult],
                           start: Any, end: Any) -> go.Figure:
    idx = window_index(st, start, end)
    p = total_series(st, units, target).reindex(idx)
    a = st.clean["Plant_AmbTemp_OC"].reindex(idx)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=False, vertical_spacing=0.11, row_heights=[0.46, 0.27, 0.27],
                        subplot_titles=["Output against time, colour = ambient (measured history; forecast driven by ambient)",
                                        "Mean diurnal output (history)", "Mean diurnal ambient (history)"])
    fig.add_trace(go.Scatter(x=p.index, y=p, mode="lines", line=dict(color=GRID, width=1), showlegend=False,
                             hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=p.index, y=p, mode="markers", name="measured",
                             marker=dict(size=4, color=a, colorscale="Oranges", cmin=float(a.quantile(0.01)),
                                         cmax=float(a.quantile(0.99)),
                                         colorbar=dict(title="T_amb (°C)", thickness=12, len=0.45, y=0.78)),
                             customdata=a, hovertemplate="%{x}<br>P = %{y:.2f} MW<br>T_amb = %{customdata:.1f} °C"), 1, 1)
    if fr is not None:
        tot = fr.p50_path.sum(axis=1)
        fig.add_trace(go.Scatter(x=tot.index, y=tot, mode="markers", name="forecast (ambient-driven)",
                                 marker=dict(size=4, symbol="diamond", color=fr.ambient, colorscale="Oranges",
                                             cmin=float(a.quantile(0.01)), cmax=float(a.quantile(0.99)),
                                             line=dict(color=SERIES[0], width=0.6)),
                                 customdata=fr.ambient,
                                 hovertemplate="%{x}<br>P = %{y:.2f} MW<br>T_amb = %{customdata:.1f} °C"), 1, 1)
    if st.resolution == "Hourly":
        hh = (p.index - pd.Timedelta(seconds=1)).hour + 1
        prof = pd.DataFrame({"p": p.values, "a": a.values, "h": hh}).groupby("h").mean()
        fig.add_trace(go.Scatter(x=prof.index, y=prof["p"], line=dict(color=SERIES[0], width=2), name="mean P"), 2, 1)
        fig.add_trace(go.Scatter(x=prof.index, y=prof["a"], line=dict(color=SERIES[1], width=2), name="mean T_amb"), 3, 1)
        fig.update_xaxes(title_text="Hour of day", row=3, col=1, dtick=3)
        fig.update_xaxes(dtick=3, row=2, col=1)
    else:
        mm = p.index.month
        prof = pd.DataFrame({"p": p.values, "a": a.values, "m": mm}).groupby("m").mean()
        fig.add_trace(go.Scatter(x=prof.index, y=prof["p"], line=dict(color=SERIES[0], width=2), name="mean P"), 2, 1)
        fig.add_trace(go.Scatter(x=prof.index, y=prof["a"], line=dict(color=SERIES[1], width=2), name="mean T_amb"), 3, 1)
        fig.update_xaxes(title_text="Month", row=3, col=1)
    fig.update_yaxes(title_text="P (MW)", row=1, col=1)
    fig.update_yaxes(title_text="P̄ (MW)", row=2, col=1)
    fig.update_yaxes(title_text="T̄_amb (°C)", row=3, col=1)
    style(fig, "", height=780)
    fig.update_layout(hovermode="closest")
    return fig


def fig_climatology(st: AppState) -> go.Figure:
    s = plant_ambient(st)
    clim = ambient_climatology(s, st.resolution)
    fig = go.Figure()
    w = st.weather or {}
    if st.resolution == "Hourly":
        m = clim.reset_index()
        for i, mon in enumerate([1, 4, 7, 10]):
            d = m[m["month"] == mon].sort_values("hour")
            c = SERIES[i]
            fig.add_trace(go.Scatter(x=d["hour"], y=d["p90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=d["hour"], y=d["p10"], fill="tonexty", fillcolor=hex_rgba(c, 0.12),
                                     line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=d["hour"], y=d["p50"], line=dict(color=c, width=2),
                                     name=pd.Timestamp(2026, mon, 1).strftime("%b") + " plant P50"))
        if isinstance(w.get("archive"), pd.DataFrame) and len(w["archive"]):
            arc = w["archive"]["temp_c"]
            hp = arc.groupby(arc.index.hour).median()
            fig.add_trace(go.Scatter(x=hp.index, y=hp.values, line=dict(color=INK, width=1.5, dash="dash"),
                                     name="Tarutung API P50 (all months, raw)"))
        style(fig, "Typical diurnal ambient (plant sensor P10–P90 bands; Jan, Apr, Jul, Oct)", "Hour", "T_amb (°C)", 380)
        fig.update_xaxes(dtick=3)
    else:
        fig.add_trace(go.Scatter(x=clim.index, y=clim["p90"], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=clim.index, y=clim["p10"], fill="tonexty", fillcolor=hex_rgba(SERIES[0], 0.15),
                                 line=dict(width=0), name="P10–P90"))
        fig.add_trace(go.Scatter(x=clim.index, y=clim["p50"], line=dict(color=SERIES[0], width=2), name="plant P50"))
        style(fig, "Typical daily-mean ambient by month (plant sensor)", "Month", "T_amb (°C)", 360)
    if isinstance(w.get("forecast"), pd.DataFrame) and len(w["forecast"]) and st.resolution == "Hourly":
        pass
    return fig


def fig_weather(st: AppState) -> Optional[go.Figure]:
    w = st.weather or {}
    if not isinstance(w.get("forecast"), pd.DataFrame) or not len(w["forecast"]):
        return None
    fc = w["forecast"]["temp_c"]
    fig = go.Figure()
    s = plant_ambient(st)
    recent = s[s.index > s.index.max() - pd.Timedelta(days=14)]
    fig.add_trace(go.Scatter(x=recent.index, y=recent, line=dict(color=INK, width=1.3), name="plant sensor"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc, line=dict(color=INK2, width=1.2, dash="dot"), name="Tarutung API (raw)"))
    fig.add_trace(go.Scatter(x=fc.index, y=apply_bias(fc, w.get("bias", {})), line=dict(color=SERIES[1], width=2),
                             name="Tarutung API (bias-corrected to plant)"))
    fig.add_vline(x=pd.Timestamp.now(), line=dict(color=INK2, width=1, dash="dot"))
    return style(fig, "Ambient: plant sensor and Open-Meteo forecast for Tarutung", "", "T_amb (°C)", 360)


# %% [markdown]
# ## 21. Power against inlet temperature, inlet flow (t/h) and inlet enthalpy

# %%
X_VARS = {
    "Inlet temperature (°C)": ("_InT_C", "T_in (°C)"),
    "Inlet flow (t/h)": ("flow", "ṁ_in (t/h)"),
    "Inlet enthalpy (kJ/kg)": ("_InH_kJkg", "h_in (kJ/kg)"),
    "Thermal input (MWth)": ("_Qin_MWth", "Q_in (MW_th)"),
    "Ambient temperature (°C)": ("amb", "T_amb (°C)"),
}


def xvar_column(st: AppState, u: str, xname: str) -> Optional[str]:
    key = X_VARS[xname][0]
    if key == "flow":
        return st.schema.units[u].flow
    if key == "amb":
        return "Plant_AmbTemp_OC"
    c = f"{u}{key}"
    return c if c in st.F.columns else None


def fig_sensitivity(st: AppState, units: Sequence[str], target: str, xname: str, yname: str,
                    start: Any, end: Any, nbins: int = 20) -> Tuple[go.Figure, pd.DataFrame]:
    """One panel per unit: steady samples, binned median with IQR, and the model's partial dependence."""
    idx = window_index(st, start, end)
    rows, panels = [], []
    for u in units:
        b = resolve_target(st, u, target)
        xc = xvar_column(st, u, xname)
        if b is None or xc is None or xc not in st.F.columns:
            continue
        ii = idx[st.flags.loc[idx, f"{u}_steady"].values]
        x = st.F.loc[ii, xc]
        y = st.F.loc[ii, b.target_col]
        if yname.startswith("Deviation"):
            y = y - predict_frame(b, st.F.loc[ii, b.features])
        ok = x.notna() & y.notna()
        x, y = x[ok], y[ok]
        if len(x) >= 10:
            panels.append((u, b, xc, x, y, ii))
    if not panels:
        fig = go.Figure()
        style(fig, "No steady samples with this variable in the window", height=300)
        return fig, pd.DataFrame()
    ncol = 1 if len(panels) == 1 else 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=[p[0] for p in panels],
                        vertical_spacing=0.12 / max(1, nrow - 1) * 2 if nrow > 1 else 0.1, horizontal_spacing=0.08)
    for k, (u, b, xc, x, y, ii) in enumerate(panels):
        r, c = k // ncol + 1, k % ncol + 1
        col = unit_color(u)
        sel = np.linspace(0, len(x) - 1, min(3000, len(x))).astype(int)
        fig.add_trace(go.Scattergl(x=x.iloc[sel], y=y.iloc[sel], mode="markers", marker=dict(size=3, color=hex_rgba(col, 0.22)),
                                   name="steady samples", showlegend=(k == 0), legendgroup="s", hoverinfo="skip"), r, c)
        slope = np.nan
        edges = np.unique(np.quantile(x, np.linspace(0, 1, nbins + 1)))
        if len(edges) > 2:
            g = pd.DataFrame({"x": x, "y": y, "c": pd.cut(x, edges, include_lowest=True)}).groupby("c", observed=True)
            med = g.agg(x=("x", "median"), y=("y", "median"), q1=("y", lambda v: v.quantile(0.25)),
                        q3=("y", lambda v: v.quantile(0.75)), n=("y", "size"))
            med = med[med["n"] >= 5]
            fig.add_trace(go.Scatter(x=med["x"], y=med["y"], mode="lines+markers", name="binned median (IQR)",
                                     line=dict(color=col, width=2.2), marker=dict(size=7, line=dict(color=PANEL, width=1)),
                                     showlegend=(k == 0), legendgroup="m",
                                     error_y=dict(type="data", symmetric=False, array=med["q3"] - med["y"],
                                                  arrayminus=med["y"] - med["q1"], color=hex_rgba(col, 0.6), thickness=1)), r, c)
            slope = float(np.polyfit(x, y, 1)[0])
        pd_slope = "x not a model input"
        if xc in b.features and not yname.startswith("Deviation"):
            grid = np.linspace(x.quantile(0.02), x.quantile(0.98), 25)
            base = st.F.loc[ii, b.features].sample(min(300, len(ii)), random_state=RANDOM_STATE)
            vals = []
            for gv in grid:
                Xg = base.copy()
                Xg[xc] = gv
                vals.append(float(np.mean(predict_frame(b, Xg))))
            fig.add_trace(go.Scatter(x=grid, y=vals, mode="lines", line=dict(color=INK, width=1.5, dash="dash"),
                                     name="model partial dependence", showlegend=(k == 0), legendgroup="p"), r, c)
            pd_slope = f"{(vals[-1] - vals[0]) / (grid[-1] - grid[0]):.4f}"
        if yname.startswith("Deviation"):
            fig.add_hline(y=0, line=dict(color=INK2, width=1), row=r, col=c)
        lo_, hi_ = float(x.quantile(0.005)), float(x.quantile(0.995))
        pad = 0.05 * max(hi_ - lo_, 1e-6)
        fig.update_xaxes(title_text=X_VARS[xname][1], range=[lo_ - pad, hi_ + pad], row=r, col=c)
        fig.update_yaxes(title_text="P (MW)" if yname.startswith("Power") else "ΔP (MW)", row=r, col=c)
        rows.append({"Unit": u, "Group": GROUP_LABELS[unit_kind(u)], "x channel": xc, "n samples": int(len(x)),
                     "x P10": round(float(x.quantile(0.1)), 2), "x P90": round(float(x.quantile(0.9)), 2),
                     "Data slope dY/dx": round(slope, 5) if np.isfinite(slope) else np.nan,
                     "Model slope dP/dx (PDP)": pd_slope, "corr(x, Y)": round(float(np.corrcoef(x, y)[0, 1]), 3)})
    style(fig, f"{yname} against {xname.lower()} (steady running samples)", height=max(380, 330 * nrow))
    fig.update_layout(hovermode="closest")
    return fig, pd.DataFrame(rows)


# %% [markdown]
# ## 22. Generation calculator (the "Run" panel)
# Inputs are only what an operator sets: ambient, STG-inlet steam per NIL, brine flow and inlet
# temperature per brine OEC, and which units run. Every other model input comes from the unit's own
# steady samples of the last 30 days (an ensemble of real operating points, not a median row).
# * Bottoming OECs receive STG exhaust steam: their condensate-proxy throughput is
#   `STG steam × measured closure ratio`, split by each unit's recent share among the active units and
#   capped at its historical P99. No STG → no bottoming OEC.
# * NIL net = STG gross + Σ OEC net − BOP auxiliary load (exact identity in the DGR; BOP = recent median).
# * "Match current output" adds each unit's mean residual over its last 7 full days.

# %%
@dataclass
class PlantBacktest:
    text: str
    gross: Dict[str, float]
    net: Dict[str, float]


def plant_backtest(st: AppState) -> PlantBacktest:
    """Daily plant-level error on the held-out windows (validation: model trained before it;
    test: model trained on train + validation)."""
    hourly = st.resolution == "Hourly"

    def daily(target: str) -> pd.DataFrame:
        Y, P, N = {}, {}, {}
        for u in ALL_UNITS:
            b = st.models.get((u, target)) or (st.models.get((u, "Gross MW")) if unit_kind(u) == "stg" else None)
            if b is None:
                continue
            y = pd.concat([b.diagnostics["y_val"], b.diagnostics["y_test"]])
            p = pd.concat([b.diagnostics["p_val"], b.diagnostics["p_test"]])
            day = (y.index - pd.Timedelta(seconds=1)).normalize() if hourly else y.index
            Y[u] = y.groupby(day).mean()
            P[u] = p.groupby(day).mean()
            N[u] = y.groupby(day).size()
        Yd, Pd, Nd = pd.DataFrame(Y), pd.DataFrame(P), pd.DataFrame(N).fillna(0)
        run = st.flags[[f"{u}_running" for u in Yd.columns]].astype(int)
        run.columns = Yd.columns
        rday = run.groupby((run.index - pd.Timedelta(seconds=1)).normalize() if hourly else run.index).sum()
        rday = rday.reindex(Yd.index).fillna(0)
        need = 18 if hourly else 1
        ok = ((Nd >= need) | (rday == 0)).all(axis=1) & (Nd.sum(axis=1) > 0)
        return pd.DataFrame({"y": Yd[ok].sum(axis=1), "p": Pd[ok].sum(axis=1)})

    def stats(d: pd.DataFrame) -> Dict[str, float]:
        d = d[d["y"] > 1]
        if len(d) < 5:
            return {"n": len(d)}
        pe = (d["p"] - d["y"]).abs() / d["y"] * 100
        e = (d["p"] - d["y"]).abs()
        return {"n": len(d), "mape": float(pe.mean()), "within5": float((pe <= 5).mean() * 100),
                "p90pct": float(pe.quantile(0.9)), "r2": float(r2_score(d["y"], d["p"])),
                "mae": float(e.mean()), "p90mw": float(e.quantile(0.9)),
                "start": d.index.min(), "end": d.index.max()}

    g, n = stats(daily("Gross MW")), stats(daily("Net MW"))
    days = st.F.index.normalize().unique()
    zoo_n = len(model_zoo(st.fast)) + 1
    if g.get("n", 0) >= 5:
        txt = (f"**Expected generation from steam and brine.** Learned from {len(days):,} stored days "
               f"({days.min():%d %b %Y} – {days.max():%d %b %Y}), one model per unit chosen as the lowest validation error "
               f"of {zoo_n} candidates. Measured on {g['n']} steady days of the held-out windows "
               f"({g['start']:%d %b %Y} – {g['end']:%d %b %Y}), each predicted by a model that had not seen that day: "
               f"plant gross **{g['mape']:.1f}% average error**, {g['within5']:.0f}% of days within 5%, 9 of 10 within "
               f"{g['p90pct']:.1f}%, R² {g['r2']:.3f}")
        if n.get("n", 0) >= 5:
            txt += (f"; units' net (STG gross + OEC net) **{n['mape']:.1f}% average error**, {n['within5']:.0f}% of days "
                    f"within 5%, 9 of 10 within {n['p90pct']:.1f}%, R² {n['r2']:.3f}")
        txt += "."
    else:
        txt = "**Expected generation from steam and brine.** Too few complete held-out days for a plant-level error."
    return PlantBacktest(text=txt, gross=g, net=n)


def _baseline_rows(st: AppState, u: str, b: ModelBundle, days: int = CALC_BASELINE_DAYS, k: int = 60) -> pd.DataFrame:
    end = st.F.index.max()
    look = st.F.index[st.F.index > end - pd.Timedelta(days=days)]
    m = st.flags.loc[look, f"{u}_steady"]
    R = st.F.loc[look[m.values], b.features]
    if len(R) < 5:
        look = st.F.index[st.F.index > end - pd.Timedelta(days=180)]
        m = st.flags.loc[look, f"{u}_steady"]
        R = st.F.loc[look[m.values], b.features]
    if len(R) == 0:
        R = pd.DataFrame([b.defaults.reindex(b.features)])
    return R.iloc[np.linspace(0, len(R) - 1, min(k, len(R))).astype(int)]


def calc_baseline(st: AppState, days: int = CALC_BASELINE_DAYS) -> Dict[str, float]:
    """Median operator inputs over the last `days` (used by "Reset to the last 30 days")."""
    end = st.F.index.max()
    W = st.F[st.F.index > end - pd.Timedelta(days=days)]
    out = {"ambient": round(float(W["Plant_AmbTemp_OC"].median()), 1)}
    for nil, cfg in PLANT.items():
        stg = st.schema.units[cfg["stg"]]
        run = st.flags.loc[W.index, f"{cfg['stg']}_running"]
        v = W.loc[run, stg.flow].median() if run.any() else W[stg.flow][W[stg.flow] > 50].median()
        out[f"{cfg['stg']}_flow"] = round(float(v), 0) if np.isfinite(v) else 650.0
        for o in cfg["brine_oecs"]:
            u = st.schema.units[o]
            r = st.flags.loc[W.index, f"{o}_running"]
            f = W.loc[r, u.flow].median() if r.any() else np.nan
            t = W.loc[r, f"{o}_InTemp_OC"].median() if r.any() else np.nan
            out[f"{o}_flow"] = round(float(f), 0) if np.isfinite(f) else 800.0
            out[f"{o}_temp"] = round(float(t), 1) if np.isfinite(t) else 177.0
    return out


def _bias(st: AppState, u: str, target: str, days: int = MATCH_DAYS) -> float:
    b = resolve_target(st, u, target)
    end = st.F.index.max()
    look = st.F.index[st.F.index > end - pd.Timedelta(days=days)]
    m = st.flags.loc[look, f"{u}_steady"] & st.F.loc[look, b.target_col].notna()
    if m.sum() < (24 if st.resolution == "Hourly" else 2):
        return 0.0
    ii = look[m.values]
    return float((st.F.loc[ii, b.target_col] - predict_frame(b, st.F.loc[ii, b.features])).mean())


def _recent_share(st: AppState, nil: str, active: Sequence[str]) -> Dict[str, float]:
    end = st.F.index.max()
    look = st.F.index[st.F.index > end - pd.Timedelta(days=90)]
    med = {}
    for u in active:
        c = st.schema.units[u].flow
        m = st.flags.loc[look, f"{u}_steady"]
        v = st.F.loc[look[m.values], c].median() if m.any() else st.F[c][st.F[c] > 1].median()
        med[u] = float(v) if np.isfinite(v) and v > 0 else 1.0
    tot = sum(med.values())
    return {u: v / tot for u, v in med.items()}


def calc_generation(st: AppState, ambient: float, active: Dict[str, bool], stg_flow: Dict[str, float],
                    brine_flow: Dict[str, float], brine_temp: Dict[str, float], match: bool = False) -> Dict[str, Any]:
    rows, notes = [], []
    nil_tot = {}
    for nil, cfg in PLANT.items():
        side, stg = cfg["side"], cfg["stg"]
        stg_on = bool(active.get(stg))
        steam_on = [u for u in cfg["steam_oecs"] if active.get(u)]
        brine_on = [u for u in cfg["brine_oecs"] if active.get(u)]
        if steam_on and not stg_on:
            notes.append(f"{nil}: bottoming OECs need STG exhaust steam — {', '.join(steam_on)} set to 0 MW with {stg} off.")
            steam_on = []
        sflow = float(stg_flow.get(stg) or 0.0)
        cr = closure_ratio_calc(st, nil)
        alloc = {}
        if steam_on:
            share = _recent_share(st, nil, steam_on)
            tot = sflow * cr
            for u in steam_on:
                b = st.models.get((u, "Gross MW"))
                cap = float(b.ranges.loc[st.schema.units[u].flow, "p99"]) if b is not None and st.schema.units[u].flow in b.ranges.index else np.inf
                alloc[u] = min(tot * share[u], cap)
            if sum(alloc.values()) < tot - 1:
                notes.append(f"{nil}: {tot - sum(alloc.values()):.0f} t/h of exhaust steam exceeds what the active bottoming "
                             "OECs have historically accepted (P99 cap).")
        bhdr = sum(float(brine_flow.get(u) or 0) for u in brine_on)
        g_sum = n_sum = 0.0
        for u in [stg] + cfg["steam_oecs"] + cfg["brine_oecs"]:
            on = (u == stg and stg_on) or (u in steam_on) or (u in brine_on)
            rec = {"NIL": nil, "Unit": u, "Group": GROUP_LABELS[unit_kind(u)], "Running": "on" if on else "off",
                   "Gross MW": 0.0, "Net MW": 0.0, "P10 gross": 0.0, "P90 gross": 0.0, "Support": "—",
                   "Throughput (t/h)": np.nan}
            if on:
                ov = {"Plant_AmbTemp_OC": ambient, "Plant_AmbTemp_roll": ambient}
                if unit_kind(u) in ("stg", "steam_oec"):
                    ov[st.schema.units[stg].flow] = sflow
                    ov[f"cfg_NIL{side}_n_steam_oec"] = len(steam_on)
                    for sib in cfg["steam_oecs"]:
                        ov[f"cfg_{sib}_active"] = int(sib in steam_on)
                if unit_kind(u) == "steam_oec":
                    ov[st.schema.units[u].flow] = alloc[u]
                    rec["Throughput (t/h)"] = round(alloc[u], 1)
                if unit_kind(u) == "stg":
                    rec["Throughput (t/h)"] = round(sflow, 1)
                if unit_kind(u) == "brine_oec":
                    ov.update({st.schema.units[u].flow: float(brine_flow.get(u) or 0), f"{u}_InTemp_OC": float(brine_temp.get(u) or 0),
                               f"NIL{side}_BrineHeader_Flow_TH": bhdr, f"cfg_NIL{side}_n_brine_oec": len(brine_on)})
                    for sib in cfg["brine_oecs"]:
                        ov[f"cfg_{sib}_active"] = int(sib in brine_on)
                    rec["Throughput (t/h)"] = round(float(brine_flow.get(u) or 0), 1)
                vals = {}
                for tname in ("Gross MW", "Net MW"):
                    b = st.models.get((u, tname))
                    if b is None:
                        continue
                    R = _baseline_rows(st, u, b).copy()
                    for k_, v_ in ov.items():
                        if k_ in R.columns:
                            R[k_] = v_
                    p = float(np.mean(predict_frame(b, R)))
                    if match:
                        p += _bias(st, u, tname)
                    vals[tname] = max(p, 0.0)
                    if tname == "Gross MW":
                        rec["P10 gross"] = round(max(p + b.resid_q["q10"], 0), 3)
                        rec["P90 gross"] = round(p + b.resid_q["q90"], 3)
                        x = R.median(numeric_only=True).reindex(b.features)
                        for k_, v_ in ov.items():
                            if k_ in x.index:
                                x[k_] = v_
                        rec["Support"] = b.support.assess(x.to_numpy())["level"]
                rec["Gross MW"] = round(vals.get("Gross MW", 0.0), 3)
                rec["Net MW"] = round(vals.get("Net MW", vals.get("Gross MW", 0.0)) if unit_kind(u) != "stg" else vals.get("Gross MW", 0.0), 3)
                if unit_kind(u) == "steam_oec" and rec["Gross MW"] >= OEC_LIMITER_MW:
                    rec["Support"] += " · limiter"
            g_sum += rec["Gross MW"]
            n_sum += rec["Net MW"]
            rows.append(rec)
        bop = 0.0
        if stg_on and f"NIL{side}_BOP_MW" in st.F.columns:
            end = st.F.index.max()
            look = st.F.index[st.F.index > end - pd.Timedelta(days=CALC_BASELINE_DAYS)]
            run = st.flags.loc[look, f"{stg}_running"]
            v = st.F.loc[look[run.values], f"NIL{side}_BOP_MW"].median() if run.any() else st.F[f"NIL{side}_BOP_MW"].median()
            bop = float(v) if np.isfinite(v) else 0.0
        net = n_sum - bop
        nil_tot[nil] = {"gross": g_sum, "net": net, "aux_pct": 100 * (g_sum - net) / g_sum if g_sum > 0 else np.nan,
                        "bop": bop, "closure": cr}
    df = pd.DataFrame(rows)
    gross = sum(v["gross"] for v in nil_tot.values())
    net = sum(v["net"] for v in nil_tot.values())
    if match:
        notes.append(f"Match current output: each unit corrected by its mean residual over the last {MATCH_DAYS} full days.")
    weak = df[df["Support"].astype(str).str.startswith(("LOW", "OUTSIDE"))]["Unit"].tolist()
    if weak:
        notes.append("Extrapolation (LOW / OUTSIDE HISTORICAL RANGE support): " + ", ".join(weak) + ".")
    return {"units": df, "nil": nil_tot, "gross": gross, "net": net, "notes": notes}


def closure_ratio_calc(st: AppState, nil: str) -> float:
    cfg = PLANT[nil]
    stg = st.schema.units[cfg["stg"]]
    oc = [st.schema.units[u].flow for u in cfg["steam_oecs"] if st.schema.units[u].flow in st.F.columns]
    s = st.F[oc].sum(axis=1, min_count=1)
    m = (st.F[stg.flow] > 100) & (s > 0) & st.flags[f"{cfg['stg']}_steady"]
    m &= st.F.index > st.F.index.max() - pd.Timedelta(days=365)
    v = float((s[m] / st.F.loc[m, stg.flow]).median()) if m.any() else np.nan
    return v if np.isfinite(v) else 0.85


def tiles_html(res: Dict[str, Any], bt: Optional[PlantBacktest]) -> str:
    def tile(title, big, sub):
        return (f'<div class="nil-tile"><div class="nil-tile-t">{title}</div><div class="nil-tile-b">{big}</div>'
                f'<div class="nil-tile-s">{sub}</div></div>')
    t = []
    for nil, v in res["nil"].items():
        sub = (f"gross · net {v['net']:.1f} MW (aux {v['aux_pct']:.1f}%)" if np.isfinite(v["aux_pct"]) else "no unit running")
        t.append(tile(f"{nil} expected", f"{v['gross']:.1f} MW", sub))
    g = bt.gross if bt else {}
    sub_g = (f"±{g['mae']:.1f} MW typical · ±{g['p90mw']:.1f} MW for 9 of 10 days" if g.get("mae") is not None else "")
    t.append(tile("Plant expected (gross)", f"{res['gross']:.1f} MW", sub_g))
    pct = 100 * res["net"] / URC_NET_MW if URC_NET_MW else np.nan
    t.append(tile("Plant expected (net)", f"{res['net']:.1f} MW",
                  f"{pct:.1f}% of URC {URC_NET_MW:.2f} MW · {res['net'] * 24:,.0f} MWh/day"))
    return '<div class="nil-tiles">' + "".join(t) + "</div>"


def fig_calc_units(df: pd.DataFrame) -> go.Figure:
    d = df[df["Running"] == "on"]
    fig = go.Figure()
    if len(d):
        fig.add_bar(x=d["Unit"], y=d["Gross MW"], name="Gross", marker_color=[unit_color(u) for u in d["Unit"]],
                    error_y=dict(type="data", symmetric=False, array=d["P90 gross"] - d["Gross MW"],
                                 arrayminus=d["Gross MW"] - d["P10 gross"], color=INK2, thickness=1))
        fig.add_bar(x=d["Unit"], y=d["Net MW"], name="Net", marker_color=[hex_rgba(unit_color(u), 0.45) for u in d["Unit"]])
    style(fig, "Expected output per running unit (whiskers: gross P10–P90)", "", "P (MW)", 360)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06, hovermode="x")
    return fig

# %% [markdown]
# ## 22. Reports used by the GUI

# %%
def report_dataset(st: AppState) -> str:
    t = st.time
    nacc = sum(b.accepted for b in st.models.values())
    return "\n".join([
        f"### Dataset — {st.raw.sheet} ({st.resolution})",
        f"- **File**: `{os.path.basename(st.path)}` · {st.raw.n_lines:,} lines · {st.raw.n_cols} columns used "
        f"({st.raw.offset} helper column(s) dropped)",
        f"- **Period**: {t.start:%Y-%m-%d %H:%M} → {t.end:%Y-%m-%d %H:%M} · **{t.n_obs:,} observations** · step `{t.interval}`",
        f"- **Timestamp rule**: {t.rule}",
        f"- **Duplicates** {t.n_duplicates} · **missing stamps** {t.n_missing}",
        f"- **Text tokens**: bad {int(st.raw.bad_tokens['count'].sum()) if len(st.raw.bad_tokens) else 0} "
        f"({', '.join(f'`{r.token}`×{r.count}' for r in st.raw.bad_tokens.head(6).itertuples()) or 'none'}), "
        f"repaired {int(st.raw.repaired_tokens['count'].sum()) if len(st.raw.repaired_tokens) else 0} "
        "(numbers stored as text, dotted thousands separators)",
        f"- **Models**: {len(st.models)} trained, {nacc} accepted at ≤ {ACCEPT_REL_MAE * 100:.0f}% of median output "
        f"({'fast' if st.fast else 'full'} zoo) · built in {st.build_seconds:.0f} s",
        f"- **Steam properties**: {steam_tables().source}",
    ])


def report_missing(st: AppState) -> str:
    return ("### Channels absent from the historian (reported, never invented)\n"
            + "\n".join(f"- {m}" for m in st.schema.missing)) if st.schema.missing else "All expected channels present."


def report_quality(st: AppState) -> str:
    c = st.clean_report
    lines = ["### Cleaning summary",
             f"- Missing cells: {c.missing_pct_before:.2f}% at load → {c.missing_pct_after:.2f}% after cleaning "
             "(voided readings are not imputed; only short input gaps are reconstructed)",
             f"- {c.ambient_note}"]
    if st.reconcile is not None:
        r = st.reconcile.abs()
        bad = (r > 0.5).sum()
        lines.append(f"- **Database cross-check** (daily mean of `DGR_Hourly` vs `DGR_Daily`, gross MW): "
                     f"{int((r > 0.5).any(axis=1).sum())} of {len(r):,} dates disagree by > 0.5 MW on at least one unit "
                     f"(worst: {bad.idxmax()} on {int(bad.max())} dates).")
    lines += [f"- {n}" for n in c.notes]
    return "\n".join(lines)


def model_overview(st: AppState) -> pd.DataFrame:
    rows = []
    for (u, t), b in st.models.items():
        rows.append({"Unit": u, "Group": GROUP_LABELS[b.kind], "NIL": b.nil, "Target": t, "Model": b.best_name,
                     "Accepted": "yes" if b.accepted else "NO", "Retry": b.attempt,
                     "Robust removed": b.n_removed_robust, "Train n": b.n_train, "Val n": b.n_val, "Test n": b.n_test,
                     "Val MAE": round(b.val_metrics["MAE"], 3), "Val R²": round(b.val_metrics["R2"], 3),
                     "Val MAPE %": round(b.val_metrics["MAPE"], 2),
                     "Test MAE": round(b.test_metrics.get("MAE", np.nan), 3),
                     "Test R²": round(b.test_metrics.get("R2", np.nan), 3),
                     "Test bias": round(b.test_metrics.get("Bias", np.nan), 3),
                     "Diag. threshold": round(b.diag_threshold, 3), "Flags": " | ".join(b.warnings)})
    return pd.DataFrame(rows).sort_values(["NIL", "Group", "Unit", "Target"]).reset_index(drop=True)


def group_performance(st: AppState) -> pd.DataFrame:
    rows = []
    for scope, sel in [("NIL-1", lambda b: b.nil == "NIL-1"), ("NIL-2", lambda b: b.nil == "NIL-2"),
                       ("STG", lambda b: b.kind == "stg"), ("OEC bottoming", lambda b: b.kind == "steam_oec"),
                       ("OEC brine", lambda b: b.kind == "brine_oec")]:
        for tname in ("Gross MW", "Net MW"):
            for win in ("val", "test"):
                ys = [b.diagnostics[f"y_{win}"] for (u, t), b in st.models.items() if t == tname and sel(b)]
                ps = [b.diagnostics[f"p_{win}"] for (u, t), b in st.models.items() if t == tname and sel(b)]
                if not ys or sum(len(y) for y in ys) == 0:
                    continue
                m = metrics(pd.concat(ys).to_numpy(), pd.concat(ps).to_numpy())
                rows.append({"Scope": scope, "Target": tname, "Window": win,
                             **{k: round(v, 3) for k, v in m.items() if k != "n"}, "n": m["n"]})
    return pd.DataFrame(rows)


def fig_model(b: ModelBundle) -> go.Figure:
    y, p, scope = b.diagnostics["y_test"], b.diagnostics["p_test"], "test"
    if len(y) == 0:
        y, p, scope = b.diagnostics["y_val"], b.diagnostics["p_val"], "validation"
    yv, pv = b.diagnostics["y_val"], b.diagnostics["p_val"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.38, 0.62],
                        subplot_titles=[f"Measured vs predicted ({scope}, n = {len(y)})", "Residual over time"])
    if len(y):
        lim = [float(min(y.min(), p.min())), float(max(y.max(), p.max()))]
        fig.add_trace(go.Scattergl(x=y, y=p, mode="markers", marker=dict(size=3, color=hex_rgba(unit_color(b.unit), 0.4)),
                                   name=scope), 1, 1)
        fig.add_trace(go.Scatter(x=lim, y=lim, line=dict(color=INK, dash="dash", width=1), name="1:1"), 1, 1)
    fig.add_trace(go.Scattergl(x=yv.index, y=yv - pv, mode="markers", marker=dict(size=2.5, color=INK2), name="validation"), 1, 2)
    if len(b.diagnostics["y_test"]):
        yt, pt = b.diagnostics["y_test"], b.diagnostics["p_test"]
        fig.add_trace(go.Scattergl(x=yt.index, y=yt - pt, mode="markers",
                                   marker=dict(size=2.5, color=unit_color(b.unit)), name="test"), 1, 2)
    fig.add_hline(y=0, line=dict(color=INK, width=1), row=1, col=2)
    for s in (b.diag_threshold, -b.diag_threshold):
        fig.add_hline(y=s, line=dict(color=STATUS["DATA FAULT"], width=1, dash="dot"), row=1, col=2)
    style(fig, f"{b.unit} · {b.target_name} · {b.best_name}", height=400)
    fig.update_xaxes(title_text="P measured (MW)", row=1, col=1)
    fig.update_yaxes(title_text="P predicted (MW)", row=1, col=1)
    fig.update_yaxes(title_text="e (MW)", row=1, col=2)
    fig.update_layout(hovermode="closest")
    return fig


def fig_importance(b: ModelBundle) -> go.Figure:
    imp = b.importance.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=imp["importance_MW"], y=imp["feature"], orientation="h", marker_color=unit_color(b.unit),
                           error_x=dict(array=imp["std"], color=INK2, thickness=1)))
    style(fig, "Permutation importance (association learned by the model, not causation)", "ΔMAE (MW)", "", 380)
    fig.update_layout(hovermode="y")
    return fig


def fig_availability(st: AppState) -> go.Figure:
    units = [u for u in ALL_UNITS if f"{u}_running" in st.flags.columns]
    run = st.flags[[f"{u}_running" for u in units]].astype(float)
    if st.resolution == "Hourly":
        run = run.groupby((run.index - pd.Timedelta(seconds=1)).normalize()).mean()
    fig = go.Figure(go.Heatmap(z=run.T.values, x=run.index, y=units, colorscale="Blues", zmin=0, zmax=1,
                               colorbar=dict(title="running", thickness=12, tickformat=".0%")))
    style(fig, "Daily running fraction by unit", "", "", 420)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    return fig


def fig_raw_vs_clean(st: AppState, col: str, start: Any, end: Any) -> go.Figure:
    idx = window_index(st, start, end)
    raw = st.raw_frame[col].reindex(idx) if col in st.raw_frame.columns else pd.Series(np.nan, index=idx)
    cl = st.clean[col].reindex(idx) if col in st.clean.columns else st.F[col].reindex(idx)
    code = st.mask[col].reindex(idx).fillna(0).astype(int) if col in st.mask.columns else pd.Series(0, index=idx)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=idx, y=raw, line=dict(color=GRID, width=3), name="raw"))
    fig.add_trace(go.Scatter(x=idx, y=cl, line=dict(color=INK, width=1.3), name="cleaned"))
    palette = {2: STATUS["DATA FAULT"], 3: STATUS["COMMON-MODE"], 4: STATUS["PERFORMANCE DEVIATION"],
               5: "#6a4ce2", 6: "#257de0", 7: "#ec4647", 9: "#9c9c9c"}
    for c0 in sorted(set(code % 20) - {0, 1}):
        m = (code % 20) == c0
        fig.add_trace(go.Scatter(x=idx[m.values], y=raw[m.values], mode="markers", name=FAULT_LABEL[c0],
                                 marker=dict(size=7, color=palette.get(c0, INK2), line=dict(color=PANEL, width=1))))
    rec = code >= 20
    if rec.any():
        fig.add_trace(go.Scatter(x=idx[rec.values], y=cl[rec.values], mode="markers", name="reconstructed",
                                 marker=dict(size=5, symbol="x", color=SERIES[2])))
    return style(fig, f"{col}: raw vs cleaned", "", col.split("_")[-1], 380)




# %% [markdown]
# ## 23. Gradio GUI
# Every tab uses the same **Run** panel: group buttons (NIL-1, NIL-2, All STG, All bottoming OEC, All brine
# OEC, Everything, All off) that switch a group on, or off when it is all on, plus single-unit ticks per NIL.

# %%
import gradio as gr

APP: Dict[str, Any] = {"state": None, "forecast": None, "backtest": None}
DISCLAIMER = ("> **Predicted performance is decision support, not an engineering recommendation or a control "
              "setpoint.** Models describe associations learned from historical DGR records; they do not establish "
              "causality. Results marked LOW / OUTSIDE HISTORICAL RANGE are extrapolation.")

RUN_BUTTONS = ["NIL-1", "NIL-2", "All STG", "All bottoming OEC", "All brine OEC", "Everything", "All off"]
RUN_GROUPS = {
    "NIL-1": [PLANT["NIL-1"]["stg"]] + PLANT["NIL-1"]["steam_oecs"] + PLANT["NIL-1"]["brine_oecs"],
    "NIL-2": [PLANT["NIL-2"]["stg"]] + PLANT["NIL-2"]["steam_oecs"] + PLANT["NIL-2"]["brine_oecs"],
    "All STG": [c["stg"] for c in PLANT.values()],
    "All bottoming OEC": [u for c in PLANT.values() for u in c["steam_oecs"]],
    "All brine OEC": [u for c in PLANT.values() for u in c["brine_oecs"]],
    "Everything": list(ALL_UNITS), "All off": [],
}


def _label(u: str) -> str:
    return re.sub(r"(STG|OEC)(\d+)", r"\1 \2", u)


def units_from(vals: Sequence[Any]) -> List[str]:
    """Panel values (per NIL: STG bool, bottoming list, brine bool, brine bool) → unit list."""
    out, k = [], 0
    for nil, cfg in PLANT.items():
        stg_on, bott, b1, b2 = vals[k:k + 4]
        k += 4
        if stg_on:
            out.append(cfg["stg"])
        out += [u for u in cfg["steam_oecs"] if u in (bott or [])]
        out += [u for u, on in zip(cfg["brine_oecs"], (b1, b2)) if on]
    return out


def values_from(units: Sequence[str]) -> List[Any]:
    s = set(units)
    out = []
    for nil, cfg in PLANT.items():
        out += [cfg["stg"] in s, [u for u in cfg["steam_oecs"] if u in s]] + [u in s for u in cfg["brine_oecs"]]
    return out


def _toggle(name: str):
    def fn(*vals):
        cur, grp = set(units_from(vals)), set(RUN_GROUPS[name])
        if name == "All off":
            new = set()
        elif grp <= cur:
            new = cur - grp
        else:
            new = cur | grp
        return values_from(sorted(new, key=ALL_UNITS.index))
    return fn


def run_panel(default_units: Sequence[str] = tuple(ALL_UNITS), with_inputs: bool = False):
    """Builds the Run panel. Returns (selection components in fixed order, input components, button events)."""
    sel, inp, btns = [], {}, {}
    with gr.Row(elem_classes="nil-card nil-runrow"):
        gr.HTML("<b class='nil-run'>Run:</b>", elem_classes="nil-shrink")
        for name in RUN_BUTTONS:
            btns[name] = gr.Button(name, size="sm", elem_classes="nil-btn", min_width=60)
        gr.HTML("<span class='nil-hint'>A button switches its group on, or off when it is all on; tick single units below.</span>")
    dsel = set(default_units)
    with gr.Row(equal_height=True):
        for nil, cfg in PLANT.items():
            with gr.Column(elem_classes="nil-card"):
                gr.HTML(f"<div class='nil-h'>{nil}</div>")
                with gr.Row(elem_classes="nil-line"):
                    cb = gr.Checkbox(cfg["stg"] in dsel, label=_label(cfg["stg"]), elem_classes="nil-unit", min_width=90)
                    sel.append(cb)
                    if with_inputs:
                        inp[f"{cfg['stg']}_flow"] = gr.Number(650, label="STG-inlet steam (t/h)", elem_classes="nil-num", min_width=110)
                cg = gr.CheckboxGroup([(_label(u), u) for u in cfg["steam_oecs"]],
                                      value=[u for u in cfg["steam_oecs"] if u in dsel], label="Bottoming OEC",
                                      elem_classes="nil-line")
                sel.append(cg)
                for o in cfg["brine_oecs"]:
                    with gr.Row(elem_classes="nil-line"):
                        cb = gr.Checkbox(o in dsel, label=_label(o), elem_classes="nil-unit", min_width=90)
                        sel.append(cb)
                        if with_inputs:
                            inp[f"{o}_flow"] = gr.Number(800, label="brine (t/h)", elem_classes="nil-num", min_width=100)
                            inp[f"{o}_temp"] = gr.Number(177, label="inlet (°C)", elem_classes="nil-num", min_width=90)
    events = {name: b.click(_toggle(name), sel, sel) for name, b in btns.items()}
    return sel, inp, events


def _st() -> AppState:
    st = APP.get("state")
    if st is None:
        raise gr.Error("Load the workbook and build first (tab 1).")
    return st


def _default_window(days: int = 7) -> Tuple[str, str]:
    st = APP.get("state")
    if st is None:
        return "", ""
    e = st.F.index.max()
    return f"{(e - pd.Timedelta(days=days)):%Y-%m-%d}", f"{(e - pd.Timedelta(seconds=1)):%Y-%m-%d}"


N_SEL = 8   # number of selection components in a Run panel


# --- tab 1: dataset --------------------------------------------------------------------------------
def do_build(file_obj, resolution, fast, progress=gr.Progress()):
    path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None)
    if not path:
        raise gr.Error("Upload the DGR workbook (.xlsx) first.")
    try:
        st = build_everything(path, resolution, fast=bool(fast), progress=progress)
    except Exception:                                              # noqa: BLE001
        import traceback
        return (f"### Build failed\n```\n{traceback.format_exc()[-2500:]}\n```", "", pd.DataFrame(), pd.DataFrame(), "")
    set_state(st)
    return _tab1(st)


def set_state(st: AppState) -> None:
    APP["state"], APP["forecast"] = st, None
    try:
        APP["backtest"] = plant_backtest(st)
    except Exception as exc:                                       # noqa: BLE001
        APP["backtest"] = None
        print("[backtest]", exc)


def _tab1(st: AppState):
    cm = st.cmap.frame[["raw_col", "block", "canonical", "meaning", "unit", "role", "nil_side"]]
    log = "\n".join(f"- {x}" for x in st.train_log) or "No retries were needed: every model met tolerance on the first pass."
    return report_dataset(st), report_missing(st), cm, st.leakage, "### Training log\n" + log


# --- tab 2: generation calculator ------------------------------------------------------------------
CALC_INPUT_KEYS = [f"{c['stg']}_flow" for c in PLANT.values()] + \
    [f"{o}_{k}" for c in PLANT.values() for o in c["brine_oecs"] for k in ("flow", "temp")]


def do_calc(ambient, match, *rest):
    st = APP.get("state")
    if st is None:
        return "Load the workbook and build first (tab 1).", "", "", pd.DataFrame(), None
    sel, vals = rest[:N_SEL], dict(zip(CALC_INPUT_KEYS, rest[N_SEL:]))
    units = set(units_from(sel))
    active = {u: (u in units) for u in ALL_UNITS}
    stg_flow = {c["stg"]: vals[f"{c['stg']}_flow"] for c in PLANT.values()}
    bflow = {o: vals[f"{o}_flow"] for c in PLANT.values() for o in c["brine_oecs"]}
    btemp = {o: vals[f"{o}_temp"] for c in PLANT.values() for o in c["brine_oecs"]}
    try:
        res = calc_generation(st, float(ambient or 22.0), active, stg_flow, bflow, btemp, bool(match))
    except Exception as exc:                                       # noqa: BLE001 — redo without the bias correction
        res = calc_generation(st, float(ambient or 22.0), active, stg_flow, bflow, btemp, False)
        res["notes"].append(f"Match-current correction failed ({exc}); shown uncorrected.")
    bt = APP.get("backtest")
    head = bt.text if bt else ""
    notes = "\n".join(f"- {n}" for n in res["notes"])
    cr = " · ".join(f"{k}: closure {v['closure']:.3f}, BOP {v['bop']:.2f} MW" for k, v in res["nil"].items())
    notes += f"\n\n<span class='nil-hint'>Bottoming-OEC throughput = STG steam × closure ratio (measured, last 365 d) split by " \
             f"recent shares · NIL net = STG gross + Σ OEC net − BOP · {cr}</span>"
    return head, tiles_html(res, bt), notes, res["units"], fig_calc_units(res["units"])


def do_calc_reset():
    st = _st()
    b = calc_baseline(st)
    return [b["ambient"]] + [b[k] for k in CALC_INPUT_KEYS]


# --- tab 3: unit run & diagnosis ---------------------------------------------------------------------
def do_run(*args, progress=gr.Progress()):
    st = _st()
    units = units_from(args[:N_SEL])
    target, start, end, adaptive = args[N_SEL:]
    if not units:
        raise gr.Error("Tick at least one unit in the Run panel.")
    progress(0.1, desc="Predicting expected power")
    try:
        long, summary, flagged = diagnose(st, units, target, start, end, adaptive=bool(adaptive))
    except Exception as exc:                                       # noqa: BLE001 — redo once, plainer settings
        try:
            long, summary, flagged = diagnose(st, units, target, start, end, adaptive=False)
        except Exception:
            raise gr.Error(f"Run failed: {exc}")
    icons = {"DATA FAULT": "❌", "PERFORMANCE DEVIATION": "🟠", "COMMON-MODE": "🟡", "MODEL DRIFT": "🟣", "TRANSIENT": "⚪"}
    lines = ["### Verdict per unit"]
    for _, r in summary.iterrows():
        v = str(r["Verdict"])
        icon = "✅" if v.startswith("OK") else ("⏸️" if v.startswith("NOT RUNNING") else icons.get(v, "⚪"))
        lines.append(f"- {icon} **{r['Unit']}** ({r['Group']}, {r['Target']}): {v} — measured {r['Mean measured MW']} MW "
                     f"vs expected {r['Mean expected MW']} MW, window MAE {r['Window MAE']} MW "
                     f"(model validation MAE {r['Model val MAE']})")
    tot_m, tot_e = summary["Mean measured MW"].sum(), summary["Mean expected MW"].sum()
    lines.append(f"\n**Selection total (mean over running samples)**: measured {tot_m:.2f} MW · expected {tot_e:.2f} MW · "
                 f"difference {tot_m - tot_e:+.2f} MW")
    if target == "Net MW" and any(unit_kind(u) == "stg" for u in units):
        lines.append("\nSTG has no net channel in the DGR: its gross output is used inside net totals.")
    try:
        if pd.Timestamp(end) <= st.F.index.max():
            lines.append("\nWindows inside the data period are in-sample for the production model (refit on all steady "
                         "samples), so residuals there are optimistic; the held-out error is on tab 8.")
    except Exception:                                              # noqa: BLE001
        pass
    lines.append("\n" + DISCLAIMER)
    return ("\n".join(lines), summary, fig_unit_bars(summary, "Mean output per unit over running samples"),
            fig_group_totals(long, "Totals by NIL and group"),
            fig_unit_runs(long, "Measured vs expected per unit (markers = investigated samples)"), flagged)


# --- tab 4: forecast -----------------------------------------------------------------------------------
def do_forecast(*args, progress=gr.Progress()):
    st = _st()
    units = units_from(args[:N_SEL])
    target, n_prior, horizon, n_samples, availability, use_api, threshold = args[N_SEL:]
    if not units:
        raise gr.Error("Tick at least one unit in the Run panel.")
    w = st.weather or {}
    if use_api and w.get("forecast") is None and not w.get("tried"):
        progress(0.02, desc="Fetching Tarutung weather (Open-Meteo)")
        refresh_weather(st, TARUTUNG["lat"], TARUTUNG["lon"], fetch_archive_too=True)
    fr = run_forecast(st, units, target, int(n_prior or 14), int(horizon), int(n_samples), bool(use_api), availability,
                      progress=progress)
    APP["forecast"] = fr
    hourly = st.resolution == "Hourly"
    thr = float(threshold) if threshold and threshold > 0 else float(np.round(fr.hist["actual"].mean(), 1))
    weekly, prev = probability_tables(fr, thr, hourly)
    when = fr.fidx[0] + pd.Timedelta(days=7)
    res, figp = probability_at(fr, when, thr, hourly)
    notes = ["### Forecast notes"] + [f"- {n}" for n in fr.notes] + \
            [f"- Threshold used: **{thr:.1f} MW** (enter a value to change it)."] + \
            [f"- Weather: {m}" for m in (st.weather or {}).get("messages", [])] + ["", DISCLAIMER]
    pmd = (f"**{res['time']}** — P(total ≥ {thr:.1f} MW) = **{res['P(≥ threshold) %']}%** · "
           f"P10 {res['P10']} · P50 {res['P50']} · P90 {res['P90']} MW")
    return (fig_forecast(fr, hourly, thr), fig_forecast_units(fr, hourly), "\n".join(notes), prev, weekly,
            fig_probability_weeks(weekly, thr), f"{when:%Y-%m-%d %H:%M}", thr, pmd, figp)


def do_prob_at(when, threshold):
    st = _st()
    fr = APP.get("forecast")
    if fr is None:
        raise gr.Error("Run the forecast first.")
    hourly = st.resolution == "Hourly"
    try:
        t = pd.Timestamp(when)
    except Exception:
        raise gr.Error("Enter a date/time as YYYY-MM-DD HH:MM.")
    if t > fr.fidx.max() or t < fr.fidx.min():
        raise gr.Error(f"Pick a time between {fr.fidx.min():%Y-%m-%d %H:%M} and {fr.fidx.max():%Y-%m-%d %H:%M}.")
    thr = float(threshold)
    res, fig = probability_at(fr, t, thr, hourly)
    weekly, prev = probability_tables(fr, thr, hourly)
    md = (f"**{res['time']}** — P(total ≥ {thr:.1f} MW) = **{res['P(≥ threshold) %']}%** · "
          f"P10 {res['P10']} · P50 {res['P50']} · P90 {res['P90']} MW")
    return md, fig, weekly, fig_probability_weeks(weekly, thr), prev, fig_forecast(fr, hourly, thr)


# --- tab 5: ambient --------------------------------------------------------------------------------------
def do_weather(lat, lon, progress=gr.Progress()):
    st = _st()
    progress(0.2, desc="Calling Open-Meteo (forecast + archive)")
    w = refresh_weather(st, float(lat), float(lon), fetch_archive_too=True)
    clim = ambient_climatology(plant_ambient(st), st.resolution).round(2).reset_index()
    return "\n".join(f"- {m}" for m in w["messages"]), fig_weather(st), fig_climatology(st), clim


def do_calculator(*args):
    st = _st()
    units = units_from(args[:N_SEL])
    target, n_prior = args[N_SEL:]
    if not units:
        raise gr.Error("Tick at least one unit in the Run panel.")
    table, sens = calculator_table(st, units, target, int(n_prior or 14))
    s = plant_ambient(st)
    grid = np.round(np.arange(np.floor(s.quantile(0.005)) - 1, np.ceil(s.quantile(0.995)) + 1.01, 0.25), 2)
    return table, sens, fig_sweep(ambient_sweep(st, units, target, int(n_prior or 14), grid), s)


def _forecast_for(st, units, target):
    fr = APP.get("forecast")
    if fr is None or sorted(fr.units) != sorted(units) or fr.target != target:
        fr = run_forecast(st, units, target, 14, 16 if st.resolution == "Hourly" else 49, 20, True, "As at last record")
    return fr


def do_3d(*args, progress=gr.Progress()):
    st = _st()
    units = units_from(args[:N_SEL])
    target, view, start, end = args[N_SEL:]
    if not units:
        raise gr.Error("Tick at least one unit in the Run panel.")
    progress(0.3, desc="Preparing the ambient-driven forecast path")
    fr = _forecast_for(st, units, target)
    return fig_3d(st, units, target, view, fr, start, end), fig_time_power_ambient(st, units, target, fr, start, end)


# --- tab 6: sensitivity ----------------------------------------------------------------------------------
def do_sensitivity(*args):
    st = _st()
    units = units_from(args[:N_SEL])
    target, xname, yname, start, end = args[N_SEL:]
    if not units:
        raise gr.Error("Tick at least one unit in the Run panel.")
    return fig_sensitivity(st, units, target, xname, yname, start, end)


# --- tab 7 / 8: quality and models -------------------------------------------------------------------------
def refresh_quality():
    st = _st()
    roles = st.cmap.frame.set_index("canonical")["role"]
    chans = [c for c in st.F.columns if c in st.mask.columns and roles.get(c, "") in
             ("flow", "pressure", "temperature", "ambient", "power_gross", "power_net")]
    chans = [c for c in chans if not c.startswith(("Production", "Injection", "WJR", "Separator", "Combined"))]
    s, e = _default_window(30)
    return (report_quality(st), st.clean_report.stage_totals, st.clean_report.log, st.state_report.summary,
            st.state_report.segments.head(40), fig_availability(st),
            gr.update(choices=chans, value=chans[0] if chans else None), s, e)


def show_channel(col, s, e):
    st = _st()
    return fig_raw_vs_clean(st, col, s, e) if col else None


def refresh_models():
    st = _st()
    keys = [f"{u} · {t}" for (u, t) in st.models]
    return model_overview(st), group_performance(st), gr.update(choices=keys, value=keys[0] if keys else None)


def show_model(key):
    st = _st()
    if not key:
        return "", pd.DataFrame(), None, None
    u, t = [x.strip() for x in key.split("·")]
    b = st.models[(u, t)]
    vm, tm = b.val_metrics, b.test_metrics
    txt = [f"### {b.unit} · {b.target_name}", f"**Selected:** {b.best_name} — {b.best_reason}",
           f"**Accepted:** {'yes' if b.accepted else 'NO'} · retry {b.attempt} · samples train {b.n_train:,} / "
           f"val {b.n_val:,} / test {b.n_test:,}",
           f"**Validation** MAE {vm['MAE']:.3f} MW · RMSE {vm['RMSE']:.3f} · R² {vm['R2']:.3f} · MAPE {vm['MAPE']:.2f}% · "
           f"P95 |e| {vm['P95AE']:.3f}",
           (f"**Test** MAE {tm.get('MAE', np.nan):.3f} MW · R² {tm.get('R2', np.nan):.3f} · bias {tm.get('Bias', np.nan):+.3f} · "
            f"max |e| {tm.get('MaxAE', np.nan):.3f}") if tm else "**Test**: no steady samples in the test window",
           f"**Prediction band** P10/P90 offset {b.resid_q['q10']:+.3f} / {b.resid_q['q90']:+.3f} MW · "
           f"diagnosis threshold {b.diag_threshold:.3f} MW", "",
           "**Inputs:** " + ", ".join(f"`{f}`" for f in b.features), ""]
    txt += [f"- {n}" for n in b.notes] + [f"- ⚠️ {w}" for w in b.warnings]
    return "\n".join(txt), b.comparison.round(4), fig_model(b), fig_importance(b)


# --- styling ------------------------------------------------------------------------------------------------
CSS = """
.gradio-container {max-width: 1320px !important;}
body, .gradio-container {background: radial-gradient(ellipse at top, #16284a 0%, #0b1426 60%) fixed !important;}
.nil-card {background: rgba(19,32,58,0.92) !important; border: 1px solid #24324f !important; border-radius: 10px !important;
           padding: 10px 14px !important;}
.nil-runrow {align-items: center !important; gap: 6px !important;}
.nil-shrink {flex: 0 0 auto !important; min-width: 40px !important;}
.nil-run {color: #eef1f6; font-size: 15px;}
.nil-head p {margin: 0 !important;}
.nil-btn {flex: 0 0 auto !important; background: #1a2846 !important; color: #eef1f6 !important;
          border: 1px solid #33456b !important; border-radius: 8px !important;}
.nil-btn:hover {background: #24365c !important;}
.nil-hint {color: #9aa3b5; font-size: 12.5px;}
.nil-h {color: #eef1f6; font-weight: 600; margin: 2px 0 6px 0;}
.nil-line {border-top: 1px solid #24324f; padding-top: 4px !important; align-items: center !important;}
.nil-tiles {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 4px;}
.nil-tile {background: rgba(19,32,58,0.92); border: 1px solid #24324f; border-radius: 10px; padding: 14px 16px;}
.nil-tile-t {color: #c9d0dc; font-size: 13px;}
.nil-tile-b {color: #ffffff; font-size: 26px; font-weight: 700; margin: 4px 0;}
.nil-tile-s {color: #9aa3b5; font-size: 12.5px;}
.nil-head {background: rgba(19,32,58,0.92); border: 1px solid #24324f; border-radius: 10px; padding: 12px 16px;}
.gradio-container code {background: #24324f !important; color: #eef1f6 !important; border: none !important;}
.gradio-container button.secondary, .gradio-container button.sm {background: #1a2846 !important; color: #eef1f6 !important;
           border: 1px solid #33456b !important;}
@media (max-width: 900px) {.nil-tiles {grid-template-columns: repeat(2, 1fr);}}
"""


def make_theme():
    t = gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=["Arial", "sans-serif"])
    pal = dict(body_background_fill="#0b1426", body_text_color="#eef1f6", body_text_color_subdued="#9aa3b5",
               background_fill_primary="#13203a", background_fill_secondary="#101b31",
               block_background_fill="#13203a", block_border_color="#24324f", block_label_text_color="#c9d0dc",
               block_title_text_color="#eef1f6", border_color_primary="#24324f",
               input_background_fill="#2b3140", input_border_color="#3a4560",
               button_secondary_background_fill="#1a2846", button_secondary_text_color="#eef1f6",
               button_primary_background_fill="#2f6fd0", button_primary_text_color="#ffffff",
               checkbox_background_color="#2b3140", table_even_background_fill="#13203a",
               table_odd_background_fill="#17264a", color_accent_soft="#1f3460")
    kw = {}
    for k, v in pal.items():
        kw[k] = v
        kw[f"{k}_dark"] = v
    try:
        t = t.set(**kw)
    except Exception:                                              # noqa: BLE001 — older Gradio: set what exists
        for k, v in kw.items():
            try:
                t = t.set(**{k: v})
            except Exception:                                      # noqa: BLE001
                pass
    return t


# --- assembly -----------------------------------------------------------------------------------------------
def build_ui(default_path: Optional[str] = None):
    import inspect
    blocks_kw = {"title": "NIL Geothermal — Generation, Diagnosis & Forecast"}
    if "css" in inspect.signature(gr.Blocks).parameters:          # Gradio < 6 takes css / theme here
        blocks_kw.update(css=CSS, theme=make_theme())
    with gr.Blocks(**blocks_kw) as demo:
        gr.Markdown("# NIL Geothermal — Generation Calculator, Diagnosis, Forecast & Ambient\n"
                    "DGR workbook · STG / OEC bottoming / OEC brine · NIL-1 and NIL-2 · decision support, not control.")

        with gr.Tab("1 · Build"):
            with gr.Row():
                f_in = gr.File(label="DGR workbook (.xlsx)", file_types=[".xlsx", ".xlsm"], type="filepath",
                               value=default_path if (default_path and os.path.exists(default_path)) else None)
                with gr.Column():
                    rd_res = gr.Radio(["Hourly", "Daily"], value="Hourly", label="Resolution",
                                      info="Hourly = DGR_Hourly (2024→, resolves the diurnal ambient effect); "
                                           "Daily = DGR_Daily (2017→)")
                    cb_fast = gr.Checkbox(False, label="Fast mode (smaller model zoo)")
                    btn_build = gr.Button("Read, clean and train", variant="primary")
            md_ds = gr.Markdown("Upload the workbook and press the button.")
            md_missing = gr.Markdown()
            md_tlog = gr.Markdown()
            with gr.Accordion("Column mapping — raw column → reconstructed name → meaning", open=False):
                df_map = gr.Dataframe(interactive=False, wrap=True, max_height=420)
            with gr.Accordion("Columns excluded to prevent target leakage", open=False):
                df_leak = gr.Dataframe(interactive=False, wrap=True, max_height=420)

        with gr.Tab("2 · Calculator"):
            md_head = gr.Markdown(elem_classes="nil-head")
            with gr.Row(elem_classes="nil-card", equal_height=True):
                c_amb = gr.Number(22.0, label="Ambient (°C)", min_width=110, scale=0)
                btn_reset = gr.Button(f"Reset to the last {CALC_BASELINE_DAYS} days", elem_classes="nil-btn", scale=0)
                c_match = gr.Checkbox(False, label=f"Match current output (each unit corrected by its last {MATCH_DAYS} full days)")
            c_sel, c_inp, c_btns = run_panel(with_inputs=True)
            html_tiles = gr.HTML()
            md_cnotes = gr.Markdown()
            plot_calc = gr.Plot()
            df_calc_u = gr.Dataframe(interactive=False, wrap=True, label="Per-unit result")

        with gr.Tab("3 · Run & diagnosis"):
            gr.Markdown("Expected power from the measured inputs for every ticked unit over a window. Deviations are "
                        "investigated and labelled **data fault**, **common-mode**, **model drift** or **performance deviation**.")
            r_sel, _, _ = run_panel()
            with gr.Row():
                r_target = gr.Radio(["Gross MW", "Net MW"], value="Gross MW", label="Target")
                r_s = gr.Textbox(label="From (YYYY-MM-DD)")
                r_e = gr.Textbox(label="To (YYYY-MM-DD, inclusive)")
                r_adapt = gr.Checkbox(True, label="Re-check persistent deviations for model drift")
            btn_run = gr.Button("Run expected power + diagnosis", variant="primary")
            md_run = gr.Markdown()
            df_run = gr.Dataframe(interactive=False, wrap=True, label="Per-unit summary")
            with gr.Row():
                plot_bars = gr.Plot()
                plot_tot = gr.Plot()
            plot_units = gr.Plot()
            df_flag = gr.Dataframe(interactive=False, wrap=True, label="Investigated samples (first 800)", max_height=420)

        with gr.Tab("4 · Forecast & probability"):
            f_sel, _, _ = run_panel()
            with gr.Row():
                f_target = gr.Radio(["Gross MW", "Net MW"], value="Gross MW", label="Target")
                f_prior = gr.Number(14, label="Days prior to compare (N)", precision=0)
                f_h = gr.Slider(7, 7 * FORECAST_WEEKS, value=7 * FORECAST_WEEKS, step=7, label="Horizon (days)")
                f_s = gr.Slider(50, 400, value=MC_SAMPLES_DEFAULT, step=10, label="Monte-Carlo samples")
            with gr.Row():
                f_av = gr.Radio(["As at last record", "All selected units available",
                                 "Historical trip / outage risk (Markov)"], value="Historical trip / outage risk (Markov)",
                                label="Availability")
                f_api = gr.Checkbox(True, label="Use Tarutung weather API (Open-Meteo) for the first 16 days")
                f_thr = gr.Number(0, label="Probability threshold (MW, 0 = recent mean)")
            btn_fc = gr.Button("Run forecast", variant="primary")
            plot_fc = gr.Plot()
            plot_fcu = gr.Plot()
            md_fc = gr.Markdown()
            gr.Markdown("#### Generation probability — previous N days (empirical) and next 7 weeks (Monte-Carlo)")
            df_prev = gr.Dataframe(interactive=False, label="Previous N days")
            df_week = gr.Dataframe(interactive=False, label="Next weeks")
            plot_week = gr.Plot()
            gr.Markdown("#### Probability at a chosen time (within the horizon)")
            with gr.Row():
                p_when = gr.Textbox(label="Date / time (YYYY-MM-DD HH:MM)")
                p_thr = gr.Number(0, label="Threshold (MW)")
                btn_p = gr.Button("Apply")
            md_p = gr.Markdown()
            plot_p = gr.Plot()

        with gr.Tab("5 · Ambient & weather"):
            with gr.Row():
                w_lat = gr.Number(TARUTUNG["lat"], label="Latitude")
                w_lon = gr.Number(TARUTUNG["lon"], label="Longitude")
                btn_w = gr.Button("Fetch Tarutung weather (forecast + reanalysis)", variant="primary")
            md_w = gr.Markdown()
            plot_w = gr.Plot()
            plot_clim = gr.Plot()
            with gr.Accordion("Typical ambient table (plant sensor)", open=False):
                df_clim = gr.Dataframe(interactive=False, max_height=380)
            gr.Markdown("#### Power against typical ambient")
            a_sel, _, _ = run_panel()
            with gr.Row():
                a_target = gr.Radio(["Gross MW", "Net MW"], value="Gross MW", label="Target")
                a_prior = gr.Number(14, label="Operating point = steady samples of the last N days", precision=0)
                btn_calc = gr.Button("Calculate", variant="primary")
            df_calc = gr.Dataframe(interactive=False, wrap=True, label="Typical-day output by month (units calculated as running)")
            df_sens = gr.Dataframe(interactive=False, wrap=True, label="Ambient sensitivity per unit")
            plot_sweep = gr.Plot()
            gr.Markdown("#### 3-D: ambient temperature, power and time · 2-D: power against time coloured by ambient")
            with gr.Row():
                a_view = gr.Dropdown(["Time × ambient × power (history + forecast)", "Hour of day × ambient × power (history)",
                                      "Surface: date × hour, coloured by ambient (forecast)"],
                                     value="Time × ambient × power (history + forecast)", label="3-D view")
                a_s = gr.Textbox(label="History from (YYYY-MM-DD)")
                a_e = gr.Textbox(label="History to (YYYY-MM-DD)")
                btn_3d = gr.Button("Draw", variant="primary")
            plot_3d = gr.Plot()
            plot_tpa = gr.Plot()

        with gr.Tab("6 · P vs T, ṁ, h"):
            x_sel, _, _ = run_panel(default_units=RUN_GROUPS["NIL-2"])
            with gr.Row():
                x_target = gr.Radio(["Gross MW", "Net MW"], value="Gross MW", label="Target")
                x_var = gr.Dropdown(list(X_VARS), value="Inlet temperature (°C)", label="x variable")
                x_y = gr.Radio(["Power", "Deviation from expected (measured − model)"], value="Power", label="y")
            with gr.Row():
                x_s = gr.Textbox(label="From (YYYY-MM-DD)")
                x_e = gr.Textbox(label="To (YYYY-MM-DD)")
                btn_x = gr.Button("Draw", variant="primary")
            gr.Markdown("STG: inlet T, steam flow, h_g at inlet P, Q = ṁ·h. OEC bottoming: LP-steam (STG exhaust) T and h, "
                        "condensate-proxy flow, Q = ṁ·(h_LP − h_f(T_cond)). OEC brine: brine inlet T, flow, compressed-"
                        "liquid h, Q = ṁ·(h_in − h_out). Enthalpy from IAPWS-IF97.")
            plot_x = gr.Plot()
            df_x = gr.Dataframe(interactive=False, wrap=True)

        with gr.Tab("7 · Data quality"):
            btn_q = gr.Button("Refresh")
            md_q = gr.Markdown()
            with gr.Row():
                df_stage = gr.Dataframe(interactive=False, label="Cells by cleaning stage")
                df_state = gr.Dataframe(interactive=False, label="Operating state by unit (samples)")
            plot_av = gr.Plot()
            gr.Markdown("#### Raw vs cleaned channel (markers show why a value was voided)")
            with gr.Row():
                dd_chan = gr.Dropdown(label="Channel", choices=[])
                tb_cs = gr.Textbox(label="From (YYYY-MM-DD)")
                tb_ce = gr.Textbox(label="To (YYYY-MM-DD)")
                btn_chan = gr.Button("Show")
            plot_chan = gr.Plot()
            with gr.Accordion("Per-column cleaning log", open=False):
                df_clog = gr.Dataframe(interactive=False, wrap=True, max_height=420)
            with gr.Accordion("Longest outage segments (excluded from training)", open=False):
                df_seg = gr.Dataframe(interactive=False)

        with gr.Tab("8 · Models"):
            btn_m = gr.Button("Refresh")
            df_ov = gr.Dataframe(interactive=False, wrap=True, label="All unit models (lowest validation error selected)")
            df_grp = gr.Dataframe(interactive=False, label="Pooled performance by group")
            dd_model = gr.Dropdown(label="Inspect one model", choices=[])
            md_best = gr.Markdown()
            df_cmp = gr.Dataframe(interactive=False, label="Candidate comparison (validation window)")
            plot_diag = gr.Plot()
            plot_imp = gr.Plot()

        # ---------------- wiring
        calc_in = [c_amb, c_match] + c_sel + [c_inp[k] for k in CALC_INPUT_KEYS]
        calc_out = [md_head, html_tiles, md_cnotes, df_calc_u, plot_calc]
        for comp in calc_in:
            comp.input(do_calc, calc_in, calc_out)
        for ev in c_btns.values():                      # toggle first, then recalculate
            ev.then(do_calc, calc_in, calc_out)
        btn_reset.click(do_calc_reset, None, [c_amb] + [c_inp[k] for k in CALC_INPUT_KEYS]).then(do_calc, calc_in, calc_out)

        btn_build.click(do_build, [f_in, rd_res, cb_fast], [md_ds, md_missing, df_map, df_leak, md_tlog]) \
            .then(do_calc_reset, None, [c_amb] + [c_inp[k] for k in CALC_INPUT_KEYS]) \
            .then(do_calc, calc_in, calc_out) \
            .then(lambda: _default_window(7), None, [r_s, r_e]) \
            .then(lambda: _default_window(60), None, [a_s, a_e]) \
            .then(lambda: _default_window(120), None, [x_s, x_e])
        btn_run.click(do_run, r_sel + [r_target, r_s, r_e, r_adapt], [md_run, df_run, plot_bars, plot_tot, plot_units, df_flag])
        btn_fc.click(do_forecast, f_sel + [f_target, f_prior, f_h, f_s, f_av, f_api, f_thr],
                     [plot_fc, plot_fcu, md_fc, df_prev, df_week, plot_week, p_when, p_thr, md_p, plot_p])
        btn_p.click(do_prob_at, [p_when, p_thr], [md_p, plot_p, df_week, plot_week, df_prev, plot_fc])
        btn_w.click(do_weather, [w_lat, w_lon], [md_w, plot_w, plot_clim, df_clim])
        btn_calc.click(do_calculator, a_sel + [a_target, a_prior], [df_calc, df_sens, plot_sweep])
        btn_3d.click(do_3d, a_sel + [a_target, a_view, a_s, a_e], [plot_3d, plot_tpa])
        btn_x.click(do_sensitivity, x_sel + [x_target, x_var, x_y, x_s, x_e], [plot_x, df_x])
        btn_q.click(refresh_quality, None, [md_q, df_stage, df_clog, df_state, df_seg, plot_av, dd_chan, tb_cs, tb_ce])
        btn_chan.click(show_channel, [dd_chan, tb_cs, tb_ce], plot_chan)
        dd_chan.change(show_channel, [dd_chan, tb_cs, tb_ce], plot_chan)
        btn_m.click(refresh_models, None, [df_ov, df_grp, dd_model])
        dd_model.change(show_model, dd_model, [md_best, df_cmp, plot_diag, plot_imp])

        def _boot():
            st = APP.get("state")
            if st is None:
                return ["Upload the workbook and press **Read, clean and train**.", "", pd.DataFrame(), pd.DataFrame(), ""] \
                    + ["", ""] * 3 + [22.0] + [None] * len(CALC_INPUT_KEYS)
            b = calc_baseline(st)
            return list(_tab1(st)) + list(_default_window(7)) + list(_default_window(60)) + list(_default_window(120)) \
                + [b["ambient"]] + [b[k] for k in CALC_INPUT_KEYS]

        demo.load(_boot, None, [md_ds, md_missing, df_map, df_leak, md_tlog, r_s, r_e, a_s, a_e, x_s, x_e, c_amb]
                  + [c_inp[k] for k in CALC_INPUT_KEYS]).then(do_calc, calc_in, calc_out)
    return demo


def launch(demo, **kw):
    """Gradio 6 takes css / theme in launch(); older versions took them in Blocks()."""
    import inspect
    if "css" in inspect.signature(demo.launch).parameters:
        kw.setdefault("css", CSS)
        kw.setdefault("theme", make_theme())
    return demo.launch(**kw)

# %% [markdown]
# ## 24. Upload the workbook and build
# Upload `14_Nil_DGR_Charts_-_202610_SOL.xlsx` (or set `DATA_PATH` to a Drive path). The first read of a
# sheet takes about 30 s; it is cached afterwards. Set `RESOLUTION = "Daily"` for the 2017→ daily sheet.

# %%
RESOLUTION = "Hourly"      # "Hourly" (DGR_Hourly, 2024→) or "Daily" (DGR_Daily, 2017→)
FAST_MODE = False          # True = smaller model zoo, roughly half the training time

DATA_PATH = None
try:
    from google.colab import files
    uploaded = files.upload()
    DATA_PATH = list(uploaded)[0]
except Exception:                                                   # noqa: BLE001
    DATA_PATH = "14_Nil_DGR_Charts_-_202610_SOL.xlsx"              # local / Drive fallback
print("Using:", DATA_PATH)

STATE = build_everything(DATA_PATH, RESOLUTION, fast=FAST_MODE)
set_state(STATE)
print(f"Built in {STATE.build_seconds:.0f} s — {len(STATE.models)} unit models, "
      f"{sum(b.accepted for b in STATE.models.values())} accepted.")

# %% [markdown]
# ## 25. Reports in the notebook (optional)

# %%
from IPython.display import Markdown, display

display(Markdown(report_dataset(STATE)))
display(Markdown(report_quality(STATE)))
display(STATE.clean_report.stage_totals)
display(STATE.state_report.summary)
display(model_overview(STATE))
display(Markdown(APP["backtest"].text if APP.get("backtest") else ""))

# %% [markdown]
# ## 26. Launch the Gradio app
# The app opens with the trained state loaded; tab 1 is only needed to swap in another workbook.
# Tab order: Build · Calculator · Run & diagnosis · Forecast & probability · Ambient & weather ·
# P vs T, ṁ, h · Data quality · Models.

# %%
demo = build_ui(DATA_PATH)
launch(demo, share=True, debug=False)

# %% [markdown]
# ## 27. Scope and limitations
# * **Associations, not causation.** Per-unit regressions on DGR records; the calculator and forecasts are
#   decision support, never control setpoints.
# * **Bottoming-OEC throughput is a proxy** (condensate discharge CW + CCW); no steam-flow element or inlet
#   P/T exists on those units. The calculator splits STG exhaust steam with the measured closure ratio.
# * **Production models are refit on all steady samples** after the honest held-out score. Diagnosis on
#   windows inside the data period is therefore in-sample; the held-out error is on the Models tab and in the
#   calculator header.
# * **STG20 steam rate has risen** from about 11.0 t/h per MW (2024 – early 2025) to 12–14 t/h per MW from
#   April 2026; the diagnosis labels persistent deviations of this kind as model drift or performance deviation.
# * **Weather**: Open-Meteo needs internet access from the runtime. Without it the forecast falls back to the
#   plant's own ambient climatology and says so.
# * **Markov availability** treats stops longer than 30 days as planned outages; units in such an outage at the
#   last record are held at 0 MW.
