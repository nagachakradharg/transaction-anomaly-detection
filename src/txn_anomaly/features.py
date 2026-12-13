"""Feature engineering. Every feature uses only the current and earlier transactions.

Three feature groups, so their value can be measured separately (ablation):
  base        raw Vesta columns plus time-of-day and normalized D columns
  behavioral  per-customer velocity, frequency and spending features
  aggregates  customer-level history of Vesta's columns, 30-day volume per card, region, email
  graph       30-day degrees in customer / device / card graphs (shared devices, card reuse)
"""
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

DAY = 86400
WINDOWS = {"1h": 3600, "24h": DAY, "7d": 7 * DAY}


def _key_codes(*cols: pd.Series) -> np.ndarray:
    """One integer code per distinct combination of the given columns (NaN is its own value)."""
    frame = pd.concat([c.astype(str) for c in cols], axis=1)
    return pd.factorize(pd.MultiIndex.from_frame(frame))[0]


def add_base(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    t = out["TransactionDT"]
    out["day"] = (t // DAY).astype(np.int32)
    out["hour"] = ((t // 3600) % 24).astype(np.int8)
    out["weekday"] = (out["day"] % 7).astype(np.int8)
    out["amt_log"] = np.log1p(out["TransactionAmt"]).astype(np.float32)
    out["amt_cents"] = (out["TransactionAmt"] % 1).astype(np.float32)
    # D columns count days since some past event, so day minus D is a stable date for that event.
    for i in range(1, 16):
        c = f"D{i}"
        if c in out and i not in (8, 9):
            out[f"{c}_start"] = (out["day"] - out[c]).astype(np.float32)
    return out


def customer_id(df: pd.DataFrame) -> pd.Series:
    """Proxy customer: card1 + billing address + account start day (day minus D1).

    Vesta does not ship a customer id. This combination is the usual proxy for this dataset.
    """
    start = (df["TransactionDT"] // DAY - df["D1"]).astype("float64")
    return pd.Series(_key_codes(df["card1"], df["addr1"], start), index=df.index, name="uid")


def _window_stats(group: np.ndarray, t: np.ndarray, amt: np.ndarray, window: int):
    """Count and amount sum of the group's transactions in (t - window, t], current one included.

    Rows must be sorted by (group, t). Vectorized with one searchsorted call.
    """
    span = int(t.max() - t.min()) + window + 1
    key = group.astype(np.int64) * span + (t - t.min()).astype(np.int64)
    left = np.searchsorted(key, key - window, side="right")
    idx = np.arange(len(key))
    csum = np.concatenate([[0.0], np.cumsum(amt, dtype=np.float64)])
    return (idx - left + 1).astype(np.float32), (csum[idx + 1] - csum[left]).astype(np.float32)


def add_behavioral(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["uid"] = customer_id(out)
    order = np.lexsort((out["TransactionDT"].to_numpy(), out["uid"].to_numpy()))
    s = out.iloc[order]
    g, t, amt = s["uid"].to_numpy(), s["TransactionDT"].to_numpy(), s["TransactionAmt"].to_numpy(np.float64)

    feats = {}
    for name, w in WINDOWS.items():
        feats[f"uid_count_{name}"], feats[f"uid_amt_sum_{name}"] = _window_stats(g, t, amt, w)

    grp = s.groupby("uid", sort=False)["TransactionAmt"]
    n_prior = grp.cumcount().to_numpy()
    prior_sum = grp.cumsum().to_numpy() - amt
    prior_sq = (s["TransactionAmt"].astype(np.float64) ** 2).groupby(s["uid"], sort=False).cumsum().to_numpy() - amt**2
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n_prior > 0, prior_sum / n_prior, np.nan)
        var = np.where(n_prior > 1, prior_sq / n_prior - mean**2, np.nan)
        std = np.sqrt(np.clip(var, 0, None))
        feats["uid_n_prior"] = n_prior.astype(np.float32)
        feats["uid_amt_mean_prior"] = mean.astype(np.float32)
        feats["uid_amt_ratio"] = (amt / mean).astype(np.float32)
        feats["uid_amt_z"] = np.where(std > 0, (amt - mean) / std, np.nan).astype(np.float32)
    prev_t = s.groupby("uid", sort=False)["TransactionDT"].shift(1).to_numpy()
    feats["uid_secs_since_prev"] = (t - prev_t).astype(np.float32)

    # First time this customer is seen with this product, email domain or device.
    for col, name in [("ProductCD", "product"), ("P_emaildomain", "email"), ("DeviceInfo", "device")]:
        feats[f"uid_new_{name}"] = (~s.duplicated(["uid", col])).to_numpy(np.float32)
        feats[f"uid_new_{name}"][n_prior == 0] = np.nan  # undefined for a customer's first transaction

    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    for k, v in feats.items():
        out[k] = v[back]
    return out


def _distinct_in_window(df: pd.DataFrame, node: str, neighbor: str, window: int = 30 * DAY) -> np.ndarray:
    """Distinct neighbors of each node over the trailing window (a time-windowed graph degree).

    Streams through time-sorted rows once, keeping per-node neighbor counts for the window.
    A windowed degree stays comparable over time, unlike an all-time running count.
    """
    nodes = pd.factorize(df[node].astype(str).where(df[node].notna()))[0]
    nbrs = pd.factorize(df[neighbor].astype(str).where(df[neighbor].notna()))[0]
    t = df["TransactionDT"].to_numpy()
    out = np.full(len(t), np.nan, dtype=np.float32)
    events, counts = deque(), defaultdict(Counter)
    for i in range(len(t)):
        while events and events[0][0] <= t[i] - window:
            _, n, b = events.popleft()
            c = counts[n]
            c[b] -= 1
            if not c[b]:
                del c[b]
        n, b = nodes[i], nbrs[i]
        if n < 0:
            continue
        if b >= 0:
            counts[n][b] += 1
            events.append((t[i], n, b))
        out[i] = len(counts[n])
    return out


def add_graph(df: pd.DataFrame) -> pd.DataFrame:
    """Degrees in bipartite graphs linking customers, cards, devices and email domains (30 days).

    A device fingerprint (device, OS, browser, screen) shared by many customers or cards, or a
    customer hopping across devices and email domains, is a common fraud-ring signal.
    """
    assert df["TransactionDT"].is_monotonic_increasing
    out = df.copy()
    fp_cols = ["DeviceInfo", "id_30", "id_31", "id_33"]
    has_fp = out[fp_cols].notna().any(axis=1)
    out["device_fp"] = pd.Series(_key_codes(*(out[c] for c in fp_cols)), index=out.index).where(has_fp)
    out["fp_uids_30d"] = _distinct_in_window(out, "device_fp", "uid")
    out["fp_cards_30d"] = _distinct_in_window(out, "device_fp", "card1")
    out["uid_fps_30d"] = _distinct_in_window(out, "uid", "device_fp")
    out["uid_emails_30d"] = _distinct_in_window(out, "uid", "P_emaildomain")
    out["card1_uids_30d"] = _distinct_in_window(out, "card1", "uid")
    return out.drop(columns=["device_fp"])


AGG_NUMERIC = ["C1", "C5", "C6", "C9", "C11", "C13", "C14", "D2", "D10", "D15", "dist1",
               "V127", "V258", "V294", "V307", "V310", "V317"]
COUNT_30D = {"card1": "card1_count_30d", "addr1": "addr1_count_30d", "P_emaildomain": "email_count_30d"}


def _rolling_by(key: pd.Series, t: np.ndarray, amt: np.ndarray, window: int) -> np.ndarray:
    """Trailing-window transaction count per key value, returned in the original row order."""
    codes = pd.factorize(key.astype(str).where(key.notna()))[0]
    order = np.lexsort((t, codes))
    count, _ = _window_stats(codes[order], t[order], amt[order], window)
    out = np.empty(len(order), dtype=np.float32)
    out[order] = count
    out[codes < 0] = np.nan
    return out


def add_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Customer-level history of Vesta's own columns, from earlier transactions only.

    For each column: the customer's past mean, and how far the current value sits from it.
    Plus 30-day transaction volume for the card group, billing region and email domain
    (a frequency encoding that does not drift upward over time).
    """
    out = df.copy()
    order = np.lexsort((out["TransactionDT"].to_numpy(), out["uid"].to_numpy()))
    s = out.iloc[order]
    g = s["uid"]
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    for c in AGG_NUMERIC:
        v = s[c].astype(np.float64)
        seen = v.notna()
        n_prior = seen.astype(np.int64).groupby(g, sort=False).cumsum() - seen
        sum_prior = v.fillna(0).groupby(g, sort=False).cumsum() - v.fillna(0)
        mean = (sum_prior / n_prior.where(n_prior > 0)).to_numpy()
        out[f"uid_{c}_mean_prior"] = mean[back].astype(np.float32)
        out[f"{c}_minus_uid_mean"] = (v.to_numpy() - mean)[back].astype(np.float32)
    t, amt = out["TransactionDT"].to_numpy(), out["TransactionAmt"].to_numpy(np.float64)
    for col, name in COUNT_30D.items():
        out[name] = _rolling_by(out[col], t, amt, 30 * DAY)
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    return add_graph(add_aggregates(add_behavioral(add_base(df))))


BEHAVIORAL = [
    *(f"uid_count_{w}" for w in WINDOWS), *(f"uid_amt_sum_{w}" for w in WINDOWS),
    "uid_n_prior", "uid_amt_mean_prior", "uid_amt_ratio", "uid_amt_z", "uid_secs_since_prev",
    "uid_new_product", "uid_new_email", "uid_new_device",
]
GRAPH = ["fp_uids_30d", "fp_cards_30d", "uid_fps_30d", "uid_emails_30d", "card1_uids_30d"]
AGG = ([f"uid_{c}_mean_prior" for c in AGG_NUMERIC] + [f"{c}_minus_uid_mean" for c in AGG_NUMERIC]
       + list(COUNT_30D.values()))
DROP = {"TransactionID", "isFraud", "TransactionDT", "day", "uid"}


def base_columns(df: pd.DataFrame) -> list[str]:
    extra = set(BEHAVIORAL) | set(GRAPH) | set(AGG) | DROP
    return [c for c in df.columns if c not in extra]


# Compact numeric view for the anomaly detectors, limited to inputs that stay comparable over
# time (no calendar-date columns). Trees get every column.
UNSUP_NUMERIC = (
    ["amt_log", "amt_cents", "hour", "dist1", "D1", "D4", "D10", "D15"]
    + [f"C{i}" for i in range(1, 15)]
    + BEHAVIORAL + GRAPH
)
