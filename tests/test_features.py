import numpy as np
import pandas as pd
import pytest

from txn_anomaly import features as F


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 400
    t = np.sort(rng.integers(86400, 86400 * 20, n))
    df = pd.DataFrame({
        "TransactionID": np.arange(n), "isFraud": rng.integers(0, 2, n), "TransactionDT": t,
        "TransactionAmt": rng.gamma(2, 50, n).astype(np.float32),
        "ProductCD": pd.Categorical(rng.choice(list("WCHRS"), n)),
        "card1": rng.integers(1000, 1010, n), "addr1": rng.choice([100.0, 200.0, np.nan], n),
        "P_emaildomain": pd.Categorical(rng.choice(["gmail.com", "yahoo.com", None], n)),
        "DeviceInfo": pd.Categorical(rng.choice(["iOS", "Windows", None], n)),
        "id_30": pd.Categorical(rng.choice(["a", None], n)), "id_31": pd.Categorical(rng.choice(["b", None], n)),
        "id_33": pd.Categorical(rng.choice(["c", None], n)),
    })
    df["D1"] = (t // 86400 - rng.integers(0, 3, n)).astype(np.float32) - 1  # a few accounts
    df["D1"] = (t // 86400) - (df["D1"] // 5 * 5)
    for c in F.AGG_NUMERIC:
        df[c] = np.where(rng.random(n) < 0.2, np.nan, rng.gamma(1, 3, n)).astype(np.float32)
    return df


def test_no_future_leakage(toy):
    """Features of a transaction must not change when later transactions are removed."""
    full = F.build(toy)
    cut = len(toy) // 2
    part = F.build(toy.iloc[:cut].copy())
    cols = F.BEHAVIORAL + F.GRAPH + F.AGG
    pd.testing.assert_frame_equal(full[cols].iloc[:cut], part[cols], check_dtype=False)


def test_labels_unused(toy):
    flipped = toy.assign(isFraud=1 - toy["isFraud"])
    cols = F.BEHAVIORAL + F.GRAPH + F.AGG
    pd.testing.assert_frame_equal(F.build(toy)[cols], F.build(flipped)[cols])


def test_window_counts_match_brute_force(toy):
    out = F.build(toy)
    for i in range(0, len(out), 37):
        r = out.iloc[i]
        same = out[(out.uid == r.uid) & (out.TransactionDT <= r.TransactionDT) & (out.TransactionDT > r.TransactionDT - 86400)]
        assert r.uid_count_24h == len(same)
        assert r.uid_amt_sum_24h == pytest.approx(same.TransactionAmt.sum(), rel=1e-4)


def test_uid_mean_prior_matches_brute_force(toy):
    out = F.build(toy)
    for i in range(0, len(out), 41):
        r = out.iloc[i]
        past = out[(out.uid == r.uid) & (out.index < out.index[i])]["C13"].dropna()
        expect = past.mean() if len(past) else np.nan
        got = r.uid_C13_mean_prior
        assert (np.isnan(expect) and np.isnan(got)) or got == pytest.approx(expect, rel=1e-4)
