"""Rank sub-25k Roblox games by their chance of passing 100k visits in 30 days.

Reads the single *.in snapshot from the input dir, writes {"ranked": [...]}
(at most 10 eligible ids, best first) to the output dir.

Model: 20 per-game series features, scored by a 50/50 blend of
(a) ridge regression on log1p(30-day gain) -> P(breakout) via its residual
sigma, and (b) logistic regression on the breakout label. The key signal is
smoothness: genuine growers rise steadily, one-day spikes fizzle.
A week gate outputs an empty list when the whole platform is contracting.
Deterministic; ties broken by game id. Python 3.13 stdlib only.
"""

import glob
import json
import math
import os

# --- Fitted constants (fit on the 12 practice snapshots, 2,325 eligible games) ---
MU = [4.712229, 4.727516, 4.624823, 0.015498, 0.052467, 0.694935, 3.572775,
      8.060291, 0.205903, 0.852258, 0.757927, 0.473953, 0.143656, 0.100328,
      0.246261, 0.015901, 0.008152, 0.103145, 0.003743, 0.011755]
SD = [1.546112, 1.571009, 1.50224, 0.085813, 0.029847, 0.387407, 1.581743,
      1.31499, 0.183199, 0.287697, 0.206795, 0.528077, 0.35074, 0.499909,
      0.21202, 0.115334, 0.107341, 0.358819, 0.06367, 0.039233]
RIDGE_W = [0.600364, 0.68703, 0.091272, 0.221061, 0.049922, 0.078225,
           -0.199971, 0.100591, 0.604863, 0.219864, 0.067124, -0.482231,
           0.08993, 0.057298, -0.194946, -0.184003, -0.193852, 0.078932,
           0.461254, -0.26503]
RIDGE_B = 8.00947
RIDGE_SIGMA = 0.613633
LOG_W = [0.268248, 0.435115, 0.212585, 0.147495, 0.337294, 0.25488,
         -0.116139, 0.217604, 0.320663, 0.163824, 0.155602, 0.090721,
         -0.06311, 0.505727, -0.330569, 0.021404, -0.561888, 0.192104,
         0.457664, -0.420113]
LOG_B = -4.61431
THRESH = 0.18
GATE_EST = 0.88
GATE_TOT = 1.05


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _ols(xs, ys):
    """Least-squares slope of ys on xs; 0.0 when fewer than 3 points."""
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den < 1e-9:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _seg_slope(seg):
    """Log-linear slope inside one 7-day segment (local indices)."""
    idx = [float(i) for i, v in enumerate(seg) if v > 0]
    vals = [math.log(v) for v in seg if v > 0]
    return _ols(idx, vals)


def features(g):
    """20 features, in the order the fitted weights expect."""
    dv = g["daily_visits"]
    last1 = dv[-1]
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    ratio = last3 / max(1.0, last7)

    # Coefficient of variation of the last 7 days (population std).
    cv = 0.0
    if last7 > 0:
        var = sum((x - last7) ** 2 for x in dv[-7:]) / 7.0
        cv = math.sqrt(var) / max(1.0, last7)

    # Log-linear growth slope on nonzero days (raw, then clipped).
    xs = [i for i, x in enumerate(dv) if x > 0]
    ys = [math.log(x) for x in dv if x > 0]
    raw_slope = _ols([float(i) for i in xs], ys)
    slope = _clip(raw_slope, -0.2, 0.35)

    # Residual SD of that fit (0.5 when too few nonzero days).
    if len(xs) >= 3:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        inter = my - raw_slope * mx
        resid = math.sqrt(
            sum((y - (inter + raw_slope * x)) ** 2 for x, y in zip(xs, ys))
            / len(xs))
    else:
        resid = 0.5
    resid_c = min(1.0, resid)

    s1 = _seg_slope(dv[:7])
    s2 = _seg_slope(dv[7:])
    return [
        math.log1p(last3),
        math.log1p(last1),
        math.log1p(last7),
        slope,
        g["favorites"] / max(1, g["visits"]),
        g["avg_session_min"] / 20.0,
        math.log(g["days_since_release"]),
        math.log1p(g["visits"]),
        max(dv) / max(1, sum(dv)),
        len(xs) / 14.0,
        math.log1p(ratio),
        cv,
        1.0 if g["days_since_release"] <= 5 else 0.0,
        slope * math.log1p(last3),
        resid_c,
        _clip(s2, -0.2, 0.35),
        _clip(s2 - s1, -0.3, 0.3),
        _clip(math.log(ratio), -0.7, 1.2),
        slope * (1.0 - resid_c),
        resid_c * slope,
    ]


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(feats, visits):
    """50/50 blend of ridge-implied and logistic breakout probabilities."""
    z = [(x - MU[i]) / SD[i] for i, x in enumerate(feats)]
    pred = sum(zi * wi for zi, wi in zip(z, RIDGE_W)) + RIDGE_B
    need = 100000 - visits
    p_ridge = _norm_cdf((pred - math.log(max(1, need))) / RIDGE_SIGMA)
    lin = sum(zi * wi for zi, wi in zip(z, LOG_W)) + LOG_B
    p_log = 1.0 / (1.0 + math.exp(-lin))
    return 0.5 * p_ridge + 0.5 * p_log


def _drift(games):
    """Last-day total over first-day total (series may be shorter than 14)."""
    first = sum(g["daily_visits"][0] if g["daily_visits"] else 0 for g in games)
    last = sum(g["daily_visits"][-1] if g["daily_visits"] else 0 for g in games)
    return last / max(1, first)


def rank(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g["visits"] < 25000]

    # Week gate: when established games and the whole platform are both
    # contracting, no-breakout weeks dominate — output nothing.
    established = [g for g in games if g["visits"] >= 25000]
    est_drift = _drift(established)
    tot_drift = _drift(games)
    if est_drift < GATE_EST and tot_drift < GATE_TOT:
        return []

    scored = []
    for g in eligible:
        p = breakout_prob(features(g), g["visits"])
        if p >= THRESH:
            scored.append((-p, g["id"]))
    scored.sort()
    return [gid for _, gid in scored[:10]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    inputs = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    if not inputs:
        return
    path = inputs[0]
    case = os.path.splitext(os.path.basename(path))[0]
    with open(path) as f:
        snapshot = json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case + ".out"), "w") as f:
        json.dump({"ranked": rank(snapshot)}, f)


if __name__ == "__main__":
    main()
