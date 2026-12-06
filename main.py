"""Roblox breakout radar — round-2 model.

Reads one snapshot (``*.in`` JSON: {"snapshot_date": ..., "games": [...]})
from $MAKEFUN_INPUT_DIR (default /input) and writes
``{"ranked": [...]}`` + newline to $MAKEFUN_OUTPUT_DIR (default /output),
named after the input file stem.

Model: ridge regression on log1p 30-day visit gain blended 50/50 with a
logistic breakout classifier, both linear on the same 22 series features.
A game is picked when its blended breakout probability P >= 0.18, at most
10 picks, best first. A week gate empties the list on no-breakout weeks
(established-game drift < 0.88 AND whole-platform drift < 1.05).

Stdlib only. Deterministic: no randomness, ties break by game id.
"""

import json
import math
import os

# ---------------------------------------------------------------- constants
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
THRESHOLD = 0.18
BLEND_RIDGE = 0.5
GATE_EST = 0.88
GATE_TOT = 1.05
SERIES_DAYS = 14.0  # nz denominator is always 14, even for 7-day series

# Fitted weights (ridge: 22 coefficients + intercept; logreg: 22 + bias).
RIDGE_W = [
    -0.046271, 0.622807, -0.215707, 0.104495, 0.047716, 0.096137,
    -0.27967, 0.162645, 0.547135, 0.14562, 0.047511, -0.475288,
    0.148115, 0.30628, -0.097257, -0.246921, -0.002775, -0.089758,
    0.476751, -0.436024, -0.909554, -0.007006, 8.00947,
]
LOGREG_W = [
    0.163124, 0.326403, 0.147577, 0.152543, 0.275621, 0.375152,
    -0.162791, 0.284317, 0.288807, -0.07098, 0.036368, 0.073357,
    0.10896, 0.57083, -0.335249, -0.040858, -0.222543, 0.04752,
    0.570514, -0.468834, -0.156714, 0.022196,
]
LOGREG_B = -4.711407
MU = [
    4.712229, 4.727516, 4.624823, 0.016158, 0.052467, 0.636639,
    3.572775, 8.060291, 0.205903, 0.852258, 0.757927, 0.473953,
    0.143656, 0.10546, 0.246261, 0.016032, 0.009606, 0.103145,
    0.004658, 0.0115, 3.450632, 0.043391,
]
SD = [
    1.546112, 1.571009, 1.50224, 0.0722, 0.029847, 0.282311,
    1.581743, 1.31499, 0.183199, 0.287697, 0.206795, 0.528077,
    0.35074, 0.417696, 0.21202, 0.110118, 0.112363, 0.358819,
    0.050121, 0.0375, 1.529871, 0.042145,
]
RIDGE_SIGMA = 0.604931

FEATURE_NAMES = [
    "log_last3", "log_last1", "log_last7", "slope_s", "favr", "sess_cap20",
    "log_days", "log_visits", "maxshare", "nz", "accel", "cv", "young",
    "slope_x_last3_s", "resid", "s2_s", "s2m1_s", "accel_log", "smooth_s",
    "resid_x_slope_s", "headroom", "stay",
]


# ------------------------------------------------------------- numeric utils
def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _pstdev(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / n)


def _ols_slope(xs, ys):
    """Least-squares slope of ys on xs; 0.0 when the fit is degenerate."""
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-9:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _log_fit(dv):
    """Log-linear fit on the nonzero days of a daily-visits series.

    Returns (slope, residual_sd). With fewer than 3 nonzero days there is
    no reliable fit: slope 0.0 and residual 0.5.
    """
    idx = [i for i, v in enumerate(dv) if v > 0]
    if len(idx) < 3:
        return 0.0, 0.5
    xs = [float(i) for i in idx]
    ys = [math.log(dv[i]) for i in idx]
    slope = _ols_slope(xs, ys)
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    if sum((x - mx) ** 2 for x in xs) <= 1e-9:
        return 0.0, 0.5
    inter = my - slope * mx
    resid = _pstdev([y - (inter + slope * x) for x, y in zip(xs, ys)])
    return slope, resid


def _segment_slope(seg):
    """Clipped log-linear slope of one half-series (0.0 if <3 nonzero)."""
    idx = [i for i, v in enumerate(seg) if v > 0]
    if len(idx) < 3:
        return 0.0
    xs = [float(i) for i in idx]
    ys = [math.log(seg[i]) for i in idx]
    return _clip(_ols_slope(xs, ys), -0.2, 0.35)


# ------------------------------------------------------------------ features
def game_features(g):
    """The 22 series features for one game, in FEATURE_NAMES order.

    Every slope estimate is shrunk by the share of days it was fit on
    (a slope from 3 days of history is mostly noise), and session length
    is capped at 20 minutes (very long sessions mark niche/idle games).
    """
    dv = g["daily_visits"]
    n = len(dv)
    visits = g["visits"]
    favr = g["favorites"] / max(1, visits)
    sess = g["avg_session_min"]
    days = g["days_since_release"]

    last1 = dv[-1] if n else 0
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    log_last3 = math.log1p(last3)

    nz = sum(1 for x in dv if x > 0) / SERIES_DAYS
    slope, resid = _log_fit(dv)
    slope_c = _clip(slope, -0.2, 0.35)
    resid_c = min(1.0, resid)

    first_half = dv[:7]
    second_half = dv[7:] if n > 7 else []
    nz1 = sum(1 for x in first_half if x > 0) / 7.0
    nz2 = sum(1 for x in second_half if x > 0) / 7.0 if n > 7 else 0.0
    s1 = _segment_slope(first_half)
    s2 = _segment_slope(second_half) if n > 7 else 0.0

    tail = dv[-7:]
    mean_tail = sum(tail) / len(tail) if tail else 0.0
    cv = _pstdev(tail) / max(1.0, mean_tail) if mean_tail > 0 else 0.0

    ratio = last3 / max(1.0, last7)
    accel = math.log1p(ratio)
    accel_log = _clip(math.log(ratio), -0.7, 1.2) if last3 > 0 else -0.7
    need = BREAKOUT_VISITS - visits
    headroom = math.log1p(need / max(1.0, 30.0 * last3))
    stay = favr * (sess / 20.0)
    shrunk = slope_c * nz  # slope after reliability shrinkage

    return [
        log_last3,
        math.log1p(last1),
        math.log1p(last7),
        shrunk,
        favr,
        min(sess, 20.0) / 20.0,
        math.log(max(1, days)),
        math.log1p(visits),
        max(dv) / max(1, sum(dv)) if dv else 0.0,
        nz,
        accel,
        cv,
        1.0 if days <= 5 else 0.0,
        shrunk * log_last3,
        resid_c,
        s2 * nz2,
        s2 * nz2 - s1 * nz1,
        accel_log,
        shrunk * (1.0 - resid_c),
        resid_c * shrunk,
        headroom,
        stay,
    ]


# ------------------------------------------------------------------- scoring
def _phi(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def breakout_prob(feats, need):
    """Blended P(breakout): 50% ridge-implied, 50% logistic."""
    z = [(feats[i] - MU[i]) / SD[i] for i in range(len(feats))]
    ridge_pred = sum(RIDGE_W[i] * z[i] for i in range(len(feats)))
    ridge_pred += RIDGE_W[-1]
    p_ridge = _phi((ridge_pred - math.log(max(1, need))) / RIDGE_SIGMA)
    z_log = sum(LOGREG_W[i] * z[i] for i in range(len(feats))) + LOGREG_B
    p_log = _sigmoid(z_log)
    return BLEND_RIDGE * p_ridge + (1.0 - BLEND_RIDGE) * p_log


def week_drifts(games):
    """(established drift, whole-platform drift): last-day / first-day totals.

    Established games (already 25k+ visits) reveal the week kind: viral
    weeks drift up, no-breakout weeks drift down. Games with an empty
    series contribute nothing.
    """
    est_first = est_last = tot_first = tot_last = 0
    for g in games:
        dv = g["daily_visits"]
        if not dv:
            continue
        tot_first += dv[0]
        tot_last += dv[-1]
        if g["visits"] >= ELIGIBLE_VISITS:
            est_first += dv[0]
            est_last += dv[-1]
    return est_last / max(1, est_first), tot_last / max(1, tot_first)


def rank_games(games):
    """Picked game ids for one snapshot: best first, at most 10."""
    if not games:
        return []
    est_d, tot_d = week_drifts(games)
    if est_d < GATE_EST and tot_d < GATE_TOT:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = breakout_prob(game_features(g), BREAKOUT_VISITS - g["visits"])
        scored.append((g["id"], p))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, p in scored if p >= THRESHOLD][:10]


# ------------------------------------------------------------------------ io
def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return
    in_path = os.path.join(in_dir, names[0])
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    games = data.get("games", []) if isinstance(data, dict) else data
    ranked = rank_games(games if isinstance(games, list) else [])
    os.makedirs(out_dir, exist_ok=True)
    stem = names[0][:-3]
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
