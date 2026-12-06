"""Roblox Radar — breakout forecaster (round-2 model).

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
$MAKEFUN_INPUT_DIR (default /input), scores every game with visits
< 25000, and writes {"ranked": [...]} (at most 10 ids, likeliest
first) to $MAKEFUN_OUTPUT_DIR (default /output).

Model: ridge on log1p 30-day gain + logistic regression on the
breakout label, blended 50/50, threshold P >= 0.18, with a week gate
that returns an empty list on no-breakout weeks. 22 features:
slopes shrunk by their nonzero-day share (a slope fit on 3 days is
mostly noise), session length capped at 20 minutes (inverted-U
breakout rate), plus headroom (distance to the 100k target at the
current run-rate) and stay (favorites-share x session interaction).

Stdlib only. Deterministic: no randomness, ties break by game id.
"""

import json
import math
import os
import sys
from math import erf, sqrt

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
THRESHOLD = 0.18
BLEND_RIDGE = 0.5
GATE_EST = 0.88
GATE_TOT = 1.05
MAX_PICKS = 10
NZ_DENOM = 14.0
HALF_DENOM = 7.0
SESSION_CAP = 20.0


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _pstdev(xs):
    n = len(xs)
    if n == 0:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / n)


def _log_slope(seg):
    """Log-linear slope of a daily-visits segment on its nonzero days.

    0.0 when fewer than 3 days are nonzero (no reliable fit).
    """
    xs = [i for i, v in enumerate(seg) if v > 0]
    if len(xs) < 3:
        return 0.0
    ys = [math.log(seg[i]) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-9:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _log_slope_resid(dv):
    """(slope, residual SD) of the log-linear fit on nonzero days.

    Residual is 0.5 when fewer than 3 days are nonzero (no fit at all).
    """
    xs = [i for i, v in enumerate(dv) if v > 0]
    if len(xs) < 3:
        return 0.0, 0.5
    ys = [math.log(dv[i]) for i in xs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-9:
        return 0.0, 0.5
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    inter = my - slope * mx
    resid = _pstdev([y - (inter + slope * x) for x, y in zip(xs, ys)])
    return slope, resid


def game_features(g):
    """The 22 series features for one game, in FEATURES order."""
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
    log_last1 = math.log1p(last1)
    log_last7 = math.log1p(last7)

    nz_count = sum(1 for x in dv if x > 0)
    nz = nz_count / NZ_DENOM
    slope, resid = _log_slope_resid(dv)
    slope_c = _clip(slope, -0.2, 0.35)
    resid_c = min(1.0, resid)

    first_half = dv[:7]
    second_half = dv[7:] if n > 7 else []
    nz1 = sum(1 for x in first_half if x > 0) / HALF_DENOM
    nz2 = sum(1 for x in second_half if x > 0) / HALF_DENOM if n > 7 else 0.0
    s1_c = _clip(_log_slope(first_half), -0.2, 0.35)
    s2_c = _clip(_log_slope(second_half), -0.2, 0.35) if n > 7 else 0.0

    w7 = dv[-7:]
    mean7 = sum(w7) / len(w7) if w7 else 0.0
    cv = _pstdev(w7) / max(1.0, mean7) if mean7 > 0 else 0.0

    accel = math.log1p(last3 / max(1.0, last7))
    accel_log = _clip(math.log(last3 / max(1.0, last7)), -0.7, 1.2)
    need = BREAKOUT_VISITS - visits
    headroom = math.log1p(need / max(1.0, 30.0 * last3))
    stay = favr * (sess / 20.0)

    return [
        log_last3,
        log_last1,
        log_last7,
        slope_c * nz,
        favr,
        min(sess, SESSION_CAP) / SESSION_CAP,
        math.log(max(1, days)),
        math.log1p(visits),
        max(dv) / max(1, sum(dv)) if dv else 0.0,
        nz,
        accel,
        cv,
        1.0 if days <= 5 else 0.0,
        slope_c * nz * log_last3,
        resid_c,
        s2_c * nz2,
        s2_c * nz2 - s1_c * nz1,
        accel_log,
        slope_c * nz * (1.0 - resid_c),
        resid_c * slope_c * nz,
        headroom,
        stay,
    ]


def week_drifts(games):
    """(established drift, whole-platform drift): last-day / first-day.

    Established games are the ones already at 25,000+ visits; their
    drift reveals the week kind (viral weeks drift up, no-breakout
    weeks drift down). Games with no daily series contribute nothing.
    """
    if not games:
        return 0.0, 0.0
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


# Fitted constants (round-2 fit: ridge l2=10 on log1p 30-day gain,
# logreg l2=10, 400 iters; 2,325 eligible games, 68 positives).
# Feature order: log_last3, log_last1, log_last7, slope_s, favr,
# sess_cap20, log_days, log_visits, maxshare, nz, accel, cv, young,
# slope_x_last3_s, resid, s2_s, s2m1_s, accel_log, smooth_s,
# resid_x_slope_s, headroom, stay.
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
RIDGE_W = [
    -0.046271, 0.622807, -0.215707, 0.104495, 0.047716, 0.096137,
    -0.27967, 0.162645, 0.547135, 0.14562, 0.047511, -0.475288,
    0.148115, 0.30628, -0.097257, -0.246921, -0.002775, -0.089758,
    0.476751, -0.436024, -0.909554, -0.007006,
]
RIDGE_INTERCEPT = 8.00947
RIDGE_SIGMA = 0.604931
LOGREG_W = [
    0.163124, 0.326403, 0.147577, 0.152543, 0.275621, 0.375152,
    -0.162791, 0.284317, 0.288807, -0.07098, 0.036368, 0.073357,
    0.10896, 0.57083, -0.335249, -0.040858, -0.222543, 0.04752,
    0.570514, -0.468834, -0.156714, 0.022196,
]
LOGREG_B = -4.711407


def blended_p(feats, need):
    """Blended P(breakout) for one game.

    Ridge predicts log1p 30-day gain; P_ridge = Phi((pred - log need)
    / sigma). Logreg predicts the breakout label directly. Blend 50/50.
    """
    z = [(feats[i] - MU[i]) / SD[i] for i in range(len(feats))]
    pred = sum(RIDGE_W[i] * z[i] for i in range(len(feats)))
    pred += RIDGE_INTERCEPT
    pr = 0.5 * (1 + erf((pred - math.log(max(1, need))) / RIDGE_SIGMA / sqrt(2)))
    zl = sum(LOGREG_W[i] * z[i] for i in range(len(feats))) + LOGREG_B
    # Clamp the logit so exp() cannot overflow on extreme inputs;
    # the sigmoid is already saturated well inside this range.
    zl = _clip(zl, -500.0, 500.0)
    pl = 1 / (1 + math.exp(-zl))
    return BLEND_RIDGE * pr + (1 - BLEND_RIDGE) * pl


def rank_games(games):
    """Rank eligible games of one snapshot; returns the picked id list.

    Applies the week gate (empty list on no-breakout weeks) and the
    P >= threshold rule, best first, at most 10 picks, ties by id.
    """
    est_d, tot_d = week_drifts(games)
    if est_d < GATE_EST and tot_d < GATE_TOT:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = blended_p(game_features(g), BREAKOUT_VISITS - g["visits"])
        scored.append((g["id"], p))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, p in scored if p >= THRESHOLD][:MAX_PICKS]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        return 0
    in_name = ins[0]
    case_id = in_name[:-3]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap.get("games", []) if isinstance(snap, dict) else []
    ranked = rank_games(games)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
