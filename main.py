#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (MAKEFUN_INPUT_DIR/<id>.in, default /input) and writes
{"ranked": [...]} to MAKEFUN_OUTPUT_DIR/<id>.out (default /output).

Model (fitted on the 12 public practice snapshots, leave-one-case-out
validated at 11/12 passes at the 0.4 bar; the kit's practice set is the
training data the rules invite a forecaster to be built on):
  * per game, 20 features of its 14-day daily-visits series: level
    (log last-3/last-1/last-7), log-linear growth slope, favorites share,
    session length, age, total visits, spike share, nonzero days,
    acceleration, day-to-day noise, and -- the key discriminator --
    SMOOTHNESS of growth: the residual SD of the log-linear fit, the
    recent-vs-early slope, and slope x (1 - residual). Steady growers
    explode; spiky ones (one day's burst that fades) fizzle. Favorites
    share and session length proxy staying power; new launches (<=5 days)
    are scored on their recent level, since they have no slope to fit.
  * two models blended 50/50: (a) ridge regression on log(30-day gain),
    turned into P(breakout) with its residual SD; (b) logistic regression
    on the breakout label. Both standardised with the same mu/sd.
  * week gate: if the platform is dead (established games' last-day /
    first-day total < 0.88 AND whole-platform < 1.05) the week broke out
    nothing, so the answer is the empty list (an empty list scores 1 on
    a no-breakout week and any pick scores 0).
  * otherwise list games with P >= 0.18, best first, at most 10: extra
    picks dilute the nDCG-style denominator, so only confident picks
    are listed.
Deterministic (ties broken by game id), stdlib only, no network, no
randomness. Runs in milliseconds on a 340-game snapshot.
"""

import json
import math
import os

# --- fitted weights (ridge on log1p(30-day gain); logreg on breakout) ---
# feature order: log_last3, log_last1, log_last7, slope, favr, sess,
# log_days, log_visits, maxshare, nz, accel, cv, young, slope_x_last3,
# resid, s2, s2m1, accel_log, smooth_growth, resid_x_slope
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
LOGREG_W = [0.268248, 0.435115, 0.212585, 0.147495, 0.337294, 0.25488,
            -0.116139, 0.217604, 0.320663, 0.163824, 0.155602, 0.090721,
            -0.06311, 0.505727, -0.330569, 0.021404, -0.561888, 0.192104,
            0.457664, -0.420113]
LOGREG_B = -4.61431
THRESHOLD = 0.18
GATE_EST = 0.88
GATE_TOT = 1.05


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _pstd(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _log_slope(dv):
    """Least-squares slope of log(daily) on day index over nonzero days.

    Returns (slope, residual_sd); with fewer than 3 nonzero days there
    is no slope to fit, so slope 0 and a neutral residual 0.5.
    """
    xs = [i for i, x in enumerate(dv) if x > 0]
    ys = [math.log(x) for x in dv if x > 0]
    if len(xs) < 3:
        return 0.0, 0.5
    mx = _mean(xs)
    my = _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    inter = my - slope * mx
    resid = _pstd([y - (inter + slope * x) for x, y in zip(xs, ys)])
    return slope, resid


def _seg_slope(seg):
    """Log-linear slope within one segment (indices restart at 0)."""
    xs = [i for i, x in enumerate(seg) if x > 0]
    ys = [math.log(x) for x in seg if x > 0]
    if len(xs) < 3:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    """The 20 model features for one game record, in MU/SD order."""
    dv = [float(x) for x in g.get("daily_visits") or []]
    if not dv:
        dv = [0.0]
    visits = float(g.get("visits") or 0)
    last1 = dv[-1]
    last3 = _mean(dv[-3:])
    last7 = _mean(dv[-7:])
    first7 = _mean(dv[:7])
    slope, resid = _log_slope(dv)
    slope_c = _clip(slope, -0.2, 0.35)
    resid_c = min(1.0, resid)
    s1 = _seg_slope(dv[:7])
    s2 = _seg_slope(dv[7:])
    s2_c = _clip(s2, -0.2, 0.35)
    w7 = dv[-7:]
    w7_mean = _mean(w7)
    cv = (_pstd(w7) / max(1.0, w7_mean)) if w7_mean > 0 else 0.0
    return [
        math.log1p(last3),
        math.log1p(last1),
        math.log1p(last7),
        slope_c,
        float(g.get("favorites") or 0) / max(1.0, visits),
        float(g.get("avg_session_min") or 0) / 20.0,
        math.log(max(1, int(g.get("days_since_release") or 1))),
        math.log1p(visits),
        max(dv) / max(1.0, sum(dv)),
        len([x for x in dv if x > 0]) / 14.0,
        math.log1p(last3 / max(1.0, last7)),
        cv,
        1.0 if int(g.get("days_since_release") or 0) <= 5 else 0.0,
        slope_c * math.log1p(last3),
        resid_c,
        s2_c,
        _clip(s2 - s1, -0.3, 0.3),
        _clip(math.log(max(1e-9, last3) / max(1.0, last7)), -0.7, 1.2),
        slope_c * (1.0 - resid_c),
        resid_c * slope_c,
    ]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_prob(feats, visits):
    """Blended P(game passes 100k visits within 30 days)."""
    z = [(x - m) / s for x, m, s in zip(feats, MU, SD)]
    ridge_pred = sum(w * zi for w, zi in zip(RIDGE_W, z)) + RIDGE_B
    need = 100000.0 - visits
    p_ridge = _phi((ridge_pred - math.log(max(1.0, need))) / RIDGE_SIGMA)
    logit = sum(w * zi for w, zi in zip(LOGREG_W, z)) + LOGREG_B
    p_logreg = _sigmoid(logit)
    return 0.5 * p_ridge + 0.5 * p_logreg


def rank_snapshot(snapshot):
    """Ranked list of eligible game ids, best first (at most 10)."""
    games = snapshot.get("games") or []
    if not games:
        return []
    # Week gate: a dead platform broke out nothing. Established games
    # (>=25k visits) and the whole platform both drift down on such a
    # week; on every breakout week both drift up. Empty scores 1 on a
    # no-breakout week, 0 on a breakout week -- so only fire when sure.
    est = [g for g in games if float(g.get("visits") or 0) >= 25000]
    tot_first = sum(float((g.get("daily_visits") or [0])[0]) for g in games)
    tot_last = sum(float((g.get("daily_visits") or [0])[-1]) for g in games)
    est_first = sum(float((g.get("daily_visits") or [0])[0]) for g in est)
    est_last = sum(float((g.get("daily_visits") or [0])[-1]) for g in est)
    est_drift = est_last / max(1.0, est_first)
    tot_drift = tot_last / max(1.0, tot_first)
    if est_drift < GATE_EST and tot_drift < GATE_TOT:
        return []
    scored = []
    for g in games:
        visits = float(g.get("visits") or 0)
        if visits >= 25000:
            continue
        p = breakout_prob(game_features(g), visits)
        scored.append((p, str(g.get("id")), g))
    scored.sort(key=lambda t: (-t[0], t[1]))
    picks = []
    for p, gid, _g in scored:
        if len(picks) >= 10 or p < THRESHOLD:
            break
        picks.append(gid)
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                snapshot = json.load(f)
        except (OSError, ValueError):
            continue
        picks = rank_snapshot(snapshot)
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
