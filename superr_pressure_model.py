#!/usr/bin/env python3
"""
SupeRR Selector S2 - pressure-and-quality player ranking model
================================================================

Ranks T20I and IPL batters and bowlers (2022-2026) on overall quality plus six
kinds of pressure, year by year, then combines the years into one final list.

Pipeline
--------
 1. load()          read the five CSVs and the ball-by-ball file
 2. prepare()       clean the balls, add phase, wickets down, run values
 3. win_prob()      out-of-fold win-probability model (per innings) and
                    leverage index (LI) -> flags the top 25% pressure balls
 4. tiers()         match tiers (final / knockout / decider) and opposition
                    strength tiers (Elo terciles)
 5. side_frame()    per side (bat / bowl): value per ball, pressure flags
 6. streams()       six streams: Q H S D B I (quality, high pressure,
                    situational, dot-ball squeeze, big moments, match impact)
 7. rate()          shrink -> z-score within a slice -> weighted slice score
 8. final_rank()    pooled score + consistency + peak -> final list

Usage
-----
    python superr_pressure_model.py --data DATA_DIR --out OUT_DIR
    python superr_pressure_model.py --data DATA_DIR --out OUT_DIR --min-lists 2
    python superr_pressure_model.py --data DATA_DIR --out OUT_DIR --backtest

DATA_DIR must contain (any file-name prefix is fine): matches.csv,
competitions.csv, ball_by_ball.csv (or the zip containing it).

Requires: python 3.9+, numpy, pandas, scikit-learn.

Honest notes on this version
----------------------------
* It is a clean rebuild of the method written up in the report. The wicket
  price, the win-probability features and the opposition tiers are
  reconstructions, so the numbers will be close to the report's but not
  identical.
* The ball file's extras columns are codes, not run counts, so extras are
  estimated (1 run per wide / no-ball / bye / leg-bye, 5 per penalty).
* The weights are a judgement. Use --backtest to test them out of sample
  instead of trusting them.
"""
import argparse
import glob
import io
import os
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

# --------------------------------------------------------------------------- #
# Configuration: every judgement call lives here
# --------------------------------------------------------------------------- #
CFG = dict(
    # stream weights in the slice score (sum to 1)
    weights=dict(Q=0.25, H=0.20, S=0.15, D=0.10, B=0.15, I=0.15),
    # shrinkage constants k in n / (n + k)   (balls for Q H S D B, matches for I)
    shrink=dict(Q=250, H=150, S=150, D=150, B=150, I=8),
    # eligibility: (min balls, min matches)
    elig_slice=dict(IPL=(120, 6), T20I=(60, 4)),
    elig_pooled=(300, 25),
    # final blend: pooled score, consistency points, best single slice
    final_blend=(0.5, 0.3, 0.2),
    # opposition weights for strong / middle / weak opposition
    opp_weight=(1.0, 0.8, 0.6),
    # match tiers
    tier_weight={"Final": 1.0, "Knockout": 1.0, "Series decider": 0.6},
    # match-impact clipping (win-probability units) and tier boost
    wpa_clip=(-0.30, 0.60),
    tier_boost=0.6,
    # leverage: share of balls flagged as high pressure, first-innings weight
    hp_quantile=0.75,
    hp_weight_inn1=0.5,
    # wicket price in runs: wp_hi at ball 1 falling to wp_lo at ball 120
    wicket_price=(8.9, 5.0),
    # Elo
    elo_k=20,
    seed=7,
)
STREAMS = "QHSDBI"
EXTRA_RUNS = {"wide": 1, "Overstep": 1, "other": 1, "legbyes": 1, "byes": 1, "Penalty": 5}
NOT_BOWLER_WICKET = ("run out", "retired", "obstruct", "timed")


# --------------------------------------------------------------------------- #
# 1. Load
# --------------------------------------------------------------------------- #
def _find(data_dir, suffix):
    hits = glob.glob(os.path.join(data_dir, "*" + suffix))
    if not hits:
        raise FileNotFoundError("no file ending %s in %s" % (suffix, data_dir))
    return hits[0]


def load(data_dir):
    matches = pd.read_csv(_find(data_dir, "matches.csv"), parse_dates=["match_date"])
    comps = pd.read_csv(_find(data_dir, "competitions.csv"))
    try:
        balls = pd.read_csv(_find(data_dir, "ball_by_ball.csv"))
    except FileNotFoundError:
        z = zipfile.ZipFile(_find(data_dir, "ball_by_ball-compressed.zip"))
        balls = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
    return balls, matches, comps


# --------------------------------------------------------------------------- #
# 2. Prepare balls
# --------------------------------------------------------------------------- #
def prepare(balls, matches, comps):
    m = matches.merge(comps[["comp_id", "comp_name", "match_format"]], on="comp_id", how="left")
    m["ipl"] = m.comp_name.str.startswith("IPL")
    # usable matches: a winner, no revised (rain) target, both innings present
    ok = m.win_team_id.notna() & m.revised_target.isna()
    m = m[ok]
    d = balls[balls.innings.isin([1, 2]) & balls.match_id.isin(m.match_id)].copy()
    d = d.sort_values(["match_id", "innings", "innings_ball_num"]).reset_index(drop=True)
    d = d.merge(m[["match_id", "match_date", "comp_id", "comp_name", "ipl", "stage", "knock_out",
                   "win_team_id", "result", "home_team_id", "away_team_id"]], on="match_id")
    d["year"] = d.match_date.dt.year
    d["grp"] = np.where(d.ipl, "IPL", "T20I")

    et = d.extras_type.fillna("none")
    # exact extras if the dataset provides them (e.g. Cricsheet ingest), otherwise estimate from the type code
    d["extra"] = d["extras_runs"].fillna(0) if "extras_runs" in d.columns else et.map(EXTRA_RUNS).fillna(0)
    d["eruns"] = d.runs + d.extra                      # runs charged to the bowler
    d["legal"] = ~et.isin(["wide", "Overstep"])         # counts as a ball in the over
    d["faced"] = et != "wide"                           # batter faced it
    dt = d.dismissal_type.fillna("").str.lower()
    d["bat_out"] = d.is_wicket & (d.dismissed_player_id == d.striker_id)
    d["bowl_wkt"] = d.is_wicket & ~dt.str.contains("|".join(NOT_BOWLER_WICKET))

    g = d.groupby(["match_id", "innings"])
    d["ball_no"] = g.legal.cumsum()                    # legal balls bowled, after this delivery
    d["wk_after"] = g.is_wicket.cumsum()
    d["wk_b"] = d.wk_after - d.is_wicket.astype(int)    # wickets down before the ball
    d["runs_after"] = g.eruns.cumsum()
    d["ph"] = np.select([d.overid <= 6, d.overid <= 15], [0, 1], 2)  # 0 PP, 1 middle, 2 death
    hi, lo = CFG["wicket_price"]
    d["price"] = hi - (hi - lo) * (d.ball_no.clip(0, 120) / 120.0)
    t1 = d[d.innings == 1].groupby("match_id").eruns.sum().rename("t1")
    d = d.join(t1, on="match_id")
    return d, m


# --------------------------------------------------------------------------- #
# 3. Win probability and leverage
# --------------------------------------------------------------------------- #
def _features(inn, ball, wk, runs, t1):
    ball = np.asarray(ball, float); wk = np.asarray(wk, float); runs = np.asarray(runs, float)
    left = np.clip(120 - ball, 0, 120)
    if inn == 1:
        return np.c_[ball, wk, runs, runs / np.maximum(ball, 1) * 6]
    need = (t1 + 1) - runs
    rrr = need / np.maximum(left, 1) * 6
    return np.c_[ball, wk, runs, need, left, rrr, runs / np.maximum(ball, 1) * 6]


def win_prob(d):
    """Out-of-fold win probability for the batting side, plus leverage index.

    Adds: wp (before the ball), wp_n (after), dwp, li, hp.
    """
    d["wp"] = np.nan; d["wp_n"] = np.nan; d["li"] = np.nan
    bat_wins = (d.batting_team_id == d.win_team_id).astype(int).values
    tied = d.result.fillna("").str.contains("Tied|Tie", case=False).values
    # empirical ball-outcome probabilities by innings and phase: 0 1 2 3 4 6 W
    outs = np.array([0, 1, 2, 3, 4, 6, -1])
    code = np.where(d.is_wicket, 6, d.eruns.clip(0, 6).map({0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 3, 6: 5}).fillna(0)).astype(int)
    d["_code"] = code
    pt = d.groupby(["innings", "ph"])._code.apply(lambda s: np.bincount(s, minlength=7) / len(s))
    for inn in (1, 2):
        idx = d.index[d.innings == inn]
        x = d.loc[idx]
        before_ball = x.ball_no.values - x.legal.astype(int).values
        before_wk = x.wk_b.values
        before_runs = x.runs_after.values - x.eruns.values
        t1 = x.t1.values
        Xb = _features(inn, before_ball, before_wk, before_runs, t1)
        Xa = _features(inn, x.ball_no.values, x.wk_after.values, x.runs_after.values, t1)
        y = bat_wins[idx]
        grp = x.match_id.values
        wpb = np.zeros(len(x)); wpa = np.zeros(len(x)); li = np.zeros(len(x))
        probs = np.vstack([pt[(inn, p)] for p in x.ph.values])
        for tr, te in GroupKFold(5).split(Xb, y, grp):
            mdl = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=5,
                                                 random_state=CFG["seed"])
            mdl.fit(np.vstack([Xb[tr], Xa[tr]]), np.r_[y[tr], y[tr]])
            wpb[te] = mdl.predict_proba(Xb[te])[:, 1]
            wpa[te] = mdl.predict_proba(Xa[te])[:, 1]
            sw = np.zeros(len(te))
            for k, r in enumerate([0, 1, 2, 3, 4, 6, None]):
                wk_h = before_wk[te] + (1 if r is None else 0)
                ru_h = before_runs[te] + (0 if r is None else r)
                Xh = _features(inn, before_ball[te] + 1, wk_h, ru_h, t1[te])
                sw += probs[te, k] * np.abs(mdl.predict_proba(Xh)[:, 1] - wpb[te])
            li[te] = sw
        d.loc[idx, "wp"] = wpb; d.loc[idx, "wp_n"] = wpa; d.loc[idx, "li"] = li
    # terminal ball of the chase: use the real result, not the estimate
    last2 = d.groupby("match_id").tail(1)
    last2 = last2[last2.innings == 2]
    term = np.where(tied[last2.index], 0.5, bat_wins[last2.index])
    d.loc[last2.index, "wp_n"] = term
    d["dwp"] = d.wp_n - d.wp                                   # batting side's win-probability change
    q = d.groupby(["innings", "ph"]).li.transform(lambda s: s.quantile(CFG["hp_quantile"]))
    d["hp"] = d.li >= q
    d["pw"] = np.where(d.innings == 2, 1.0, CFG["hp_weight_inn1"])
    return d.drop(columns="_code")


# --------------------------------------------------------------------------- #
# 4. Match tiers and opposition strength
# --------------------------------------------------------------------------- #
def tiers(d, m):
    t = pd.Series("League", index=m.match_id)
    mm = m.set_index("match_id")
    ko = mm.stage.isin(["Qualifier", "Eliminator", "Semi Final"]) | (mm.knock_out == 1)
    t[ko.index[ko]] = "Knockout"
    t[mm.index[mm.stage == "Final"]] = "Final"
    # series deciders: two-team series of 3+ matches, last match with the series level
    for cid, g in mm[mm.index.isin(t.index)].groupby("comp_id"):
        teams = set(g.home_team_id) | set(g.away_team_id)
        if len(teams) != 2 or len(g) < 3:
            continue
        g = g.sort_values(["match_date"])
        wins = g.win_team_id.iloc[:-1].value_counts()
        a, b = sorted(teams)
        if wins.get(a, 0) == wins.get(b, 0) and t[g.index[-1]] == "League":
            t[g.index[-1]] = "Series decider"
    d["tier"] = d.match_id.map(t)
    d["bw"] = d.tier.map(CFG["tier_weight"]).fillna(0.0)
    med = d[d.legal].groupby("innings").li.median()
    d["bigball"] = (d.bw > 0) & (d.hp | (d.li >= d.innings.map(med)))

    # opposition strength: Elo within each pool (IPL franchises / national teams), terciles
    mm = m.sort_values("match_date")
    elo = {}
    for r in mm.itertuples():
        a, b = r.home_team_id, r.away_team_id
        ra, rb = elo.get(a, 1500.0), elo.get(b, 1500.0)
        ea = 1 / (1 + 10 ** ((rb - ra) / 400))
        sa = 1.0 if r.win_team_id == a else 0.0
        elo[a] = ra + CFG["elo_k"] * (sa - ea); elo[b] = rb + CFG["elo_k"] * ((1 - sa) - (1 - ea))
    pool = d.groupby("batting_team_id").ipl.max().to_dict()
    ratings = pd.Series(elo)
    w = {}
    for is_ipl in (True, False):
        ids = [k for k in ratings.index if pool.get(k) == is_ipl]
        if not ids:
            continue
        r = ratings[ids]
        hi_, lo_ = r.quantile(2 / 3), r.quantile(1 / 3)
        for k, v in r.items():
            w[k] = CFG["opp_weight"][0] if v >= hi_ else CFG["opp_weight"][1] if v >= lo_ else CFG["opp_weight"][2]
    d["opp_w_bat"] = d.bowling_team_id.map(w).fillna(CFG["opp_weight"][1])   # batter faces this opposition
    d["opp_w_bowl"] = d.batting_team_id.map(w).fillna(CFG["opp_weight"][1])
    return d


# --------------------------------------------------------------------------- #
# 5. Per-side frames: value per ball and pressure flags
# --------------------------------------------------------------------------- #
def add_flags(d):
    g = d.groupby(["match_id", "innings"])
    d["_w"] = d.is_wicket.astype(int)
    r18 = g._w.transform(lambda s: s.shift(1).rolling(18, min_periods=1).sum())
    r6 = g._w.transform(lambda s: s.shift(1).rolling(6, min_periods=1).sum())
    # batter situational pressure: 3 wickets in last 18 balls, or 2 in last 6,
    # or 2+ down in the first six overs
    d["collapse"] = (((r18 >= 3) | (r6 >= 2)) & (d.ball_no > 6)) | ((d.ph == 0) & (d.wk_b >= 2) & (d.ball_no > 6))
    # bowler situational pressure: previous over >=14, previous two >=24, or own last over >=12
    ov = d.groupby(["match_id", "innings", "overid"]).eruns.sum().reset_index(name="oruns")
    ov["p1"] = ov.groupby(["match_id", "innings"]).oruns.shift(1).fillna(0)
    ov["p2"] = ov.groupby(["match_id", "innings"]).oruns.shift(2).fillna(0)
    ob = d.groupby(["match_id", "innings", "overid", "bowler_id"]).eruns.sum().reset_index(name="bo")
    ob["own_prev"] = ob.groupby(["match_id", "innings", "bowler_id"]).bo.shift(1).fillna(0)
    d = d.merge(ov[["match_id", "innings", "overid", "p1", "p2"]], on=["match_id", "innings", "overid"], how="left")
    d = d.merge(ob[["match_id", "innings", "overid", "bowler_id", "own_prev"]],
                on=["match_id", "innings", "overid", "bowler_id"], how="left")
    d["expensive"] = (d.p1 >= 14) | ((d.p1 + d.p2) >= 24) | (d.own_prev >= 12)
    # dot-ball squeeze: batter - previous 3 balls of the innings were dots;
    #                   bowler - own previous 2 balls in the over were dots
    d["_d"] = (d.eruns == 0).astype(int)
    g2 = d.groupby(["match_id", "innings"])._d
    d["sqz_bat"] = g2.shift(1).eq(1) & g2.shift(2).eq(1) & g2.shift(3).eq(1) & (d.ball_no > 3)
    g3 = d.groupby(["match_id", "innings", "overid", "bowler_id"])._d
    d["sqz_bowl"] = g3.shift(1).eq(1) & g3.shift(2).eq(1)
    return d.drop(columns="_w")


def side_frame(d, side):
    """One row per ball for the batter (side='bat') or bowler (side='bowl')."""
    cell = ["innings", "ph", "wk7", "hp"]
    x = d.copy()
    x["wk7"] = x.wk_b.clip(upper=7)
    if side == "bat":
        x = x[x.faced].copy()
        x["pid"] = x.striker_id
        x["rv"] = x.runs - x.price * x.bat_out                 # runs the batter produced, wickets priced
        x["flag"] = x.collapse; x["sq"] = x.sqz_bat; x["wt"] = x.opp_w_bat
        x["wpa"] = x.dwp
    else:
        x["pid"] = x.bowler_id
        x["rv"] = -(x.eruns - x.price * x.bowl_wkt)             # bowler: runs saved, wickets credited
        x["flag"] = x.expensive; x["sq"] = x.sqz_bowl; x["wt"] = x.opp_w_bowl
        x["wpa"] = -x.dwp
    x["v"] = x.rv - x.groupby(cell).rv.transform("mean")       # value against peers in the same state
    x["vf"] = x.v - x.loc[x.flag, "v"].mean()                  # situational value, centred
    x["vq"] = x.v - x.loc[x.sq, "v"].mean()                    # squeeze value, centred
    return x


# --------------------------------------------------------------------------- #
# 6. Streams
# --------------------------------------------------------------------------- #
def streams(x, keys):
    k = keys + ["pid"]
    out = pd.DataFrame(index=x.groupby(k).size().index)
    out["n"] = x.groupby(k).size()
    out["mt"] = x.groupby(k).match_id.nunique()

    def wmean(sub, col, w):
        num = (sub[col] * sub[w]).groupby([sub[c] for c in k]).sum()
        den = sub[w].groupby([sub[c] for c in k]).sum()
        return num / den, den

    out["Q"], out["nQ"] = [s * (100 if i == 0 else 1) for i, s in enumerate(wmean(x.assign(w=x.wt), "v", "w"))]
    h = x[x.hp]
    out["H"], out["nH"] = [s * (100 if i == 0 else 1) for i, s in enumerate(wmean(h.assign(w=h.wt * h.pw), "v", "w"))]
    s_ = x[x.flag]
    out["S"], out["nS"] = [s * (100 if i == 0 else 1) for i, s in enumerate(wmean(s_.assign(w=s_.wt), "vf", "w"))]
    q = x[x.sq]
    out["D"], out["nD"] = [s * (100 if i == 0 else 1) for i, s in enumerate(wmean(q.assign(w=q.wt), "vq", "w"))]
    b = x[x.bigball]
    out["B"], out["nB"] = [s * (100 if i == 0 else 1) for i, s in enumerate(wmean(b.assign(w=b.wt * b.bw), "v", "w"))]
    # match impact: win probability added per match, clipped, tier-boosted
    pm = x.groupby(k + ["match_id"]).agg(wpa=("wpa", "sum"), tier=("bw", "first")).reset_index()
    pm["tw"] = 1 + CFG["tier_boost"] * pm.tier
    lo, hi = CFG["wpa_clip"]
    pm["cw"] = pm.wpa.clip(lo, hi) * pm.tw
    out["I"] = pm.groupby(k).cw.sum() / pm.groupby(k).tw.sum() * 100
    out["nI"] = pm.groupby(k).tw.sum()
    out["sigp"] = pm[pm.wpa >= .20].groupby(k).size()
    out["sign"] = pm[pm.wpa <= -.20].groupby(k).size()
    out = out.fillna({"sigp": 0, "sign": 0})
    for c in STREAMS:                                        # shrink toward average
        n = out["n" + c].fillna(0)
        out[c + "s"] = out[c].fillna(0) * n / (n + CFG["shrink"][c])
    return out.reset_index()


# --------------------------------------------------------------------------- #
# 7. Slice scores
# --------------------------------------------------------------------------- #
def score(df, min_balls, min_matches, weights=None):
    w = weights or CFG["weights"]
    el = df[(df.n >= min_balls) & (df.mt >= min_matches)].copy()
    for c in STREAMS:
        el["z" + c] = (el[c + "s"] - el[c + "s"].median()) / el[c + "s"].std()
    el["score"] = sum(w[c] * el["z" + c] for c in STREAMS)
    return el


def rate(x, weights=None):
    """Slice table (year x competition) and pooled table for one side."""
    per = streams(x, ["year", "grp"])
    slices = []
    for (yr, gp), g in per.groupby(["year", "grp"]):
        mb, mm_ = CFG["elig_slice"][gp]
        el = score(g, mb, mm_, weights)
        if len(el) < 10:
            continue
        el["rank"] = el.score.rank(ascending=False, method="first")
        el["year"], el["grp"] = yr, gp
        slices.append(el)
    slices = pd.concat(slices)
    slices["pts"] = np.where(slices["rank"] <= 10, 11 - slices["rank"], 0)
    pooled = score(streams(x.assign(all="ALL"), ["all"]), *CFG["elig_pooled"], weights)
    return slices, pooled


# --------------------------------------------------------------------------- #
# 8. Final rank
# --------------------------------------------------------------------------- #
def final_rank(slices, pooled, names, min_lists=1):
    agg = slices.groupby("pid").agg(pts=("pts", "sum"), lists=("pts", lambda s: (s > 0).sum()),
                                    peak=("score", "max"))
    fin = pooled.set_index("pid").join(agg).fillna({"pts": 0, "lists": 0, "peak": 0})
    z = lambda s: (s - s.mean()) / s.std()
    a, b, c = CFG["final_blend"]
    fin["final"] = a * z(fin.score) + b * z(fin.pts) + c * z(fin.peak)
    fin["name"] = names.reindex(fin.index).values
    fin["model_rank"] = fin.final.rank(ascending=False, method="first").astype(int)
    fin = fin.sort_values("final", ascending=False)
    fin["eligible_for_top10"] = fin.lists >= min_lists
    fin["final_rank"] = np.nan
    fin.loc[fin.eligible_for_top10, "final_rank"] = np.arange(1, fin.eligible_for_top10.sum() + 1)
    return fin


# --------------------------------------------------------------------------- #
# 9. Backtest and tuning (how the model is improved without guesswork)
# --------------------------------------------------------------------------- #
def backtest(slices, weights, target="H", first_test_year=2024):
    """Do scores built from earlier years predict next year's pressure value?

    For each test year Y: score every player on slices before Y (ball-weighted
    mean of the z-streams, combined with `weights`), then rank-correlate that
    with the same player's z-score on `target` in year Y.
    Returns the mean Spearman correlation across test years.
    """
    res = []
    for y in range(first_test_year, int(slices.year.max()) + 1):
        past = slices[slices.year < y]
        test = slices[slices.year == y]
        if past.empty or test.empty:
            continue
        w = past.n
        agg = pd.DataFrame({c: (past["z" + c] * w).groupby(past.pid).sum() / w.groupby(past.pid).sum()
                            for c in STREAMS})
        pred = sum(weights[c] * agg[c] for c in STREAMS)
        t = test.groupby("pid")["z" + target].mean()
        j = pd.concat([pred.rename("p"), t.rename("t")], axis=1).dropna()
        if len(j) >= 20:
            res.append(j.p.rank().corr(j.t.rank()))
    return float(np.mean(res)) if res else float("nan")


def tune_weights(slices, target="H", trials=300, seed=0):
    """Random search over stream weights, scored by backtest. Beware overfitting:
    re-test the winner on a year the search never saw (--first-test-year)."""
    rng = np.random.default_rng(seed)
    best, best_w = -9, None
    for _ in range(trials):
        w = dict(zip(STREAMS, rng.dirichlet(np.ones(6))))
        s = backtest(slices, w, target)
        if s > best:
            best, best_w = s, w
    return best_w, best



# --------------------------------------------------------------------------- #
# 10. Diagnostics: is the win-probability model any good?
# --------------------------------------------------------------------------- #
def wp_diagnostics(d, bins=10):
    """Out-of-fold quality of the win-probability model, per innings.

    Returns (summary, calibration). A well-calibrated model has mean predicted
    probability close to the observed win rate in every bin. Everything else in
    the pipeline sits on top of this model, so check it after any change.
    """
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    y_all = (d.batting_team_id == d.win_team_id).astype(int)
    rows, cal = [], []
    for inn in (1, 2):
        m = d.innings == inn
        p = d.loc[m, "wp"].clip(1e-4, 1 - 1e-4)
        y = y_all[m]
        rows.append(dict(innings=inn, balls=int(m.sum()), auc=roc_auc_score(y, p),
                         brier=brier_score_loss(y, p), logloss=log_loss(y, p)))
        b = pd.qcut(p, bins, duplicates="drop")
        c = pd.DataFrame({"pred": p, "won": y}).groupby(b, observed=True).agg(pred=("pred", "mean"),
                                                                              won=("won", "mean"),
                                                                              n=("won", "size"))
        c["innings"] = inn
        cal.append(c.reset_index(drop=True))
    return pd.DataFrame(rows), pd.concat(cal)


# --------------------------------------------------------------------------- #
# 11. Uncertainty: how stable is each rank if the matches had gone differently?
# --------------------------------------------------------------------------- #
def rank_uncertainty(d, side, names, n_boot=100, min_lists=1, seed=0, top=15):
    """Bootstrap over MATCHES (not balls): resample matches with replacement,
    recompute streams, slice scores and the final rank, and record each player's rank.

    The win-probability model is not refitted per draw (that would be slow and
    its out-of-fold predictions already carry that noise), so the intervals are
    a lower bound on the true uncertainty. Players whose intervals overlap
    should be treated as tied.
    Returns one row per player with median rank, 5th and 95th percentile rank
    and the share of draws in which they finish top 10.
    """
    rng = np.random.default_rng(seed)
    mids = d.match_id.unique()
    pos = {m: ix for m, ix in d.groupby("match_id").indices.items()}
    ranks = {}
    for b in range(n_boot):
        draw = rng.choice(mids, size=len(mids), replace=True)
        parts = []
        for j, m in enumerate(draw):
            part = d.iloc[pos[m]]
            parts.append(part.assign(match_id=j))      # fresh id so copies count as separate matches
        db = pd.concat(parts, ignore_index=True)
        x = side_frame(db, side)
        try:
            slices, pooled = rate(x)
            fin = final_rank(slices, pooled, names, min_lists)
        except Exception:
            continue
        r = fin.final.rank(ascending=False, method="first")
        for pid, v in r.items():
            ranks.setdefault(pid, []).append(v)
    out = []
    for pid, v in ranks.items():
        v = np.array(v)
        out.append(dict(pid=pid, name=names.get(pid), draws=len(v), median_rank=np.median(v),
                        p05=np.percentile(v, 5), p95=np.percentile(v, 95),
                        top10_share=float((v <= 10).sum()) / n_boot))
    res = pd.DataFrame(out).sort_values(["median_rank"]).reset_index(drop=True)
    return res.head(top) if top else res


def leave_one_stream_out(x, base_fin_ranks, names, k=10):
    """Sensitivity: drop each stream in turn (weight 0, others re-normalised) and report how many
    of the base top-k survive. A stream whose removal reshuffles most of the list is driving the result."""
    out = {}
    base_top = set(base_fin_ranks.head(k).index)
    for c in STREAMS:
        w = {s: (0.0 if s == c else CFG["weights"][s]) for s in STREAMS}
        tot = sum(w.values())
        w = {s: v / tot for s, v in w.items()}
        slices, pooled = rate(x, w)
        fin = final_rank(slices, pooled, names)
        out[c] = len(base_top & set(fin.head(k).index))
    return pd.Series(out, name="top%d_survivors_without_stream" % k)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(data_dir, out_dir, min_lists=1, do_backtest=False, n_boot=0, diagnostics=False, sensitivity=False):
    os.makedirs(out_dir, exist_ok=True)
    balls, matches, comps = load(data_dir)
    d, m = prepare(balls, matches, comps)
    print("balls %d, matches %d" % (len(d), d.match_id.nunique()))
    d = win_prob(d)
    if diagnostics:
        summ, cal = wp_diagnostics(d)
        print("\n=== win-probability model (out-of-fold) ===")
        print(summ.round(3).to_string(index=False))
        summ.to_csv(os.path.join(out_dir, "wp_summary.csv"), index=False)
        cal.to_csv(os.path.join(out_dir, "wp_calibration.csv"), index=False)
    d = tiers(d, m)
    d = add_flags(d)
    bn = d.drop_duplicates("striker_id", keep="last").set_index("striker_id").striker_name
    wn = d.drop_duplicates("bowler_id", keep="last").set_index("bowler_id").bowler_name
    results = {}
    for side, names in (("bat", bn), ("bowl", wn)):
        x = side_frame(d, side)
        slices, pooled = rate(x)
        fin = final_rank(slices, pooled, names, min_lists)
        slices["name"] = names.reindex(slices.pid).values
        slices.to_csv(os.path.join(out_dir, "%s_slices.csv" % side), index=False)
        fin.reset_index().to_csv(os.path.join(out_dir, "%s_final.csv" % side), index=False)
        results[side] = (slices, fin)
        print("\n=== top 15 %s (model rank, eligible-only final rank) ===" % side)
        cols = ["name", "final", "model_rank", "final_rank", "lists", "n"] + ["z" + c for c in STREAMS]
        print(fin.head(15)[cols].round(2).to_string(index=False))
        if n_boot:
            u = rank_uncertainty(d, side, names, n_boot, min_lists)
            u.to_csv(os.path.join(out_dir, "%s_rank_uncertainty.csv" % side), index=False)
            print("\n--- %s rank uncertainty (%d bootstrap draws over matches) ---" % (side, n_boot))
            print(u.round(2).to_string(index=False))
        if sensitivity:
            print("\n--- %s: top-10 survivors when each stream is removed ---" % side)
            print(leave_one_stream_out(x, fin[fin.eligible_for_top10], names).to_string())
        if do_backtest:
            base = backtest(slices, CFG["weights"])
            w, s = tune_weights(slices)
            print("%s backtest: current weights %.3f | best random-search weights %.3f %s"
                  % (side, base, s, {k: round(v, 2) for k, v in w.items()}))
    return d, results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-lists", type=int, default=1,
                    help="minimum yearly top-10 lists to be eligible for the final top 10 (the report used 2)")
    ap.add_argument("--backtest", action="store_true", help="walk-forward backtest and weight search")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="N", help="N match-level bootstrap draws for rank intervals")
    ap.add_argument("--diagnostics", action="store_true", help="AUC / Brier / calibration of the win-probability model")
    ap.add_argument("--sensitivity", action="store_true", help="drop each stream in turn and see who survives")
    a = ap.parse_args()
    run(a.data, a.out, a.min_lists, a.backtest, a.bootstrap, a.diagnostics, a.sensitivity)
