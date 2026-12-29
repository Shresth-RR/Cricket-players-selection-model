"""Tiny synthetic T20 dataset in the competition-file schema, for tests (no real data needed)."""
import numpy as np
import pandas as pd


def make(n_matches=60, seed=1):
    rng = np.random.default_rng(seed)
    rows, mrows = [], []
    teams = list(range(1, 9))
    for mid in range(1, n_matches + 1):
        a, b = rng.choice(teams, 2, replace=False)
        year = 2022 + mid % 4
        scores = {}
        for inn, (bat, bowl) in enumerate(((a, b), (b, a)), 1):
            ball = 0
            runs = 0
            wk = 0
            n = 0
            while n < 120 and wk < 10:
                if inn == 2 and runs > scores[1]:
                    break
                r = int(rng.choice([0, 1, 2, 3, 4, 6, -1], p=[.33, .33, .08, .01, .12, .07, .06]))
                ball += 1
                n += 1
                w = r == -1
                rr = 0 if w else r
                runs += rr
                wk += w
                rows.append(dict(match_id=mid, innings=inn, overid=(n - 1) // 6 + 1, over_ball_num=(n - 1) % 6 + 1,
                                 innings_ball_num=ball, batting_team_id=bat, bowling_team_id=bowl,
                                 striker_id=100 + bat * 10 + int(rng.integers(0, 6)), striker_name="bat",
                                 bowler_id=200 + bowl * 10 + int(rng.integers(0, 5)), bowler_name="bowl",
                                 runs=rr, is_wicket=w, dismissal_type="bowled" if w else None,
                                 dismissed_player_id=100 + bat * 10 if w else None,
                                 extras_type="None", extras1_runs=0))
            scores[inn] = runs
        win = a if scores[1] > scores[2] else b
        mrows.append(dict(match_id=mid, match_date=pd.Timestamp("%d-04-%02d" % (year, 1 + mid % 28)), comp_id=year,
                          stage="League", knock_out=0, win_team_id=win, result="Normal",
                          home_team_id=a, away_team_id=b, revised_target=None))
    comps = pd.DataFrame([dict(comp_id=y, comp_name="IPL %d" % y, match_format="T20") for y in range(2022, 2026)])
    return pd.DataFrame(rows), pd.DataFrame(mrows), comps
