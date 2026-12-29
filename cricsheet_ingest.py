"""Convert Cricsheet ball-by-ball CSVs into the folder layout superr_pressure_model.py reads.

Cricsheet (https://cricsheet.org/downloads/) publishes free ball-by-ball data for IPL and
men's T20 internationals, updated after matches. This lets you
  * extend the model to matches played after the competition files were cut, and
  * validate on data the model never saw, with exact extras (wides/no-balls/penalties).

Usage
    python cricsheet_ingest.py --zip ipl_male_csv2.zip --zip t20s_male_csv2.zip --out data_cricsheet
    python superr_pressure_model.py --data data_cricsheet --out out_cricsheet --min-lists 2

Assumptions about the Cricsheet "csv2" layout (verify against a file you download):
  <id>.csv        columns include innings, ball (over.ball, 0-indexed overs), batting_team,
                  striker, bowler, runs_off_bat, extras, wides, noballs, byes, legbyes, penalty,
                  wicket_type, player_dismissed
  <id>_info.csv   lines like  info,team,India / info,date,2024/06/29 / info,event,... /
                  info,winner,India / info,outcome,tie / info,match_number,Final
Player and team ids are made from names (stable hashes), so this dataset is SEPARATE from the
competition files: ids do not line up with them. Combine the two only through an explicit
name crosswalk that you have checked by hand.
"""
import argparse
import csv
import hashlib
import io
import os
import re
import zipfile

import pandas as pd

KO_RE = re.compile(r"final|qualifier|eliminator|semi|knockout|play-?off", re.I)


def _hid(name):
    return int(hashlib.md5(str(name).encode("utf-8")).hexdigest()[:8], 16)


def parse_info(text):
    info = {"teams": [], "dates": []}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 3 or row[0] != "info":
            continue
        k, v = row[1], ",".join(row[2:])
        if k == "team":
            info["teams"].append(v)
        elif k == "date":
            info["dates"].append(v)
        elif k not in info:
            info[k] = v
    return info


def convert_match(mid, ball_text, info_text, comp_name):
    info = parse_info(info_text)
    teams = info["teams"]
    if len(teams) != 2 or not info["dates"]:
        return None, None
    b = pd.read_csv(io.StringIO(ball_text))
    over_f = b["ball"].astype(float)
    over0 = over_f.astype(int)
    pos = ((over_f - over0) * 10).round().astype(int)
    for c in ("wides", "noballs", "byes", "legbyes", "penalty", "runs_off_bat"):
        b[c] = pd.to_numeric(b.get(c), errors="coerce").fillna(0)
    etype = pd.Series("None", index=b.index)
    for col, lab in (("byes", "byes"), ("legbyes", "legbyes"), ("penalty", "Penalty"),
                     ("noballs", "Overstep"), ("wides", "wide")):   # later entries win on a tie
        etype = etype.mask(b[col] > 0, lab)
    wk = b["wicket_type"].fillna("").astype(str)
    is_w = wk != ""
    out = pd.DataFrame({
        "match_id": mid,
        "innings": b["innings"].astype(int),
        "overid": over0 + 1,
        "over_ball_num": pos,
        "batting_team_id": b["batting_team"].map(_hid),
        "bowling_team_id": b["batting_team"].map(lambda t: _hid(teams[1] if t == teams[0] else teams[0])),
        "striker_id": b["striker"].map(_hid), "striker_name": b["striker"],
        "bowler_id": b["bowler"].map(_hid), "bowler_name": b["bowler"],
        "runs": b["runs_off_bat"].astype(int),
        "is_wicket": is_w,
        "dismissal_type": wk.where(is_w, None),
        "dismissed_player_id": b["player_dismissed"].map(lambda n: _hid(n) if isinstance(n, str) and n else None),
        "extras_type": etype,
        "extras_runs": b["extras"].astype(float) if "extras" in b else 0.0,
    })
    out["innings_ball_num"] = out.groupby("innings").cumcount() + 1
    date = pd.to_datetime(info["dates"][0].replace("/", "-"))
    stage = info.get("match_number", "") or info.get("stage", "")
    winner = info.get("winner")
    outcome = info.get("outcome", "")
    mrow = dict(
        match_id=mid, match_date=date, comp_id=_hid(comp_name), stage=("Final" if re.search("final$", stage, re.I)
                    and not re.search("semi", stage, re.I) else stage or "League"),
        knock_out=int(bool(KO_RE.search(stage))), win_team_id=_hid(winner) if winner else None,
        result="Tied" if "tie" in outcome.lower() else "Normal",
        home_team_id=_hid(teams[0]), away_team_id=_hid(teams[1]),
        revised_target=1 if "method" in info.get("outcome", "").lower() or info.get("method") else None,
    )
    return out, mrow


def convert(zip_paths, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    balls, matches, comps = [], [], {}
    for zp in zip_paths:
        z = zipfile.ZipFile(zp)
        names = set(z.namelist())
        for n in sorted(names):
            if not n.endswith(".csv") or n.endswith("_info.csv"):
                continue
            stem = n[:-4]
            if stem + "_info.csv" not in names or not stem.isdigit():
                continue
            info_txt = z.read(stem + "_info.csv").decode("utf-8")
            info = parse_info(info_txt)
            event = info.get("event", "")
            if "ipl" in os.path.basename(zp).lower() or "indian premier" in event.lower():
                yr = info["dates"][0][:4] if info["dates"] else "0"
                comp, fmt = "IPL %s" % yr, "T20"
            else:
                comp, fmt = "T20I %s" % (event or "series"), "T20"
            o, m = convert_match(int(stem), z.read(n).decode("utf-8"), info_txt, comp)
            if o is None:
                continue
            balls.append(o); matches.append(m); comps[_hid(comp)] = (comp, fmt)
    pd.concat(balls).to_csv(os.path.join(out_dir, "ball_by_ball.csv"), index=False)
    pd.DataFrame(matches).to_csv(os.path.join(out_dir, "matches.csv"), index=False)
    pd.DataFrame([dict(comp_id=k, comp_name=v[0], match_format=v[1]) for k, v in comps.items()]
                 ).to_csv(os.path.join(out_dir, "competitions.csv"), index=False)
    return len(matches)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", action="append", required=True, help="a Cricsheet csv2 zip; repeat for several")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print("converted %d matches" % convert(a.zip, a.out))
