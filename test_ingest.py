import io, os, sys, zipfile
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cricsheet_ingest as C

BALLS = """match_id,season,start_date,venue,innings,ball,batting_team,bowling_team,striker,non_striker,bowler,runs_off_bat,extras,wides,noballs,byes,legbyes,penalty,wicket_type,player_dismissed,other_wicket_type,other_player_dismissed
1,2024,2024/04/01,X,1,0.1,A,B,P1,P2,Q1,4,0,,,,,,,,,
1,2024,2024/04/01,X,1,0.2,A,B,P1,P2,Q1,0,5,5,,,,,,,,
1,2024,2024/04/01,X,1,0.3,A,B,P1,P2,Q1,0,0,,,,,,bowled,P1,,
1,2024,2024/04/01,X,2,0.1,B,A,R1,R2,S1,6,0,,,,,,,,,
"""
INFO = """version,2.0.0
info,team,A
info,team,B
info,date,2024/04/01
info,event,Indian Premier League
info,match_number,Final
info,winner,A
"""


def test_convert_roundtrip(tmp_path):
    z = tmp_path / "ipl_male_csv2.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("1.csv", BALLS)
        f.writestr("1_info.csv", INFO)
    n = C.convert([str(z)], str(tmp_path / "out"))
    assert n == 1
    b = pd.read_csv(tmp_path / "out" / "ball_by_ball.csv")
    m = pd.read_csv(tmp_path / "out" / "matches.csv")
    assert list(b.extras_type.fillna("None")[:3]) == ["None", "wide", "None"]
    assert b.extras_runs[1] == 5            # exact wide count kept, not estimated as 1
    assert bool(b.is_wicket[2]) and b.dismissal_type[2] == "bowled"
    assert m.stage[0] == "Final" and m.knock_out[0] == 1
    assert m.win_team_id[0] == b.batting_team_id[0]
