# SupeRR pressure model

Ranks T20 batters and bowlers on how reliable they are under pressure, from ball-by-ball IPL and T20I data
(SupeRR Selector S2, Round 1). One file, `superr_pressure_model.py`, does everything.

## How it works
1. **Win probability** per ball (gradient boosting, out-of-fold by match, one model per innings).
2. **Leverage** = expected absolute win-probability swing of the next ball. Top 25% = "high pressure".
3. **Six streams** per player, each valued against peers in the same innings/phase/wickets/pressure cell and
   shrunk toward zero by `n/(n+k)`: **Q** quality, **H** high pressure, **S** situational (collapse / expensive-over),
   **D** dot-ball squeeze, **B** big moments (finals, knockouts, series deciders), **I** match impact.
4. **Slice score** (year x IPL/T20I): z-scored streams, weighted by `CFG["weights"]`.
5. **Final score** = 0.5 pooled + 0.3 consistency (yearly top-10 points) + 0.2 peak slice. `--min-lists 2` applies the two-year rule.

All judgement calls (weights, shrinkage, wicket price, tier weights) live in `CFG` at the top of the file.

## Run
```bash
pip install -r requirements.txt
python superr_pressure_model.py --data DATA_DIR --out OUT_DIR --min-lists 2
```
`DATA_DIR` needs `matches.csv`, `competitions.csv` and `ball_by_ball.csv` (or `ball_by_ball-compressed.zip`);
filenames are matched by suffix. Data is not included in this repo.

| Flag | What it adds |
|---|---|
| `--diagnostics` | AUC, Brier, log-loss and calibration of the win-probability model |
| `--bootstrap N` | rank intervals from N match-level bootstrap draws (≈4 s each per side) |
| `--sensitivity` | top-10 survivors when each stream is removed |
| `--backtest` | walk-forward test of the weights plus random search (watch for overfitting) |

## More data: Cricsheet
`cricsheet_ingest.py` converts free [Cricsheet](https://cricsheet.org/downloads/) csv2 zips (IPL, men's T20Is)
into the same layout, with exact extras. Ids there are name hashes, so it is a separate dataset, not a drop-in
extension of the competition files. Check Cricsheet's licence and credit them. The converter was tested on a small
synthetic file in the documented layout, not on a real download: run it on one real zip and inspect `matches.csv` first.

## Tests
`pytest -q` (synthetic data, no downloads). CI runs the same on every push.

## Caveats
Wicket price, opposition tiers and extras are reconstructed or estimated; small-sample bowlers can rank high
(raise `shrink`); the first-innings win-probability model is weak (AUC ≈ 0.67); intervals are a lower bound on uncertainty.
Keep editorial changes out of the model: record them separately as labelled judgement calls.
