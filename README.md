# xSO_Model

An educational pipeline for a StatsBomb event-based shot xG baseline and a
separate Metrica tracking-based counterfactual shot-opportunity prototype.
Counterfactual xG estimates the scoring probability under the assumption that a
player shoots immediately; it does not establish that shooting was the best
decision.

## Setup (Windows)

From this folder, create and populate the environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Activation is optional. Running commands through `.venv\Scripts\python.exe`
avoids PowerShell execution-policy issues with `Activate.ps1`.

## Run the pipeline

StatsBomb event data is configured for the FIFA World Cup 2022, Premier League
2015/16, and La Liga 2015/16. Metrica Sample Games 1–3 are also downloaded when
missing:

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py
```

The pipeline downloads the configured StatsBomb Open Data selections and
Metrica Sample Games 1–3,
extracts events, builds separate shot and non-shot datasets, engineers tracking
features, trains logistic-regression and XGBoost models, writes validation
reports, scores opportunities, and generates rankings and shot maps. Sample
Game 3 uses Metrica's FIFA/EPTS JSON, XML, and tracking-text format.

To re-run processing without downloading:

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py --skip-download
```

For a genuinely held-out Metrica fixture test, select one match and train the
evaluation models on the other configured matches only:

```powershell
.\.venv\Scripts\python.exe scripts\06_train_model.py --test-match Sample_Game_3
```

This writes shot predictions and match-specific opportunity rankings. The
evaluation match is excluded from training; the small anonymized sample still
does not support production-level conclusions.

StatsBomb training now evaluates both match-held-out performance and
leave-one-competition-season-out performance. The latter trains on two
configured competition-seasons and tests on the third; per-selection results
are written to `outputs/reports/validation_seasons.csv`. StatsBomb's supplied
xG is included as a benchmark, not used as the model's goal/no-goal target.

To run individual stages, invoke the numbered scripts in order. Change source
selection and modelling options in `config/settings.json`. The StatsBomb downloader reads all configured competition-season pairs from
`config/settings.json`. It preserves existing downloaded matches and skips
event files already on disk, so interrupted or incremental downloads can be
resumed. To download one additional selection, use both `--competition-id` and
`--season-id`, for example `--source statsbomb --competition-id 11 --season-id
27`. `--limit-matches` is available for a small test run.

For a scheduled local run, use Windows Task Scheduler with the project folder as
the working directory and this program/argument pair:

- Program: `<project>\.venv\Scripts\python.exe`
- Arguments: `scripts\run_pipeline.py`
- Start in: `<project>`

The configured World Cup and Metrica sample datasets are historical/static;
re-running the task will reproduce outputs, not fetch new live matches. A live
match view is available for current Premier League fixtures using SoccerData's
WhoScored event feed.

Launch the dashboard after a successful pipeline run:

```powershell
.\.venv\Scripts\streamlit.exe run dashboard.py
```

The **Live matches** tab lets you select a match date and fixture from the
current Premier League season. Today's selected fixture retrieves WhoScored
events through SoccerData's `live=True` option and refreshes every 60 seconds;
past fixtures load archived events. It displays shots recorded—including
first-half shots at halftime—and scores them with the trained StatsBomb model.
The same match view includes player pass maps with completed and incomplete
passes distinguished, team- and player-filterable maps of fouls committed, and
a player touch map based on location-tagged events. Touch-map points represent
recorded player actions, not every physical touch from tracking data. Where the
feed pairs the related foul events, the foul hover shows both the player who
committed the foul and the player fouled. Maps require WhoScored to provide
event coordinates. Scraping may be slow or blocked, and updates are not
guaranteed to arrive instantly. SoccerData caches data under the user's
`soccerdata` directory; the first fixture-schedule scrape can take a few
minutes. WhoScored requires Chrome for its Selenium-based scraper; a hosted
dashboard must also provide Chrome and a compatible driver.
The existing ESPN importer remains available for the historical Hull–Forest
match, but the live tab does not use ESPN. For a hosted dashboard, deploy the
updated code and keep the Streamlit app running.

## Pipeline and outputs

- `data/raw/statsbomb/`: original StatsBomb event JSON and match metadata.
- `data/raw/tracking/`: original Metrica event and tracking CSV files.
- `data/intermediate/`: extracted events and candidate moments.
- `data/processed/`: source-specific shot and opportunity datasets and scores.
- `models/`: fitted preprocessing/model pipelines.
- `outputs/reports/`: match- and season-held-out metrics, subgroup reports,
  and calibration plots.
- `outputs/player_rankings/`: Metrica counterfactual-opportunity rankings.
- `outputs/shot_maps/`: StatsBomb shot and Metrica opportunity maps.

In the dashboard's match shot map, the away team's horizontal shot coordinates
are mirrored so the two teams attack opposite ends. It is an attack-oriented
comparison view, not a literal record of which end each team attacked in each
half. Shot markers are interactive and colored by team (England is white and
France is blue; other teams use the dashboard palette). Hollow circles mark
off-target shots, filled circles mark on-target shots, diamonds mark blocked
shots, and a football marks goals. Hovering over or selecting a shot displays
its xG and recorded outcome; hovering also draws its path to the recorded
endpoint. Goal frames are shown at both pitch ends, and the selected-shot view
shows its recorded endpoint relative to the goal. StatsBomb endpoint height is
used when available; Metrica does not supply shot height, so those markers are
shown at ground level. Blocked shots are identified as ending before the goal
rather than being plotted as a goal-mouth destination.

The ESPN shot feed for Hull City 1-1 Nottingham Forest (2 December 2026) can be
refreshed after training with:

```powershell
.\.venv\Scripts\python.exe scripts\import_espn_match.py
```

Its individual shot locations and outcomes are recorded, but shot height and
some model inputs are unavailable. The dashboard uses the StatsBomb-trained
model to estimate xG with those missing inputs imputed, so treat these match
estimates as exploratory rather than provider xG.

The numbered stages are:

1. `01_download_data.py` downloads the configured StatsBomb competition-season
   and Metrica sample games.
2. `02_extract_events.py` normalizes provider event files.
3. `03_create_shot_dataset.py` creates actual-shot examples with goal/no-goal
   labels, including penalties. The dashboard distinguishes the trained model's
   xG estimates from StatsBomb's supplied xG reference.
4. `04_create_nonshot_dataset.py` identifies candidate Metrica receptions,
   recoveries, and carries.
5. `05_feature_engineering.py` matches Metrica events to nearby tracking frames
   and computes geometry, defender, goalkeeper-proxy, and movement features.
6. `06_train_model.py` trains logistic-regression and XGBoost models separately
   for each source.
7. `07_validate_model.py` reports match-held-out metrics and calibration.
8. `08_generate_rankings.py` scores non-shot moments and creates rankings/maps.

## Modeling and data limitations

- StatsBomb and Metrica rows are never pooled. Their matches, coordinate
  systems, event definitions, and feature availability differ. The StatsBomb
  model is event-based; the separate Metrica model uses tracking features.
- StatsBomb Open Data does not provide complete tracking at every event.
  Available 360 freeze frames are not equivalent to full tracking.
- The Metrica sample data is anonymized and contains only a few matches. Sample
  Game 3 is a synchronized demonstration match labelled Team A vs Team B (0–2),
  not an identifiable professional fixture. It is
  suitable for prototyping file parsing and feature engineering, not for
  credible league-wide player rankings or production claims.
- The loader supports the legacy CSV format for Sample Games 1 and 2 and the
  FIFA/EPTS format for Sample Game 3. EPTS attack direction is read from its
  metadata; legacy CSV attack direction is inferred from shot locations and
  half symmetry and should be reviewed before interpreting results.
- Tracking features use the nearest frame within 0.12 seconds. The goalkeeper
  feature is explicitly a positional proxy because the legacy sample lacks a
  reliable goalkeeper role label.
- Match-based validation is required. With too few matches or no class-balanced
  holdout, the code marks validation unavailable rather than presenting
  in-sample performance as evidence of model quality.
- Players' hypothetical shot outcomes are unobserved. Selection bias remains:
  the model learns from shots players chose to take, then scores situations
  where they did not. The rankings are exploratory and do not call an event a
  definite "missed chance."
- Passing value, shooting propensity, per-90 rankings, and causal decision
  values are not estimated yet. They require additional labels, reliable
  playing-time data, and separate validation.
- Expected Threat (xT) and VAEP are complementary future models, not included
  in this counterfactual shot model.

## Data attribution

If publishing analysis based on StatsBomb Open Data, identify StatsBomb as the
source, use the source logo where required, and follow the current terms in the
[StatsBomb Open Data repository](https://github.com/hudl/open-data). Credit
Metrica Sports when publishing analysis using its
[sample tracking and event data](https://github.com/metrica-sports/sample-data).
Check current source terms before redistribution or commercial use.
The live Premier League tab uses WhoScored via
[SoccerData](https://soccerdata.readthedocs.io/en/latest/datasources/WhoScored.html);
check both providers' current terms before redistribution. The historical
Nottingham Forest shot events remain sourced from ESPN's
[match page](https://www.espn.com/soccer/match/_/gameId/401879220/hull-city-nottingham-forest).
