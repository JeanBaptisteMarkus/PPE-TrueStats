# True Stats: Basketball Rebound Analysis

## Overview

This project (PPE, ECE ING4) analyzes and evaluates basketball rebounds using data-driven methods. The main objective is an algorithm that rates how hard a rebound was to win, based on player positions, distances, heights, rebounding stats and game context.

The project has two components:
- **Virtual court + rebound value algorithm** (`terrain_virtuel/`): players are positioned by hand on a virtual half court, the user picks the rebounder, and the algorithm computes a rebound value between 0.7 (easy) and 1.3 (heavily contested). This part is functional.
- **Video analysis** (`analyse_video/`): a YOLO-based pipeline that detects players, ball, court and basket in real footage, tracks possession, detects shots and rebounds, places the players in court meters and computes **the value of each rebound with the same algorithm**. This part is **in development**: players are not identified yet, so their height and rebounding stats are league averages (see the limitations below).

## Project structure

```
PPE-TrueStats/
├── terrain_virtuel/          Virtual court (python -m terrain_virtuel)
│   ├── config.py             Court dimensions, basket position, radii, file paths
│   ├── joueurs.py            Joueur class, NBA teams, CSV loading
│   ├── situation.py          Geometry of a rebound situation (nearby opponents, ratio, distance)
│   ├── calcul_rebond.py      Rebound value algorithm (offensive / defensive)
│   ├── export.py             Excel export (one row per situation)
│   └── interface/            GUI: context window (tkinter), court drawing, drag & drop,
│                             substitutions, "Valider" button (matplotlib)
├── analyse_video/            Video pipeline (python -m analyse_video)
│   ├── config.py             Paths to models, videos, caches
│   ├── detection/            YOLO perception: players, ball, court keypoints, basket
│   ├── equipes/              Team assignment by jersey color (works for any game)
│   ├── evenements/           Game logic (numpy only): possession, passes, interceptions, rebounds
│   ├── geometrie/            Court keypoints -> homography -> positions in meters, rebound value
│   ├── tableau/              Score and game clock read on the broadcast scoreboard (OCR)
│   ├── affichage/            OpenCV drawing of the annotated output video
│   ├── utils/                Bounding boxes, video I/O, pickle caches
│   └── models/               YOLO weights (*.pt, not versioned, see models/README.md)
├── entrainement/             YOLO training scripts and notebooks (kaggle/: GPU training of the 4 models)
├── experimentations/         Earlier prototypes (sigmoid formula, random forest)
├── data/
│   ├── joueurs_nba.csv           300 NBA players (ID, team, name, height cm, rebounds/game)
│   └── joueurs_celtics_bucks.csv 18 players used by the video identification model
├── tests/                    pytest suite
├── requirements.txt          Virtual court dependencies
└── requirements-video.txt    Video analysis dependencies (YOLO, OpenCV, OCR…)
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt            # virtual court only
pip install -r requirements-video.txt      # + video analysis
```

tkinter ships with Python; on Debian/Ubuntu install it with `sudo apt install python3-tk`.

## Usage

### Virtual court

```bash
python -m terrain_virtuel
```

1. Choose both teams, the score and the remaining time (empty fields get random values).
2. Drag players on the court; click a player then a name in the right panel to substitute.
3. Select the rebounder, tick **Rebond Offensif** if needed, then click **Valider**.

The rebound value is printed in the terminal and the situation is appended to `output/donnees_rebonds.xlsx`.

### Video analysis

Put the YOLO weights in `analyse_video/models/` (see [its README](analyse_video/models/README.md)) and a video in `analyse_video/input_videos/`, then:

```bash
python -m analyse_video                         # analyse_video/input_videos/video9.mp4
python -m analyse_video path/to/video.mp4 --sans-cache
python -m analyse_video path/to/video.mp4 --equipes Bucks Celtics   # names: lighter jersey first
python -m analyse_video --equipes Bucks Celtics --score 69 90 --temps 476   # game context given by hand
```

The score and the time left only feed the rebound value (clutch bonus). By default they are **read on the broadcast scoreboard** at the moment of each rebound (see below). `--score` (team 1 then team 2) and `--temps` (seconds left in the game) override that reading. If the scoreboard cannot be read, the game is considered tied and not in its last minute.

Any video can be given as input. Each video gets its own folders:
- `analyse_video/output_videos/<video name>/`: the annotated video (same frame rate as the source), the shot and rebound frames, `valeurs_rebonds.csv` (one row per rebound, same columns as the virtual court export) and, in `rebound_frames/`, a top view of each rebound (`vue_terrain_<frame>.png`);
- `analyse_video/stubs/<video name>_<file size>/`: cached player/ball tracks and team assignments, reused on the next run of the same video. Use `--sans-cache` to recompute them.

Players are split into two teams by **jersey color**, computed again for every video. A color is never tied to a team for good, so two different teams wearing red in two different games are not a problem. Team 1 is the team with the lighter jersey; `--equipes` gives the teams their names. The previous models trained on the Celtics vs Bucks game remain available with `--attribution modele`.

The basket position is detected on every frame (the camera can move). When several baskets are visible, the one closest to the ball is used. If no basket is detected in the whole video, shots and rebounds are not detected and a warning is printed.

**Shots and rebounds** (`analyse_video/evenements/tirs.py`):
1. the ball leaves a player, or is already in the air when the video starts;
2. without anyone catching it, the ball goes higher than the basket area, then enters it within 3 s. A pass is caught before, or does not go up;
3. the shot is made if the ball leaves the basket area through the bottom, in its middle (through the rim). Otherwise it is missed;
4. the rebound is the first player to gain possession after a missed shot, within 5 s. It is offensive if the rebounder is on the shooter's team, defensive otherwise.

The basket area is the detected basket box, widened by a margin proportional to its size plus one ball diameter. Durations are in seconds and converted with the video frame rate. On `video9.mp4` the rule finds the actual play: a missed shot by Milwaukee (frame 71) and a defensive rebound by Boston (confirmed at frame 206, caught at frame 194), rated 1.083 (`--equipes Bucks Celtics`; the scoreboard reads 4th quarter, 7:53, Celtics 90 - Bucks 69).

#### Current limitations on arbitrary videos

- **Similar jerseys**: if both teams wear similar colors, they cannot be told apart by color; a warning is printed.
- **Referees** are left out by the player detector, which only keeps the "Player" class. A referee who still got through would be put in the team with the closest jersey color.
- **Player identity** (needed for height and rebound stats) is not known in color mode: it would require reading jersey numbers. Only `--attribution modele` names players, and only for the Celtics vs Bucks game.
- **2D view**: a ball passing in front of or behind the rim can be judged wrongly, and an air ball that never gets near the basket is not counted as a shot.
- **Possession and tracking**: the shooter and the rebounder come from the possession detector. A ball flying close to a defender can be taken as his possession, and when the tracker swaps two players' IDs, the team of that track is wrong for part of the video.
- **Possession thresholds** (distance 50 px, 13 frames to confirm a possession) are still fixed in pixels and frames. They do not adapt to the resolution, zoom or frame rate of the video.
- **Memory**: the whole video is loaded in RAM (about 2.7 MB per 720p frame), so long videos should be cut into clips.

The videos, datasets and caches from the original work are still available on the `dev_analyse_vidéo` branch (they were not copied to `main`: ~600 MB).

### Experiments

```bash
python experimentations/version_initiale_terrain.py   # first prototype (sigmoid formula)
python experimentations/random_forest_rebond.py       # random forest on synthetic data
```

### Tests

```bash
pytest
```

## How the rebound value works

For the selected rebounder, `terrain_virtuel/situation.py` computes:
- opponents within 1 m, and opponents between 1 m and 2 m (their heights and rebound averages);
- the opponents / teammates ratio within 3 m;
- the distance between the rebounder and the basket;
- the score difference (from the rebounder's team point of view) and the remaining time.

`terrain_virtuel/calcul_rebond.py` then sums **difficulty** terms (close, taller or better opponents) and **ease** terms (nobody around, height or stats advantage, long rebound, numerical superiority), adds a **clutch** bonus for close games in the last minute, and clamps the result to [0.7, 1.3]. Offensive rebounds carry an extra structural difficulty (+0.07) and weigh opponents between 1 m and 2 m more heavily.

### Rebound value from the video

For each detected rebound (`analyse_video/geometrie/`):
1. the moment the rebounder **catches** the ball is used (possession is only confirmed 13 frames later);
2. the basket that was shot at is the one whose keypoints are seen during the action; keypoints of the other basket are ignored (the model sometimes mixes up their numbers);
3. an **anchor** is a frame where at least 6 detected keypoints agree on a homography (image to court, RANSAC). The nearest anchors before and after the catch (within 3 s) are used: their homography is carried to the catch frames by **tracking the camera motion** (optical flow on the background, players and score banner excluded), because the court model often loses its keypoints when the camera zooms or pans during a rebound;
4. the players' feet (bottom middle of their box) are projected onto the court on each frame within ±0.1 s of the catch; each player keeps his median position;
5. positions are expressed in the virtual court frame (distance from the baseline of the basket that was shot at), the situation is built with `terrain_virtuel.situation.analyser_situation` and rated with `terrain_virtuel.calcul_rebond.valeur_rebond`.

The 22 keypoints of the court model and their position on the court are listed in `analyse_video/geometrie/terrain.py`.

**Limitations**: players are anonymous (track IDs), so every player gets the average height and rebounding average of `data/joueurs_nba.csv`: height and stats terms are neutral. Players out of the frame are missing. Court keypoints are approximate: on `video9.mp4`, positions are off by up to about 1 m on the far side of the court, which matters for the 1 m and 2 m radii, so check the top view. When the tracker swaps two players' IDs, the team of a player can be wrong, and teammates / opponents with it.

### Score and time from the scoreboard

`analyse_video/tableau/` reads the broadcast scoreboard with RapidOCR (`rapidocr_onnxruntime`, its OCR models ship with the package, nothing is downloaded). It does not depend on the TV channel's layout:
1. the scoreboard is found by its **period + game clock** (`4TH 7:56`, `4th :05.6`, `Q4 12.2`, `OT 2:00`…); then only that horizontal band is read again;
2. the two **scores** are the largest numbers on that line. Team records (`40-20`), the shot clock (`:06`, `4.4`) and fractions (`1/5`) are ignored. When a stat banner shows numbers almost as large (`15 OFFENSIVE REBOUNDS 7`), the two numbers on the same side of the clock are kept;
3. it reads 5 frames within ±1 s of the catch and keeps the most frequent score, so an isolated OCR error does not count. The time left in the game is `(4 - period) × 12 min + clock` (in overtime: the clock);
4. **which score belongs to which team**: if a name given with `--equipes` matches a team written on the scoreboard (`MIA`, `Heat`, `Miami`…), it is used. Otherwise, US broadcasts list the home team second, and the home team usually wears the light jersey (team 1). This was true on our three broadcasts. If it is not, give `--score`.

`valeurs_rebonds.csv` gives the score and time used for each rebound and where they come from (`Source_Score`, `Source_Temps`). Tested on our 5 videos (3 layouts): the time is read on every frame; a score with a single digit is sometimes missed (the value then uses a tied game), and no wrong score was read.

## Roadmap

1. Identify players (jersey numbers) to use their real height and rebounding stats.
2. Improve the court keypoint model (more annotated images from our own videos).
