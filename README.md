# TrueStats

<div align="justify">

TrueStats finds rebounds in basketball videos and rates how hard each one was to win. You give it a short clip from an NBA broadcast. It detects the missed shot, finds the player who took the rebound, and computes a value between 0.7 (easy) and 1.3 (very contested). If it can read the player's jersey number, it also gives the name.

The repository also contains a virtual court, where you place players by hand and get the same rating. We built the project for our fourth-year engineering project (PPE) at ECE. The code, the terminal output and the file names are in French.

</div>

## Contents

- [Run a video analysis](#run-a-video-analysis)
  - [Requirements](#requirements)
  - [Step 1: Install](#1-install)
  - [Step 2: Get the models](#2-get-the-models)
  - [Step 3: Get a video](#3-get-a-video)
  - [Step 4: Create the roster](#4-create-the-roster)
  - [Step 5: Run the analysis](#5-run-the-analysis)
  - [Options](#options)
- [Results](#results)
  - [In the terminal](#in-the-terminal)
  - [Files](#files)
- [Tools and data](#tools-and-data)
- [How the program finds and rates a rebound](#how-the-program-finds-and-rates-a-rebound)
  - [Step 1: Follow the players, the ball and the basket](#1-follow-the-players-the-ball-and-the-basket)
  - [Step 2: Decide who has the ball](#2-decide-who-has-the-ball)
  - [Step 3: Detect a missed shot](#3-detect-a-missed-shot)
  - [Step 4: Assign the rebound](#4-assign-the-rebound)
  - [Step 5: Place the players on the court](#5-place-the-players-on-the-court)
  - [Step 6: Compute the value](#6-compute-the-value)
  - [Known limitations](#known-limitations)
- [The virtual court](#the-virtual-court)
- [Code layout](#code-layout)

## Run a video analysis

### Requirements

<div align="justify">

- Windows 10 or 11, macOS or Linux.
- [Git](https://git-scm.com/downloads) and Python 3.13. On Windows and macOS, use the installer at the bottom of the [Python 3.13.17 page](https://www.python.org/downloads/release/python-31317/). On a Mac with an Intel processor, install [Python 3.12.10](https://www.python.org/downloads/release/python-31210/): PyTorch, the library that runs the models, has no version for Python 3.13 there. To check your Mac, open the Apple menu, then *About This Mac*.
- About 3 GB of disk space.
- An internet connection for the installation and the first run.
- Enough memory for the clip: the program loads the whole video, or about 2.7 MB per 720p frame. Cut long videos into clips of a few seconds.

You do not need a graphics card.

</div>

### 1. Install

<div align="justify">

This README describes the `feat/modeles-basketball-analysis` branch. Open a terminal (PowerShell on Windows, Terminal on macOS and Linux) and download it:

</div>

```bash
git clone --single-branch --branch feat/modeles-basketball-analysis https://github.com/JeanBaptisteMarkus/PPE-TrueStats.git
cd PPE-TrueStats
```

<div align="justify">

On Windows, choose a folder with a short path and no accents, such as `C:\projects`. OpenCV, the library that saves the images, can fail on a path with accents.

Then follow the steps for your system. They create a virtual environment, a folder that keeps the packages of this project apart from the others, and install the packages in it.

</div>

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-video.txt
```

<div align="justify">

If PowerShell refuses to run `Activate.ps1`, allow scripts in this window and activate again:

</div>

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

<div align="justify">

If Python later reports a missing DLL when it loads `torch`, install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

</div>

**macOS, Apple Silicon (M1 or later)**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-video.txt
```

**macOS, Intel processor**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-video.txt "numpy<2"
```

<div align="justify">

On both types of Mac, if you installed Python from python.org, open the `Python 3.13` (or `3.12`) folder in *Applications* and double-click `Install Certificates.command`. Without it, the model download can stop with the error `CERTIFICATE_VERIFY_FAILED`.

</div>

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-video.txt
```

<div align="justify">

The first `pip` command installs the CPU version of PyTorch. Without it, `pip` downloads several gigabytes of NVIDIA packages. Windows and macOS get the CPU version by default.

The commands below are the same on the three systems. Run them from the `PPE-TrueStats` folder, with the virtual environment active: `(.venv)` appears at the start of the line. If you open a new terminal, activate it again with `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS and Linux.

</div>

### 2. Get the models

<div align="justify">

A model is a file of trained weights that recognizes objects in an image. The analysis needs five of them. The repository includes `panier.pt`, our own model, which detects the basket. This command downloads the other four, about 110 MB in total:

</div>

```bash
python -m analyse_video.telecharger_modeles
```

<div align="justify">

It checks each file against a known SHA-256 fingerprint and puts it in `analyse_video/models/`. You have nothing to copy, and you only need to run it once.

To train `panier.pt` again, use [`kaggle_panier.py`](entrainement/kaggle/kaggle_panier.py) (see the [guide in French](entrainement/kaggle/README.md)).

</div>

### 3. Get a video

<div align="justify">

The repository does not include the videos on this branch. Create the folder for them:

</div>

```bash
mkdir analyse_video/input_videos
```

<div align="justify">

Download our test clip [`video8.mp4`](https://github.com/JeanBaptisteMarkus/PPE-TrueStats/raw/dev_analyse_vid%C3%A9o/basketball_analysis/input_videos/video8.mp4) and move it to this folder. You can also use your own clip. It should show the shot, the basket, the rebound and the court lines around them.

</div>

### 4. Create the roster

<div align="justify">

The roster links a jersey number to a player's name, height and rebounds per game. This command creates `data/effectifs/mil_bos_2025-26.csv` from NBA.com, and replaces the file if it exists:

</div>

```bash
python -m analyse_video.identification.creer_effectif --equipes MIL BOS --saison 2025-26
```

<div align="justify">

Use the season of the game in your video. Git ignores the `data/effectifs/` folder, so each person creates the rosters on their own computer. Our five test clips come from three games:

</div>

| Clips | Teams and season |
|---|---|
| `video7.mp4`, `video8.mp4`, `video9.mp4` | `--equipes MIL BOS --saison 2025-26` |
| `rebond_1.mp4` | `--equipes MIA SAS --saison 2012-13` |
| `rebond_2.mp4` | `--equipes DEN DET --saison 2011-12` |

<div align="justify">

NBA.com updates the averages during the season, so the value of a recent rebound can change a little if you create the roster again.

This step is optional: without a roster, the program gives each player the average height and rebounds of the players in `data/joueurs_nba.csv`.

</div>

### 5. Run the analysis

```bash
python -m analyse_video analyse_video/input_videos/video8.mp4 --equipes Bucks Celtics --effectif data/effectifs/mil_bos_2025-26.csv
```

<div align="justify">

Give the team with the **lighter jersey first**. Use `--equipes` each time you use `--effectif`, because the program matches the roster by team name. On a 12-thread processor without a GPU, the first run of this 4-second clip took about 5 minutes. The next runs take about 30 seconds, because the program reuses its detections.

</div>

### Options

| Option | Effect |
|---|---|
| `video` | Path of the video. Default: `analyse_video/input_videos/video9.mp4` |
| `--equipes TEAM_1 TEAM_2` | Team names, lighter jersey first. The program also uses them to match the roster and the scoreboard |
| `--effectif FILE.csv` | Roster of the game |
| `--score POINTS_1 POINTS_2` | Score at the time of the rebound, in the order of `--equipes`. Replaces the score read on screen |
| `--temps SECONDS` | Seconds left in the game. Replaces the clock read on screen |
| `--sans-cache` | Runs the detections again instead of reading the cache |
| `--attribution modele` | Uses two models trained on one Celtics-Bucks game to find the teams and the players. The download command does not include them (`team.pt`, `JoueurEquipe.pt`) |

<div align="justify">

For example, to set the score and the time yourself:

</div>

```bash
python -m analyse_video analyse_video/input_videos/video8.mp4 --equipes Bucks Celtics --score 7 4 --temps 2711
```

## Results

### In the terminal

<div align="justify">

The program prints its progress, then one block per rebound and a summary. Here is an extract for `video8.mp4`:

</div>

```text
Rebond 1 sur 1 : rebond défensif de Hugo González #28 (Celtics)
---------------------------------------------------------------
  Valeur                  : 1.138
  Ballon pris             : image 141 (2.4 s)
  Possession confirmée    : image 153 (2.6 s)
  Suivi du rebondeur      : n° 1 (numéro affiché sous le joueur dans la vidéo)
  Période et chrono       : période 1, 9:11
  Score                   : Bucks 7 - Celtics 4
  Lecture du score        : affiché 4 - 7, convention, 1 images d'accord sur 5
  Distance au panier      : 1.2 m
  Adversaires proches     : 0 à moins de 1 m, 1 entre 1 et 2 m
  Rebond contesté         : main près du ballon : 10 (compte comme à moins de 1 m)
  Joueurs placés          : 6
  Images de référence     : 135 à 147 (repères du terrain fiables)
```

<div align="justify">

In English: Hugo González took a defensive rebound for the Celtics, 1.2 m from the basket, worth 1.138. The catch is at frame 141 (`Ballon pris`). One opponent stood between 1 and 2 m away with a hand near the ball, so the program counts this player as a close opponent (`Rebond contesté`).

`Suivi du rebondeur` is the tracking ID, a number the program gives to a player to follow them from frame to frame. It appears under the player in the annotated video and has no link with the jersey number. If the program cannot name the rebounder, the title shows this ID instead.

</div>

### Files

<div align="justify">

The program writes its results in `analyse_video/output_videos/<video name>/`:

- `output_video.avi`: the video with the players, tracking IDs, referees (`ARB`), ball, basket and court points drawn on it, plus a rebound counter per team. If your player cannot open it (QuickTime on macOS, for example), use [VLC](https://www.videolan.org/vlc/).
- `shot_frames/shot_frame_<frame>.jpg`: the frame where each shot starts.
- `rebound_frames/rebound_frame_<frame>.jpg`: the frame where the program confirms the rebound.
- `rebound_frames/vue_terrain_<frame>.png`: a top view of the half court at the catch. The rebounder's team is in blue, the opponents in red. Two circles mark 1 m and 2 m around the rebounder. The label `(conteste)` marks an opponent with a hand near the ball.
- `valeurs_rebonds.csv`: one row per rebound, with its value and the data used to compute it. If the program finds no rebound, it does not create this file.

The program keeps its detections for the next run in `analyse_video/stubs/`.

</div>

## Tools and data

| Tool | What it does | Use in TrueStats |
|---|---|---|
| [basketball_analysis](https://github.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis) | Open-source project that analyzes basketball videos | We use three of its models (players, referees and ball; court points; jersey numbers) and its method to read jersey numbers |
| [NBA.com](https://www.nba.com), through [`nba_api`](https://github.com/swar/nba_api) | Official NBA statistics, without an API key | Team rosters: names, numbers, heights and rebounds per game |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | Runs detection and pose models | Runs the models above, our basket model and the pose model |
| [supervision](https://github.com/roboflow/supervision) | Tools for video detection, with the ByteTrack tracker | Follows players and referees from frame to frame |
| [PARSeq](https://github.com/baudm/parseq) | Reads text in small images | Reads the digits on the jerseys. It downloads about 90 MB on first use |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) | Reads text in images | Reads the score and the clock |
| [OpenCV](https://opencv.org) | Image and video processing | Reads and writes videos, follows the camera, converts pixels to meters, draws the results |

<div align="justify">

NumPy handles the calculations and pandas the CSV files.

</div>

## How the program finds and rates a rebound

### 1. Follow the players, the ball and the basket

<div align="justify">

Detection models find the players, the referees, the ball, the basket and up to 33 reference points on the court in the video frames. The program then links the detections between frames. For the ball, it keeps the most plausible path, because the model can mistake a head or a knee for a ball.

It splits the players into two teams by jersey color. Team 1 has the lighter jersey. If it sees several baskets, it uses the one closest to the ball. Without a basket in the whole video, it prints a warning and finds no shot.

</div>

### 2. Decide who has the ball

<div align="justify">

In each frame, a player is a candidate if more than 80% of the ball is inside their box, the rectangle drawn around the body. If no player meets this condition, the program takes the nearest one within 50 pixels.

The player must stay the candidate for 13/60 of a second, or about 0.22 s: 13 frames at 60 frames per second, 7 at 30. The program then confirms the possession. It counts the catch at the first of these frames.

A shot can pass above a player and look like a possession. The program cancels a possession of up to 1 s if the ball follows the curve of a free fall from 0.1 s before it to 0.1 s after it.

</div>

### 3. Detect a missed shot

<div align="justify">

The program widens the box of the basket by 25% of its width plus one ball diameter on each side. We call this the basket area.

1. The ball leaves a player, or is in the air when the video starts.
2. Within 3 s, the ball rises above the middle of the basket area and comes down into it. If a player gets the ball first, it is not a shot. A corner shot can cross the area in the image on its way up: the program ignores that crossing.
3. The program then waits for the ball to leave the area, for as long as it keeps seeing the ball there. The shot is made if the ball leaves through the bottom, within 30% of the basket width from its center. The program must detect the ball there: a position it guessed between two detections does not count.
4. The shot is missed if the ball leaves another way, or if a player gets it inside the area.

If the program does not see the ball for more than 1.5 s, it ignores the action. If the video stops first, it reports a shot with an unknown result.

The shooter is the last player who had the ball. There is one exception: if an opponent held it for less than 0.25 s before the shot, the program treats that opponent as a defender and looks for the previous player, up to 1.5 s earlier.

</div>

### 4. Assign the rebound

<div align="justify">

The rebounder is the first player with a confirmed possession after the missed shot, up to 5 s after the ball leaves the basket area. If a player has the ball for less than 0.25 s just before another player takes it, the program counts a touch and gives the rebound to the second player.

A rebounder in a crowd can hide the ball with their hands. If the program did not see the ball during the frames that confirm the possession, it searches the next second for the player who holds it: a wrist within 0.6 m of a possible ball, in at least 3 frames. It then compares the brightest part of that player's jersey with the other players to check the team. If another player hides the rebounder at the catch, the program places the rebounder from the first frames where it sees their body, up to 0.5 s later.

The jersey color gives the rebounder's team. With a roster, the program corrects the team if it reads a two-digit number that only one of the two teams has. For the other players, it compares the brightest part of the jersey with both teams, and corrects the team if it gets the same answer within 0.1 s and within 0.25 s of the catch. The rebound is offensive if the rebounder and the shooter are on the same team, and defensive if they are not. If the program does not know the shooter's team, it leaves the type unknown and rates the rebound as defensive.

To find the name, the program reads jersey numbers up to 1.5 s before and after the catch, on one frame out of three. It keeps a number if it gets at least 2 readings and 60% of the total for that player, then looks it up in the roster.

</div>

### 5. Place the players on the court

<div align="justify">

The program converts pixels to meters with the court reference points. It needs at least 6 points that agree, in a frame up to 3 s from the catch, and follows the camera movement between that frame and the catch.

It places each player by the feet. A pose model, which finds the joints of the body, locates the ankles. If they are hidden, the program estimates the ground position from the shoulders or the box. For a player in the air, it uses the takeoff and landing points.

An opponent between 1 and 2 m from the rebounder counts as within 1 m if one of their wrists is within about 1 m of the ball. The program must see this in at least 2 of the frames it checks, up to 0.1 s before and after the catch.

</div>

### 6. Compute the value

<div align="justify">

The value starts at 1. The program adds or subtracts these amounts, then limits the result to the range 0.7 to 1.3:

</div>

| Situation | Effect |
|---|---|
| Opponent within 1 m | +0.12 each |
| Opponent between 1 and 2 m | +0.04 each |
| Offensive rebound | +0.07 |
| Close opponent taller than the rebounder | +0.002 per cm within 1 m, +0.001 between 1 and 2 m |
| Close opponent with a better rebound average | +0.015 per rebound within 1 m, +0.008 between 1 and 2 m |
| No opponent within 2 m | -0.20 |
| Close opponent shorter than the rebounder | -0.0015 per cm |
| Close opponent with a lower rebound average | -0.02 per rebound |
| Rebound more than 4 m from the basket | -0.015 per extra meter |
| Fewer opponents than teammates within 3 m, rebounder included | up to -0.03 |
| Last minute, score within 6 points | +0.02 to +0.18, depending on the score, the time and the type of rebound |

<div align="justify">

The value cannot go below 1 if an opponent is within 1 m, or in the last minute of a close game.

The program reads the score and the clock on the TV scoreboard, on 5 frames up to 1 s before and after the catch. If it finds no team name next to the scores, it assumes that the second score belongs to the team in the light jersey. If it cannot read the score, it uses a tied game. If it cannot read the clock, it uses 720 s left.

</div>

### Known limitations

<div align="justify">

We tuned the thresholds on five clips and checked six more, so expect errors on other videos.

- **Missed rebounds.** The image has no depth, and a ball that passes behind the net can look like a made shot. We checked this case on two made shots only. The program can also count a made shot as missed if it does not see the ball below the net. It ignores a shot that does not reach the basket area, and it does not detect dunks. A dunk is not a missed shot, so it gives no rebound.
- **Hidden ball.** If the rebounder hides the ball, the program dates the catch from the last frame where it saw the ball, if a hand was close to it. If not, it uses the first frame where it sees the ball again, which is late. We tested this search on `rebond_1.mp4` only.
- **Overlapping players.** The program can give the ball to the wrong player, or count one player twice. If it picks the wrong shooter, the type of the rebound can be wrong too: in one Warriors - Lakers clip, it gives a Lakers shot to the Warriors defender and calls a defensive rebound offensive.
- **Unread jersey numbers.** Numbers can be hidden or misread. In `rebond_2.mp4`, the program reads 14 for JaVale McGee, who wears 34, so the name is missing. It gives players it cannot name the average height and rebounds.
- **Similar jerseys.** If the two colors are close, the program prints a warning and the teams can be wrong.
- **Approximate positions.** Hidden feet, or a jump cut by the edge of the clip, make a position less accurate. The program does not place players outside the image. Check the top view when the 1 m or 2 m limit matters.
- **Fixed distance.** The 50-pixel limit for the possession does not change with the resolution or the zoom.
- **Roster.** NBA.com gives one roster per team and season, so a player who left during the season can be missing. Add the player to the CSV by hand.

</div>

## The virtual court

<div align="justify">

The virtual court rates a rebound without a video. If you installed the video analysis, you have the packages it needs. Otherwise, create a virtual environment as above and run `pip install -r requirements.txt`. Then start it:

</div>

```bash
python -m terrain_virtuel
```

<div align="justify">

Its first window uses tkinter. The Python installers for Windows and macOS from python.org include it. With Homebrew, run `brew install python-tk@3.13`. On Debian or Ubuntu, run `sudo apt install python3-tk`.

Choose the teams, the score and the time, then drag the players on the court. Click the rebounder, tick `Rebond Offensif` for an offensive rebound, and click `Valider`. The program prints the value and adds a row to `output/donnees_rebonds.xlsx`.

</div>

## Code layout

```text
analyse_video/      Video analysis
terrain_virtuel/    Virtual court and rebound value formula
data/               NBA players (CSV), and the rosters you create
entrainement/       Scripts that train our own models
experimentations/   Early prototypes
tests/              Automated tests
```

<div align="justify">

To run the tests, install `requirements-video.txt` and use:

</div>

```bash
python -m pytest
```
