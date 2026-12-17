# Volleyball Shadow Referee

**Line decision and shadow interference analysis**, CENG 376 Image Processing term project.

A classical image processing system (no deep learning) that analyzes volleyball landings near a court boundary line in fixed-camera videos. It detects the court line and the ball, tracks the ball, finds the floor-contact frame, and reports **IN**, **OUT** or **UNCERTAIN**. It also measures how much shadow lies around the ball, and reports UNCERTAIN when the shadow makes the decision unreliable.

## Team

| Name | Student ID |
|---|---|
| Nilsu Aygül | 220212048 |
| Irmak Büyükkaya | 230212065 |

## Methods

- HSV color segmentation + morphological operations: ball detection
- Canny edge detection + probabilistic Hough transform: court line detection
- Frame-by-frame tracking: ball trajectory and floor-contact frame
- Geometric analysis: ball position relative to the nearest court line
- HSV shadow mask: shadow interference around the ball

## Setup

```bash
pip install opencv-python numpy matplotlib
```

## Usage

**User interface** (recommended):

```bash
python ui.py                      # opens videos/volleyball_in.mp4
python ui.py videos/unc_01.mp4    # opens a specific video
```

The interface shows the video with the detected ball, trajectory and court lines; the IN / OUT / UNCERTAIN decision; the ball mask and shadow mask; and the expected result from `labels.csv`. Use the IN / OUT / UNCERTAIN buttons to switch between example videos.

| Key | Action |
|---|---|
| SPACE (or click the video) | play / pause |
| A / D | previous / next frame |
| J / L | jump to the floor-contact frame |
| N / P | next / previous video |
| 1-4 | toggle overlays |
| S | save a screenshot to `screenshots/` |
| Q | quit |

**Decision script** (no interface):

```bash
python decision.py videos/in_01.mp4
python decision.py videos/out_01.mp4 --headless --log results/out_01.csv
```

**Evaluation** against `labels.csv`:

```bash
python evaluate.py
```

## Files

| File | Purpose |
|---|---|
| `decision.py` | Main algorithm: ball, lines, shadow, contact frame, decision |
| `ui.py` | User interface (OpenCV) |
| `processing.py` | Connects `ui.py` to the functions in `decision.py` |
| `evaluate.py` | Compares decisions with `labels.csv` |
| `video.py`, `lines.py` | Ball tracking and line detection steps on their own |
| `make_videos.py` | Generates the test videos |
| `labels.csv` | Expected result for each test video |
| `lighting.csv` | Lighting / shadow strength test videos |
| `videos/` | Test videos |
| `results/` | Evaluation outputs |
