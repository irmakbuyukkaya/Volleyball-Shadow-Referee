"""Generates the synthetic test videos.

Fixed top-down camera, 960x540 at 60 fps. The blue area above the white line
is the court and the green area below it is outside. A yellow ball falls,
touches the floor and bounces. Some videos have a dark player shadow.

Writes the videos to videos/, the correct labels to labels.csv and the
lighting experiment list to lighting.csv.

Usage:
    python make_videos.py
"""

import csv
import os

import cv2
import numpy as np

W, H, FPS = 960, 540, 60
R = 14
OUT_DIR = "videos"


def line_y(x):
    """y coordinate of the (slightly tilted) end line at column x."""
    return 430 + 0.018 * (x - W / 2)


def make_floor(seed):
    """Draw the empty court: blue inside, green outside, a faint floor texture and white lines."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    ys = np.arange(H)[:, None]
    xs = np.arange(W)[None, :]
    court = ys < line_y(xs)
    img[court] = (175, 115, 45)
    img[~court] = (70, 145, 75)
    planks = rng.normal(0, 2, (H // 6 + 1, 1, 1)).repeat(6, 0)[:H].astype(np.int16)
    img = np.clip(img.astype(np.int16) + planks, 0, 255).astype(np.uint8)
    cv2.line(img, (0, int(line_y(0))), (W, int(line_y(W))), (235, 235, 235), 5, cv2.LINE_AA)
    cv2.line(img, (0, 150), (W, 150), (225, 225, 225), 4, cv2.LINE_AA)
    return img


def darken(img, mask, factor):
    """Make img darker where mask is white.

    factor is the brightness that stays: 0.3 keeps 30% of the original brightness.
    """
    m = (mask.astype(np.float32) / 255.0)[..., None]
    return (img.astype(np.float32) * (1 - m * (1 - factor))).astype(np.uint8)


def draw_ball(img, cx, cy, angle):
    """Draw a yellow volleyball with blue panel lines."""
    cv2.circle(img, (cx, cy), R, (20, 205, 250), -1, cv2.LINE_AA)
    for k in range(3):
        cv2.ellipse(img, (cx, cy), (R - 2, R // 3), angle + k * 120, -60, 60, (150, 70, 20), 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), R, (10, 120, 160), 1, cv2.LINE_AA)


def player_shadow(cx, cy, scale=1.0):
    """Soft mask shaped like a player's shadow (body, head and arm)."""
    m = np.zeros((H, W), np.uint8)
    s = scale
    cv2.ellipse(m, (cx, cy), (int(95 * s), int(55 * s)), -20, 0, 360, 255, -1)
    cv2.ellipse(m, (cx - int(60 * s), cy - int(70 * s)), (int(30 * s), int(30 * s)), 0, 0, 360, 255, -1)
    cv2.ellipse(m, (cx + int(70 * s), cy - int(40 * s)), (int(70 * s), int(14 * s)), -35, 0, 360, 255, -1)
    return cv2.GaussianBlur(m, (31, 31), 0)


def render(path, start, land, end, shadow_at=None, shadow_factor=0.36,
           fall_frames=100, total=180, drop_height=260, noise=3, seed=0):
    """Render one test video.

    The ball's floor position moves from start to land while it falls, then from
    land to end while it bounces. Its height h is subtracted from the floor
    position, so a higher ball appears higher in the image. A soft shadow on the
    floor shows where the ball is above the ground.
    """
    rng = np.random.default_rng(seed)
    floor = make_floor(seed)
    if shadow_at is not None:
        floor = darken(floor, player_shadow(*shadow_at), shadow_factor)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in range(total):
        if f <= fall_frames:
            t = f / fall_frames
            gx = start[0] + (land[0] - start[0]) * t
            gy = start[1] + (land[1] - start[1]) * t
            h = drop_height * (1 - t ** 2)
        else:
            t = (f - fall_frames) / (total - fall_frames)
            gx = land[0] + (end[0] - land[0]) * t
            gy = land[1] + (end[1] - land[1]) * t
            h = 144 * 4 * t * (1 - t)
        frame = floor.copy()
        sm = np.zeros((H, W), np.uint8)
        s = 1 + h / 300
        cv2.ellipse(sm, (int(gx + h * 0.25), int(gy + 4)), (int(R * s), int(R * 0.55 * s)), 0, 0, 360, 255, -1)
        sm = cv2.GaussianBlur(sm, (15, 15), 0)
        frame = darken(frame, sm, 0.72 + min(h, 260) / 1500)
        draw_ball(frame, int(gx), int(gy - h - R * 0.4), f * 9)
        if f < fall_frames - 5:
            frame = cv2.blur(frame, (1, 3))
        if noise:
            n = rng.normal(0, noise, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + n, 0, 255).astype(np.uint8)
        out.write(frame)
    out.release()


def at_line(x, offset):
    """Point at column x, offset pixels below (+) or above (-) the end line."""
    return (x, int(line_y(x) + offset))


# Test set: (name, correct label, description, render settings).
# Offset from the line: negative = inside the court, positive = outside.
DATASET = [
    ("in_01", "IN", "clearly inside", dict(start=(250, 230), land=at_line(470, -35), end=(640, 330))),
    ("in_02", "IN", "inside, left side", dict(start=(60, 200), land=at_line(220, -50), end=(380, 300))),
    ("in_03", "IN", "inside, fast fall", dict(start=(800, 220), land=at_line(700, -30), end=(560, 300), fall_frames=60, total=130)),
    ("in_04", "IN", "ball on the line", dict(start=(400, 220), land=at_line(600, 5), end=(760, 360))),
    ("in_05", "IN", "on the line, right side", dict(start=(900, 200), land=at_line(820, 5), end=(700, 340))),
    ("out_01", "OUT", "clearly outside", dict(start=(700, 240), land=at_line(520, 45), end=(380, 520))),
    ("out_02", "OUT", "outside, left side", dict(start=(100, 220), land=at_line(260, 50), end=(420, 520))),
    ("out_03", "OUT", "outside, fast fall", dict(start=(500, 200), land=at_line(650, 40), end=(820, 520), fall_frames=60, total=130)),
    ("out_04", "OUT", "just outside", dict(start=(300, 230), land=at_line(380, 32), end=(470, 520))),
    ("out_05", "OUT", "outside, noisy camera", dict(start=(850, 230), land=at_line(760, 50), end=(640, 520), noise=7)),
    ("unc_01", "UNCERTAIN", "on line, in player shadow", dict(start=(300, 220), land=at_line(560, -10), end=(720, 380), shadow_at=(585, 430))),
    ("unc_02", "UNCERTAIN", "just inside, in shadow", dict(start=(120, 220), land=at_line(300, -25), end=(450, 340), shadow_at=(320, 420))),
    ("unc_03", "UNCERTAIN", "just outside, in shadow", dict(start=(820, 220), land=at_line(720, 30), end=(600, 520), shadow_at=(700, 440))),
    ("unc_04", "UNCERTAIN", "on line, large shadow", dict(start=(600, 210), land=at_line(420, 0), end=(300, 380), shadow_at=(430, 430), shadow_factor=0.3)),
    ("unc_05", "UNCERTAIN", "on line, fast fall, shadow", dict(start=(700, 200), land=at_line(640, 0), end=(520, 360), shadow_at=(650, 430), fall_frames=60, total=130)),
]

# Lighting experiment: how much floor brightness stays inside the shadow
LIGHTING = [0.85, 0.70, 0.55, 0.45, 0.40, 0.36, 0.30, 0.20]


def main():
    """Generate the labeled test videos and the lighting experiment videos."""
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "lighting"), exist_ok=True)

    with open("labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "description"])
        for i, (name, label, desc, params) in enumerate(DATASET):
            path = os.path.join(OUT_DIR, f"{name}.mp4")
            render(path, seed=i + 1, **params)
            w.writerow([path, label, desc])
            print("made", path)

    with open("lighting.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "shadow_factor"])
        for k, factor in enumerate(LIGHTING):
            path = os.path.join(OUT_DIR, "lighting", f"shadow_{int(factor * 100):02d}.mp4")
            render(path, start=(300, 220), land=at_line(560, -30), end=(720, 330),
                   shadow_at=(585, 430), shadow_factor=factor, seed=100 + k)
            w.writerow([path, factor])
            print("made", path)


if __name__ == "__main__":
    main()
