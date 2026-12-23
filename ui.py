# CENG 376 term project -- Nilsu Aygül & Irmak Büyükkaya

"""User interface of the Volleyball Shadow Referee (built with OpenCV only).

Shows the video with the detected ball, trajectory and court lines, the
IN / OUT / UNCERTAIN decision, the ball and shadow masks, a ball height chart
and the expected result from labels.csv.

Usage:
    python ui.py videos/unc_01.mp4

Keys: SPACE play/pause, A/D frame, J/L contact, N/P video, +/- speed,
1-4 overlays, S screenshot, Q quit.
"""

import csv
import os
import sys
import time

import cv2
import numpy as np

import processing

# Window size and the pixel positions of the video, timeline, thumbnails and sidebar
WIN = "Volleyball Shadow Referee"
W, H = 1280, 720
VID_X, VID_Y, VID_W, VID_H = 16, 72, 900, 410
TL_X, TL_Y, TL_W, TL_H = 16, 498, 900, 46
TH_Y, TH_H = 560, 144
SB_X, SB_W = 932, 332

# Colors (OpenCV uses BGR order)
BG = (22, 18, 16)
PANEL = (38, 32, 28)
PANEL_2 = (52, 45, 40)
BORDER = (70, 62, 56)
TEXT = (235, 232, 228)
MUTED = (150, 142, 135)
ACCENT = (40, 170, 255)
CYAN = (230, 200, 60)
GREEN = (110, 200, 70)
RED = (70, 70, 230)
AMBER = (40, 180, 245)
GREY = (120, 115, 110)

DECISION_COLORS = {"IN": GREEN, "OUT": RED, "UNCERTAIN": AMBER, None: GREY}

FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_S = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

def text(img, s, x, y, scale=0.5, color=TEXT, thick=1, font=FONT_S):
    """Draw anti-aliased text."""
    cv2.putText(img, s, (int(x), int(y)), font, scale, color, thick, AA)

def text_w(s, scale=0.5, thick=1, font=FONT_S):
    """Width of a text in pixels (used for centering and right alignment)."""
    return cv2.getTextSize(s, font, scale, thick)[0][0]

def rrect(img, x, y, w, h, color, r=8, fill=True, thick=1):
    """Draw a rectangle with rounded corners, filled or as an outline."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    r = max(1, min(r, w // 2, h // 2))
    t = -1 if fill else thick
    if fill:
        cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
        cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    else:
        cv2.line(img, (x + r, y), (x + w - r, y), color, thick, AA)
        cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, thick, AA)
        cv2.line(img, (x, y + r), (x, y + h - r), color, thick, AA)
        cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, thick, AA)
    for cx, cy, a in ((x + r, y + r, 180), (x + w - r, y + r, 270),
                      (x + w - r, y + h - r, 0), (x + r, y + h - r, 90)):
        cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, color, t, AA)

def fit(img, w, h):
    """Resize img to fit inside w x h without changing its aspect ratio.

    Returns (resized, x_offset, y_offset, scale).
    """
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(iw * s), int(ih * s)
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, (w - nw) // 2, (h - nh) // 2, s

def fmt_time(sec):
    """Format seconds as mm:ss.ss."""
    m, s = divmod(max(sec, 0), 60)
    return f"{int(m):02d}:{s:05.2f}"

HERE = os.path.dirname(os.path.abspath(__file__))

def load_labels():
    """Read labels.csv as {video file name: correct label}."""
    labels = {}
    p = os.path.join(HERE, "labels.csv")
    if os.path.exists(p):
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels[os.path.basename(row.get("video", ""))] = row.get("label", "").strip().upper()
    return labels

class App:
    """The whole interface: video player, timeline, panels and controls."""

    def __init__(self, path):
        self.speed = 1.0
        self.running = True
        self.toast = ("", 0.0)
        self.show = {"lines": True, "ball": True, "trail": True, "landing": True}
        self.buttons = []
        self.labels = load_labels()
        self.pending = None
        self.cap = None
        self.open(path)

    def open(self, path):
        """Open a video file and reset everything shown for the previous video."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            if self.cap is None:
                raise SystemExit(f"Video could not be opened: {path}")
            self.flash(f"Could not open {os.path.basename(path)}")
            return False
        if self.cap is not None:
            self.cap.release()
        self.path = path
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.idx = 0
        self.frame = None
        self.playing = False
        self.static = None
        self.results = []
        self.events = []
        self.expected = self.labels.get(os.path.basename(path))
        return True

    def videos_in_folder(self):
        """All video files in the same folder as the current video."""
        folder = os.path.dirname(os.path.abspath(self.path))
        return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                      if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv")))

    @staticmethod
    def category(path):
        """Guess IN / OUT / UNCERTAIN from the file name (in_01, out_01, unc_01, ...)."""
        n = os.path.basename(path).lower()
        if n.startswith("in_") or "_in." in n:
            return "IN"
        if n.startswith("out_") or "_out." in n:
            return "OUT"
        if n.startswith("unc_") or "uncertain" in n:
            return "UNCERTAIN"
        return None

    def videos_of(self, cat):
        """Videos in the folder that belong to one category."""
        return [v for v in self.videos_in_folder() if self.category(v) == cat]

    def pick_category(self, cat):
        """Open the next video of a category (IN / OUT / UNCERTAIN buttons)."""
        vids = self.videos_of(cat)
        if not vids:
            self.flash(f"No {cat} videos in this folder")
            return
        cur = os.path.abspath(self.path)
        i = (vids.index(cur) + 1) % len(vids) if cur in vids else 0
        if self.open(vids[i]):
            self.analyze()

    def step_in_category(self, step):
        """Go to the previous or next video inside the current category."""
        cat = self.category(self.path)
        vids = self.videos_of(cat) if cat else self.videos_in_folder()
        cur = os.path.abspath(self.path)
        if not vids:
            return
        i = vids.index(cur) if cur in vids else -1
        if self.open(vids[(i + step) % len(vids)]):
            self.analyze()

    def switch_video(self, step):
        """Go to the previous or next video in the folder (N / P keys)."""
        vids = self.videos_in_folder()
        if not vids:
            return
        cur = os.path.abspath(self.path)
        i = vids.index(cur) if cur in vids else -1
        if self.open(vids[(i + step) % len(vids)]):
            self.analyze()

    def analyze(self):
        """Analyze the whole video once before playing it.

        Every frame goes through processing.analyze_frame(). The results are stored,
        so playing and seeking later is fast. A loading screen is shown meanwhile.
        """
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        processing.reset()
        results = []
        t0 = time.time()
        i = 0
        while True:
            ok, fr = self.cap.read()
            if not ok:
                break
            results.append(processing.analyze_frame(fr))
            i += 1
            if i % 5 == 0 or i == self.n:
                self.draw_loading(i, fr)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    raise SystemExit
        self.n = len(results)
        self.results = results
        self.events = sorted(processing.find_events(results, self.fps),
                             key=lambda e: e["frame"])
        self.analysis_time = time.time() - t0
        self.seek(0)

    def draw_loading(self, i, fr):
        """Loading screen with a progress bar while the video is analyzed."""
        img = np.full((H, W, 3), BG, np.uint8)
        text(img, "VOLLEYBALL SHADOW REFEREE", W // 2 - text_w("VOLLEYBALL SHADOW REFEREE", 0.9, 2, FONT) // 2,
             250, 0.9, TEXT, 2, FONT)
        msg = f"Analyzing {os.path.basename(self.path)} with decision.py ..."
        text(img, msg, W // 2 - text_w(msg, 0.55) // 2, 290, 0.55, MUTED)
        thumb, _, _, _ = fit(fr, 360, 170)
        th, tw = thumb.shape[:2]
        img[320:320 + th, W // 2 - tw // 2:W // 2 - tw // 2 + tw] = thumb
        bx, by, bw = W // 2 - 260, 520, 520
        rrect(img, bx, by, bw, 10, PANEL_2, 5)
        p = i / max(self.n, 1)
        if p > 0:
            rrect(img, bx, by, max(10, int(bw * p)), 10, ACCENT, 5)
        s = f"{i} / {self.n} frames  ({p * 100:.0f}%)"
        text(img, s, W // 2 - text_w(s, 0.45) // 2, 555, 0.45, MUTED)
        cv2.imshow(WIN, img)

    def seek(self, i):
        """Jump to frame i."""
        i = int(np.clip(i, 0, self.n - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = self.cap.read()
        if ok:
            self.idx, self.frame = i, fr

    def step(self):
        """Show the next frame while playing."""
        ok, fr = self.cap.read()
        if not ok or self.idx + 1 >= self.n:
            self.playing = False
            return
        self.idx += 1
        self.frame = fr

    def current_decision(self):
        """The decision that is already known at the current frame (None before the contact)."""
        past = [e for e in self.events if e["frame"] <= self.idx]
        return past[-1] if past else None

    def near_event(self, window=6):
        """The contact event if the current frame is within `window` frames of it."""
        for e in self.events:
            if abs(e["frame"] - self.idx) <= window:
                return e
        return None

    def toggle_play(self):
        """Play or pause. Starts again from the beginning at the end of the video."""
        if self.idx >= self.n - 1:
            self.seek(0)
        self.playing = not self.playing

    def flash(self, msg):
        """Show a short message on top of the video."""
        self.toast = (msg, time.time())

    def build_static(self):
        """Draw the parts of the window that never change (header and panel backgrounds)."""
        img = np.full((H, W, 3), BG, np.uint8)
        cv2.rectangle(img, (0, 0), (W, 56), PANEL, -1)
        cv2.line(img, (0, 56), (W, 56), BORDER, 1)
        cv2.circle(img, (34, 28), 11, ACCENT, -1, AA)
        cv2.ellipse(img, (34, 28), (11, 11), 0, 200, 340, BG, 2, AA)
        text(img, "VOLLEYBALL SHADOW REFEREE", 56, 26, 0.62, TEXT, 1, FONT)
        text(img, "Line decision & shadow interference analysis  |  CENG 376", 56, 45, 0.42, MUTED)
        name = os.path.basename(self.path)
        meta = f"{name}   {self.vw}x{self.vh}   {self.fps:.0f} fps   {self.n} frames"
        text(img, meta, W - 16 - text_w(meta, 0.42), 34, 0.42, MUTED)
        rrect(img, VID_X - 2, VID_Y - 2, VID_W + 4, VID_H + 4, PANEL, 10)
        rrect(img, TL_X, TL_Y, TL_W, TL_H, PANEL, 8)
        rrect(img, SB_X, VID_Y - 2, SB_W, H - VID_Y - 14, PANEL, 10)
        return img

    def render(self):
        """Draw the whole window for the current frame."""
        if self.static is None:
            self.static = self.build_static()
        img = self.static.copy()
        self.buttons = []
        res = self.results[self.idx] if self.results else {"ball": None, "lines": []}

        self.draw_video(img, res)
        self.draw_timeline(img)
        self.draw_thumbs(img)
        self.draw_sidebar(img, res)

        msg, t = self.toast
        if msg and time.time() - t < 1.8:
            tw = text_w(msg, 0.5) + 28
            rrect(img, VID_X + VID_W // 2 - tw // 2, VID_Y + 14, tw, 32, (10, 10, 10), 8)
            text(img, msg, VID_X + VID_W // 2 - tw // 2 + 14, VID_Y + 35, 0.5, TEXT)
        return img

    def draw_video(self, img, res):
        """Draw the video with the overlays.

        Court lines, ball, trajectory, the contact marker and the
        "FLOOR CONTACT FRAME" / "NEAR CONTACT" label, plus the play button.
        """
        fr = self.frame.copy()
        sc = max(fr.shape[1] / 900, 1.0)
        lw = max(1, int(2 * sc))

        if self.show["lines"]:
            for x1, y1, x2, y2 in res["lines"]:
                cv2.line(fr, (x1, y1), (x2, y2), CYAN, lw, AA)

        if self.show["trail"]:
            pts = []
            for j in range(max(0, self.idx - 24), self.idx + 1):
                b = self.results[j]["ball"]
                if b:
                    pts.append((j, b[0], b[1]))
            for k in range(1, len(pts)):
                if pts[k][0] - pts[k - 1][0] > 4:
                    continue
                a = k / len(pts)
                col = tuple(int(c * a + 40 * (1 - a)) for c in ACCENT)
                cv2.line(fr, pts[k - 1][1:], pts[k][1:], col, max(1, int(lw * a * 1.5)), AA)

        b = res["ball"]
        if self.show["ball"] and b:
            x, y, r = b
            cv2.circle(fr, (x, y), r + 4, GREEN, lw, AA)
            cv2.line(fr, (x - r - 10, y), (x - r - 2, y), GREEN, lw, AA)
            cv2.line(fr, (x + r + 2, y), (x + r + 10, y), GREEN, lw, AA)
            cv2.putText(fr, "BALL", (x + r + 8, y - r - 4), FONT_S, 0.45 * sc, GREEN, lw, AA)

        ev = self.near_event()
        if self.show["landing"] and ev and b:
            col = DECISION_COLORS.get(ev["decision"], GREY)
            pulse = 6 + int(4 * abs(np.sin(time.time() * 6)))
            cv2.circle(fr, (b[0], b[1]), b[2] + 10 + pulse, col, lw, AA)

        dec = self.current_decision()
        if dec and self.show["landing"]:
            col = DECISION_COLORS.get(dec["decision"], GREY)
            if dec.get("line") is not None:
                x1, y1, x2, y2 = dec["line"]
                cv2.line(fr, (x1, y1), (x2, y2), (255, 0, 255), lw + 2, AA)
            cx, cy, cr = dec["ball"]
            cv2.circle(fr, (cx, cy), cr, col, lw, AA)
            cv2.drawMarker(fr, (cx, cy), col, cv2.MARKER_CROSS, 18, lw, AA)

        out, ox, oy, _ = fit(fr, VID_W, VID_H)
        oh, ow = out.shape[:2]
        img[VID_Y:VID_Y + VID_H, VID_X:VID_X + VID_W] = (8, 8, 8)
        img[VID_Y + oy:VID_Y + oy + oh, VID_X + ox:VID_X + ox + ow] = out

        if ev and ev["frame"] == self.idx:
            tag = "FLOOR CONTACT FRAME"
        elif ev:
            tag = f"NEAR CONTACT  ({self.idx - ev['frame']:+d})"
        else:
            tag = None
        if tag and self.show["landing"]:
            col = DECISION_COLORS.get(ev["decision"], GREY)
            tw = text_w(tag, 0.45) + 22
            rrect(img, VID_X + 12, VID_Y + VID_H - 40, tw, 28, col, 6)
            text(img, tag, VID_X + 23, VID_Y + VID_H - 21, 0.45, (20, 20, 20))
        label = "PAUSE" if self.playing else "PLAY"
        s = f"{label}   {self.speed:g}x"
        bw, bh = text_w(s, 0.5) + 48, 34
        bx, by = VID_X + VID_W - bw - 12, VID_Y + 12
        rrect(img, bx, by, bw, bh, ACCENT if not self.playing else (10, 10, 10), 8)
        ic = (20, 20, 20) if not self.playing else TEXT
        cx, cy = bx + 18, by + bh // 2
        if self.playing:
            cv2.rectangle(img, (cx - 6, cy - 7), (cx - 2, cy + 7), ic, -1)
            cv2.rectangle(img, (cx + 2, cy - 7), (cx + 6, cy + 7), ic, -1)
        else:
            pts = np.array([[cx - 5, cy - 8], [cx - 5, cy + 8], [cx + 8, cy]], np.int32)
            cv2.fillPoly(img, [pts], ic, AA)
        text(img, s, bx + 34, by + 23, 0.5, ic)
        self.buttons.append((bx, by, bw, bh, "playpause"))
        self.buttons.append((VID_X, VID_Y, VID_W, VID_H, "playpause"))

    def draw_timeline(self, img):
        """Timeline: ball detections (green ticks), contact (colored dot) and the current position."""
        x0, x1 = TL_X + 14, TL_X + TL_W - 14
        y = TL_Y + 28
        span = x1 - x0
        n = max(self.n - 1, 1)
        text(img, fmt_time(self.idx / self.fps), TL_X + 14, TL_Y + 16, 0.4, TEXT)
        end = fmt_time((self.n - 1) / self.fps)
        text(img, end, x1 - text_w(end, 0.4), TL_Y + 16, 0.4, MUTED)
        lab = "ball detected"
        lx = TL_X + TL_W // 2 - 80
        cv2.rectangle(img, (lx, TL_Y + 8), (lx + 10, TL_Y + 14), GREEN, -1)
        text(img, lab, lx + 16, TL_Y + 15, 0.38, MUTED)
        cv2.circle(img, (lx + 130, TL_Y + 11), 4, AMBER, -1, AA)
        text(img, "floor contact", lx + 140, TL_Y + 15, 0.38, MUTED)

        rrect(img, x0, y - 3, span, 6, PANEL_2, 3)
        for i, r in enumerate(self.results):
            if r["ball"]:
                px = x0 + int(span * i / n)
                cv2.line(img, (px, y - 3), (px, y + 2), (70, 140, 50), 1)
        px = x0 + int(span * self.idx / n)
        rrect(img, x0, y - 3, max(6, px - x0), 6, ACCENT, 3)
        for e in self.events:
            ex = x0 + int(span * e["frame"] / n)
            col = DECISION_COLORS.get(e["decision"], GREY)
            cv2.circle(img, (ex, y), 6, col, -1, AA)
            cv2.circle(img, (ex, y), 6, BG, 1, AA)
        cv2.circle(img, (px, y), 8, TEXT, -1, AA)
        cv2.circle(img, (px, y), 3, ACCENT, -1, AA)
        self.buttons.append((x0 - 8, TL_Y, span + 16, TL_H, "timeline"))

    def draw_thumbs(self, img):
        """The three small panels: ball mask, shadow mask and ball height chart."""
        mask, shadow = processing.debug_views(self.frame)
        tw = (VID_W - 2 * 12) // 3
        panels = [("HSV MASK  (ball)", cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)),
                  ("SHADOW MASK", cv2.cvtColor(shadow, cv2.COLOR_GRAY2BGR)),
                  ("BALL HEIGHT IN IMAGE", None)]
        for k, (title, view) in enumerate(panels):
            x = VID_X + k * (tw + 12)
            rrect(img, x, TH_Y, tw, TH_H, PANEL, 8)
            text(img, title, x + 10, TH_Y + 18, 0.4, MUTED)
            ix, iy, iw, ih = x + 8, TH_Y + 26, tw - 16, TH_H - 34
            if view is not None:
                if k == 0:
                    view[mask > 0] = (60, 190, 250)
                else:
                    view[shadow > 0] = (200, 120, 170)
                v, ox, oy, _ = fit(view, iw, ih)
                img[iy:iy + ih, ix:ix + iw] = (10, 10, 10)
                img[iy + oy:iy + oy + v.shape[0], ix + ox:ix + ox + v.shape[1]] = v
            else:
                self.draw_height_chart(img, ix, iy, iw, ih)

    def draw_height_chart(self, img, x, y, w, h):
        """Ball y position over time. The colored vertical line is the contact frame."""
        img[y:y + h, x:x + w] = (14, 12, 10)
        n = max(self.n - 1, 1)
        for gy in (0.25, 0.5, 0.75):
            yy = y + int(h * gy)
            cv2.line(img, (x, yy), (x + w, yy), (36, 32, 30), 1)
        prev = None
        for i, r in enumerate(self.results):
            b = r["ball"]
            if not b:
                prev = None
                continue
            pt = (x + int(w * i / n), y + int(h * b[1] / self.vh))
            col = ACCENT if i <= self.idx else (90, 80, 72)
            if prev and i - prev[0] <= 4:
                cv2.line(img, prev[1], pt, col, 1, AA)
            prev = (i, pt)
        for e in self.events:
            ex = x + int(w * e["frame"] / n)
            cv2.line(img, (ex, y), (ex, y + h), DECISION_COLORS.get(e["decision"], GREY), 1)
        cx = x + int(w * self.idx / n)
        cv2.line(img, (cx, y), (cx, y + h), TEXT, 1)
        text(img, "top", x + w - 26, y + 12, 0.33, MUTED)
        text(img, "floor", x + w - 34, y + h - 5, 0.33, MUTED)

    def draw_sidebar(self, img, res):
        """Right panel: decision, frame info, pipeline steps, video buttons, overlays and keys."""
        x = SB_X + 18
        y = VID_Y + 28
        w = SB_W - 36

        text(img, "DECISION", x, y, 0.42, MUTED)
        ev = self.current_decision()
        dec = ev["decision"] if ev else None
        col = DECISION_COLORS.get(dec, GREY)
        rrect(img, x, y + 10, w, 96, col, 10)
        label = dec if dec else "TRACKING"
        sc = 1.25 if len(label) < 8 else 1.0
        text(img, label, x + w // 2 - text_w(label, sc, 2, FONT) // 2, y + 64, sc, (20, 20, 20), 2, FONT)
        if ev:
            sub = f"contact frame {ev['frame']}  -  {ev['reason']}"
        elif self.events or self.idx < self.n - 1:
            sub = "waiting for floor contact"
        else:
            sub = "no floor contact found"
        while text_w(sub, 0.38) > w - 16:
            sub = sub[:-2]
        text(img, sub, x + w // 2 - text_w(sub, 0.38) // 2, y + 92, 0.38, (30, 30, 30))
        y += 128

        text(img, "FRAME INFO", x, y, 0.42, MUTED)
        y += 8
        b = res["ball"]
        shadow = res.get("shadow")
        rows = [("Frame", f"{self.idx} / {self.n - 1}", TEXT),
                ("Ball", f"({b[0]}, {b[1]})  r={b[2]}" if b else "not detected", TEXT if b else RED),
                ("Shadow near ball", f"{shadow:.0f}%" if shadow is not None else "-",
                 AMBER if shadow is not None and shadow >= processing.SHADOW_THRESHOLD else TEXT),
                ("Court lines", f"{len(res['lines'])} segments", TEXT if res["lines"] else RED)]
        if self.expected:
            if ev is None:
                rows.append(("Expected (labels.csv)", self.expected, TEXT))
            elif ev["decision"] == self.expected:
                rows.append(("Expected (labels.csv)", f"{self.expected}  - MATCH", GREEN))
            else:
                rows.append(("Expected (labels.csv)", f"{self.expected}  - MISMATCH", RED))
        else:
            rows.append(("Expected (labels.csv)", "not labeled", MUTED))
        for k, v, c in rows:
            y += 22
            text(img, k, x, y, 0.45, MUTED)
            text(img, v, x + w - text_w(v, 0.45), y, 0.45, c)
        y += 26

        text(img, "PIPELINE", x, y, 0.42, MUTED)
        y += 12
        steps = [("01", "VIDEO", self.frame is not None),
                 ("02", "BALL", b is not None),
                 ("03", "LINES", len(res["lines"]) > 0),
                 ("04", "TRACK", self.idx > 0 and any(r["ball"] for r in self.results[max(0, self.idx - 10):self.idx + 1])),
                 ("05", "DECIDE", ev is not None)]
        sw = (w - 4 * 6) // 5
        for i, (num, name, ok) in enumerate(steps):
            sx = x + i * (sw + 6)
            rrect(img, sx, y, sw, 46, PANEL_2 if not ok else (60, 80, 50), 6)
            cv2.circle(img, (sx + sw - 9, y + 9), 4, GREEN if ok else GREY, -1, AA)
            text(img, num, sx + 7, y + 17, 0.38, MUTED)
            text(img, name, sx + sw // 2 - text_w(name, 0.36) // 2, y + 36, 0.36, TEXT)
        y += 66

        text(img, "VIDEOS", x, y, 0.42, MUTED)
        cur_cat = self.category(self.path)
        y += 10
        cats = [("IN", GREEN), ("OUT", RED), ("UNCERTAIN", AMBER)]
        cw = (w - 2 * 6) // 3
        for i, (cat, c) in enumerate(cats):
            bx = x + i * (cw + 6)
            on = cat == cur_cat
            n_cat = len(self.videos_of(cat))
            rrect(img, bx, y, cw, 32, c if on else PANEL_2, 6)
            if not on:
                rrect(img, bx, y, cw, 32, c, 6, fill=False)
            lab = f"{cat} ({n_cat})"
            sc = 0.42 if text_w(lab, 0.42) < cw - 8 else 0.36
            text(img, lab, bx + cw // 2 - text_w(lab, sc) // 2, y + 21, sc, (20, 20, 20) if on else TEXT)
            self.buttons.append((bx, y, cw, 32, "cat:" + cat))
        y += 38
        vids = self.videos_of(cur_cat) if cur_cat else self.videos_in_folder()
        cur = os.path.abspath(self.path)
        pos = f"{vids.index(cur) + 1}/{len(vids)}" if cur in vids else ""
        rrect(img, x, y, 30, 26, PANEL_2, 6)
        rrect(img, x + w - 30, y, 30, 26, PANEL_2, 6)
        cv2.fillPoly(img, [np.array([[x + 19, y + 6], [x + 19, y + 20], [x + 10, y + 13]], np.int32)], TEXT, AA)
        cv2.fillPoly(img, [np.array([[x + w - 19, y + 6], [x + w - 19, y + 20], [x + w - 10, y + 13]], np.int32)], TEXT, AA)
        self.buttons.append((x, y, 30, 26, "vid:prev"))
        self.buttons.append((x + w - 30, y, 30, 26, "vid:next"))
        name = f"{os.path.basename(self.path)}   {pos}"
        text(img, name, x + w // 2 - text_w(name, 0.42) // 2, y + 18, 0.42, TEXT)
        y += 44

        text(img, "OVERLAYS", x, y, 0.42, MUTED)
        y += 10
        toggles = [("1", "lines", "Court lines", CYAN), ("2", "ball", "Ball", GREEN),
                   ("3", "trail", "Trail", ACCENT), ("4", "landing", "Contact", AMBER)]
        bw = (w - 8) // 2
        for i, (key, name, label, c) in enumerate(toggles):
            bx = x + (i % 2) * (bw + 8)
            by = y + (i // 2) * 36
            on = self.show[name]
            rrect(img, bx, by, bw, 30, PANEL_2 if on else PANEL, 6)
            rrect(img, bx, by, bw, 30, c if on else BORDER, 6, fill=False)
            cv2.circle(img, (bx + 14, by + 15), 5, c if on else GREY, -1 if on else 1, AA)
            text(img, label, bx + 26, by + 20, 0.42, TEXT if on else MUTED)
            text(img, key, bx + bw - 16, by + 20, 0.38, MUTED)
            self.buttons.append((bx, by, bw, 30, name))
        y += 2 * 36 + 16

        text(img, "KEYS", x, y, 0.42, MUTED)
        for i, line in enumerate(["SPACE play   A/D frame   J/L contact",
                                  "N/P video   +/- speed   S screenshot   Q quit"]):
            text(img, line, x, y + 20 + i * 18, 0.37, MUTED)

    def on_mouse(self, event, mx, my, flags, _):
        """Mouse clicks: buttons, play/pause, overlay toggles and dragging on the timeline."""
        dragging = event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON
        if event != cv2.EVENT_LBUTTONDOWN and not dragging:
            return
        for bx, by, bw, bh, key in self.buttons:
            if bx <= mx <= bx + bw and by <= my <= by + bh:
                if key.startswith(("cat:", "vid:")):
                    if event == cv2.EVENT_LBUTTONDOWN:
                        self.pending = key
                elif key == "playpause":
                    if event == cv2.EVENT_LBUTTONDOWN:
                        self.toggle_play()
                elif key == "timeline":
                    p = (mx - (TL_X + 14)) / (TL_W - 28)
                    self.seek(round(np.clip(p, 0, 1) * (self.n - 1)))
                elif event == cv2.EVENT_LBUTTONDOWN:
                    self.show[key] = not self.show[key]
                return

    def on_key(self, k):
        """Keyboard shortcuts (see the KEYS section in the sidebar)."""
        if k in (ord("q"), 27):
            self.running = False
        elif k == ord(" "):
            self.toggle_play()
        elif k == ord("d"):
            self.playing = False
            self.seek(self.idx + 1)
        elif k == ord("a"):
            self.playing = False
            self.seek(self.idx - 1)
        elif k == ord("l"):
            nxt = [e["frame"] for e in self.events if e["frame"] > self.idx]
            if nxt:
                self.playing = False
                self.seek(nxt[0])
            else:
                self.flash("No contact after this frame")
        elif k == ord("j"):
            prv = [e["frame"] for e in self.events if e["frame"] < self.idx]
            if prv:
                self.playing = False
                self.seek(prv[-1])
            else:
                self.flash("No contact before this frame")
        elif k in (ord("+"), ord("=")):
            self.speed = min(self.speed * 2, 4)
            self.flash(f"Speed {self.speed:g}x")
        elif k == ord("-"):
            self.speed = max(self.speed / 2, 0.125)
            self.flash(f"Speed {self.speed:g}x")
        elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
            name = ["lines", "ball", "trail", "landing"][k - ord("1")]
            self.show[name] = not self.show[name]
        elif k == ord("s"):
            folder = os.path.join(HERE, "screenshots")
            os.makedirs(folder, exist_ok=True)
            name = os.path.splitext(os.path.basename(self.path))[0]
            p = os.path.join(folder, f"{name}_frame{self.idx:03d}.png")
            cv2.imwrite(p, self.render())
            self.flash(f"Saved screenshots/{os.path.basename(p)}")
        elif k == ord("n"):
            self.switch_video(+1)
        elif k == ord("p"):
            self.switch_video(-1)

    def run(self):
        """Analyze the first video, then keep drawing the window and handling input until it is closed."""
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        self.analyze()
        cv2.setMouseCallback(WIN, self.on_mouse)
        while self.running:
            t0 = time.time()
            cv2.imshow(WIN, self.render())
            if self.playing:
                self.step()
            budget = 1.0 / (self.fps * self.speed) if self.playing else 1 / 30
            wait = max(1, int((budget - (time.time() - t0)) * 1000))
            k = cv2.waitKey(wait) & 0xFF
            if k != 255:
                self.on_key(k)
            if self.pending:
                action, self.pending = self.pending, None
                if action.startswith("cat:"):
                    self.pick_category(action[4:])
                else:
                    self.step_in_category(+1 if action == "vid:next" else -1)
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "videos", "volleyball_in.mp4")
    App(video).run()
