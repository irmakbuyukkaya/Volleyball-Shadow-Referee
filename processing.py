"""
processing.py  --  connects the UI (ui.py) to the team's algorithm in decision.py.

CENG 376 term project  --  Nilsu Aygül & Irmak Büyükkaya

decision.py is a script (it opens a video as soon as it runs), so it cannot be
imported directly. Instead, this file reads decision.py, takes only its
settings (BALL_LOWER, SHADOW_THRESHOLD, ...) and its functions (detect_ball,
detect_court_lines, decide, find_contact, ...) and uses them as they are.
If someone changes a threshold or a function in decision.py, the UI picks up
the change automatically. Nothing in decision.py has to be edited.

The UI uses four things from here:
    reset()                       -> call before analysing a new video
    analyze_frame(frame)  -> dict  -> one call per frame, in order
    debug_views(frame)    -> (ball_mask, shadow_mask)
    find_events(results, fps)     -> [ {frame, decision, reason, ...} ]
"""

import ast
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DECISION_FILE = os.path.join(HERE, "decision.py")


def _load_decision_module(path):
    """Run only the constant assignments and function definitions of decision.py."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)

    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            # UPPERCASE settings, the COLORS table and the morphology kernel
            if names and all(n.isupper() or n == "kernel" for n in names):
                keep.append(node)

    module = ast.Module(body=keep, type_ignores=[])
    namespace = {"__name__": "decision_core", "__file__": path}
    exec(compile(module, path, "exec"), namespace)

    needed = ["detect_ball", "detect_court_lines", "shadow_percentage_around",
              "decide", "find_contact", "SHADOW_LOWER", "SHADOW_UPPER", "kernel"]
    missing = [n for n in needed if n not in namespace]
    if missing:
        raise RuntimeError(f"decision.py is missing: {', '.join(missing)}")
    return namespace


D = _load_decision_module(DECISION_FILE)

SHADOW_THRESHOLD = D.get("SHADOW_THRESHOLD", 35.0)
TRAIL_LENGTH = D.get("TRAIL_LENGTH", 25)

# ------------------------------------------------------------------ state
# decision.py processes frames in order and remembers the last ball position
# and the history; the same state is kept here.
_state = {}


def reset():
    _state.clear()
    _state.update(frame_index=-1, points=[], history=[], contact=None)


reset()


def _shadow_mask(hsv):
    m = cv2.inRange(hsv, D["SHADOW_LOWER"], D["SHADOW_UPPER"])
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, D["kernel"])
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, D["kernel"])


def analyze_frame(frame):
    """
    Same steps, same order as the main loop of decision.py.
    Returns:
        ball      (x, y, r) or None
        lines     detected court line segments
        shadow    shadow % around the ball (None if no ball)
        decision  this frame's IN/OUT/UNCERTAIN (None if no ball/line)
        line      the line used for the decision
    """
    s = _state
    s["frame_index"] += 1
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    shadow_mask = _shadow_mask(hsv)
    lines = D["detect_court_lines"](frame)

    last_point = s["points"][-1] if s["points"] else None
    ball, _ = D["detect_ball"](hsv, last_point)

    out = {"ball": None, "lines": lines, "shadow": None, "decision": None, "line": None}
    if ball is None:
        return out

    x, y, radius = (int(v) for v in ball)
    s["points"].append((x, y))
    if len(s["points"]) > TRAIL_LENGTH:
        s["points"].pop(0)

    shadow_pct, _ = D["shadow_percentage_around"](shadow_mask, x, y, radius)
    decision, line = D["decide"](x, y, radius, lines, shadow_pct, width, height)

    s["history"].append({"frame": s["frame_index"], "x": x, "y": y, "radius": radius,
                         "shadow": shadow_pct, "decision": decision, "line": line})

    if s["contact"] is None:
        c = D["find_contact"](s["history"])
        if c is not None and c["decision"] is not None:
            s["contact"] = dict(c)

    out.update(ball=(x, y, radius), shadow=shadow_pct, decision=decision, line=line)
    return out


def debug_views(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    _, ball_mask = D["detect_ball"](hsv, None)
    return ball_mask, _shadow_mask(hsv)


def find_events(results, fps):
    """The floor contact found by decision.py's find_contact (at most one)."""
    c = _state["contact"]
    if c is None:
        return []
    interference = c["shadow"] >= SHADOW_THRESHOLD
    reason = f"shadow {c['shadow']:.0f}%" + ("  - interference" if interference else "")
    return [{"frame": c["frame"], "decision": c["decision"], "reason": reason,
             "shadow": c["shadow"], "line": c["line"], "ball": (c["x"], c["y"], c["radius"]),
             "interference": interference}]
