# CENG 376 term project -- Nilsu Aygül & Irmak Büyükkaya

"""Bridge between ui.py and decision.py.

ui.py calls analyze_frame() for every frame. The detection and decision
functions themselves come from decision.py, so the interface and the
command-line program always use the same algorithm.
"""

import ast
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DECISION_FILE = os.path.join(HERE, "decision.py")

def _load_decision_module(path):
    """Load the functions and settings of decision.py without running its video loop.

    decision.py is a script, so a normal import would start processing a video.
    Instead we parse it and keep only the imports, the functions and the
    UPPERCASE settings (plus kernel), and run only that part.
    """
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)

    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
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

_state = {}

def reset():
    """Clear the tracking state before a new video is analyzed."""
    _state.clear()
    _state.update(frame_index=-1, points=[], history=[], contact=None)

reset()

def _shadow_mask(hsv):
    """Shadow mask of a frame, built the same way as in decision.py."""
    m = cv2.inRange(hsv, D["SHADOW_LOWER"], D["SHADOW_UPPER"])
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, D["kernel"])
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, D["kernel"])

def analyze_frame(frame):
    """Analyze one frame with the decision.py functions and update the tracking state.

    Returns a dict with the ball, the lines, the shadow percentage and the
    decision for this frame.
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
    """Ball mask and shadow mask of a frame, for the small panels in the UI."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    _, ball_mask = D["detect_ball"](hsv, None)
    return ball_mask, _shadow_mask(hsv)

def find_events(results, fps):
    """Return the floor-contact event as a list (empty if no contact was found).

    The event holds the frame, the decision, the shadow percentage, the line used
    and the ball position.
    """
    c = _state["contact"]
    if c is None:
        return []
    interference = c["shadow"] >= SHADOW_THRESHOLD
    reason = f"shadow {c['shadow']:.0f}%" + ("  - interference" if interference else "")
    return [{"frame": c["frame"], "decision": c["decision"], "reason": reason,
             "shadow": c["shadow"], "line": c["line"], "ball": (c["x"], c["y"], c["radius"]),
             "interference": interference}]
