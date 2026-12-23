"""Main referee program.

Finds the ball and the court line in every frame, detects the frame where the
ball hits the floor and decides IN, OUT or UNCERTAIN at that frame.

Usage:
    python decision.py videos/in_01.mp4
    python decision.py videos/in_01.mp4 --save result.mp4
    python decision.py videos/in_01.mp4 --headless --log frames.csv
"""

import argparse
import csv

import cv2
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument("video", nargs="?", default="videos/volleyball_in.mp4")
parser.add_argument("--save", help="write the annotated video to this file")
parser.add_argument("--headless", action="store_true", help="do not open windows")
parser.add_argument("--log", help="write per-frame ball positions to this csv file")
args = parser.parse_args()

# HSV range of the yellow ball (OpenCV hue goes from 0 to 179)
BALL_LOWER = np.array([15, 80, 80])
BALL_UPPER = np.array([40, 255, 255])

# Pixels darker than V = 70 are counted as shadow
SHADOW_LOWER = np.array([0, 0, 0])
SHADOW_UPPER = np.array([180, 255, 70])

# Court lines are searched only below 65% of the frame height.
# Only long segments that are close to horizontal are kept.
LINE_ROI_TOP = 0.65
MIN_LINE_LENGTH = 120
MAX_LINE_ANGLE = 30

# Tracking: a ball that moves more than this between two frames is rejected
MAX_JUMP = 100
TRAIL_LENGTH = 25

# Decision thresholds: extra pixels around the line, and percent of shadow
UNCERTAINTY_MARGIN = 5
SHADOW_THRESHOLD = 35.0


# A point inside the court (as width and height ratios).
# It tells which side of the line is IN.
COURT_POINT = (0.50, 0.72)

video = cv2.VideoCapture(args.video)

if not video.isOpened():
    print("Video could not be opened!")
    exit()

# Opening removes small noise, closing fills small holes
kernel = np.ones((5, 5), np.uint8)

# State kept between frames
points = []
history = []
final_decision = None
contact_info = None
writer = None
frame_index = -1


def point_to_segment_distance(px, py, x1, y1, x2, y2):
    """Shortest distance from point (px, py) to the segment (x1, y1)-(x2, y2).

    The point is projected onto the segment. t is clamped to [0, 1], so the
    closest point never goes past the ends of the segment.
    """
    dx = x2 - x1
    dy = y2 - y1
    length_sq = dx * dx + dy * dy

    if length_sq == 0:
        return float(np.hypot(px - x1, py - y1))

    t = ((px - x1) * dx + (py - y1) * dy) / length_sq
    t = max(0.0, min(1.0, t))

    closest_x = x1 + t * dx
    closest_y = y1 + t * dy

    return float(np.hypot(px - closest_x, py - closest_y))


def line_side(px, py, x1, y1, x2, y2):
    """Tells which side of the line the point is on.

    This is a cross product: the result is positive on one side, negative on the
    other side and 0 exactly on the line.
    """
    return (
        (x2 - x1) * (py - y1)
        - (y2 - y1) * (px - x1)
    )


def detect_ball(hsv, last_point):
    """Find the ball in an HSV frame.

    Yellow pixels are masked and cleaned with opening and closing. Contours with a
    ball-like area and radius become candidates. If we know where the ball was in
    the previous frame, the closest candidate is taken.

    Returns ((x, y, radius) or None, mask).
    """
    mask = cv2.inRange(hsv, BALL_LOWER, BALL_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if 50 < area < 2500:
            (x, y), radius = cv2.minEnclosingCircle(contour)

            if 5 < radius < 40:
                candidates.append((area, int(x), int(y), int(radius)))

    if not candidates:
        return None, mask

    # No previous position: take the biggest candidate
    if last_point is None:

        ball = max(candidates, key=lambda c: c[0])
    else:

        # Otherwise take the candidate closest to the last position
        lx, ly = last_point
        ball = min(candidates, key=lambda c: (c[1] - lx) ** 2 + (c[2] - ly) ** 2)


        # A sudden jump is probably a wrong object
        if np.hypot(ball[1] - lx, ball[2] - ly) > MAX_JUMP:
            return None, mask

    return ball[1:], mask


def detect_court_lines(frame):
    """Find court line segments with Canny edges and the Hough transform.

    Only the lower part of the frame is searched. Short segments and segments
    steeper than MAX_LINE_ANGLE are thrown away.

    Returns a list of (x1, y1, x2, y2).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    height, width = frame.shape[:2]

    roi_mask = np.zeros_like(edges)
    roi_mask[int(height * LINE_ROI_TOP):height, :] = 255
    court_edges = cv2.bitwise_and(edges, roi_mask)

    lines = cv2.HoughLinesP(
        court_edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=100,
        maxLineGap=30
    )

    detected = []

    if lines is None:
        return detected

    for line in lines:

        # flatten() works for both OpenCV 4 and OpenCV 5 output.
        # int() prevents overflow in the line_side multiplication.
        x1, y1, x2, y2 = (int(v) for v in np.array(line).flatten()[:4])

        dx = x2 - x1
        dy = y2 - y1

        angle = abs(np.degrees(np.arctan2(dy, dx)))
        angle = min(angle, 180 - angle)

        if np.hypot(dx, dy) < MIN_LINE_LENGTH or angle > MAX_LINE_ANGLE:
            continue

        detected.append((x1, y1, x2, y2))

    return detected


def shadow_percentage_around(shadow_mask, x, y, radius):
    """Percentage of shadow pixels in a square box around the ball.

    Returns (percent, box).
    """
    height, width = shadow_mask.shape[:2]
    roi_size = max(radius * 3, 25)

    x1 = max(0, x - roi_size)
    y1 = max(0, y - roi_size)
    x2 = min(width, x + roi_size)
    y2 = min(height, y + roi_size)

    roi = shadow_mask[y1:y2, x1:x2]

    if roi.size == 0:
        return 0.0, (x1, y1, x2, y2)

    return cv2.countNonZero(roi) / roi.size * 100, (x1, y1, x2, y2)


def decide(x, y, radius, lines, shadow_pct, width, height):
    """Decide IN / OUT / UNCERTAIN for one ball position.

    Rules, in this order:
    1. Too much shadow around the ball -> UNCERTAIN
    2. The ball touches the nearest line -> IN (the line belongs to the court)
    3. The ball is only a few pixels away from touching -> UNCERTAIN
    4. Otherwise IN if the ball is on the same side of the line as COURT_POINT,
       OUT if it is on the other side.

    Returns (decision, nearest_line).
    """
    if not lines:
        return None, None

    nearest_line = min(
        lines,
        key=lambda l: point_to_segment_distance(x, y, *l)
    )
    distance = point_to_segment_distance(x, y, *nearest_line)

    if shadow_pct >= SHADOW_THRESHOLD:
        return "UNCERTAIN", nearest_line

    if distance <= radius:
        return "IN", nearest_line

    if distance <= radius + UNCERTAINTY_MARGIN:
        return "UNCERTAIN", nearest_line

    ref_x = int(width * COURT_POINT[0])
    ref_y = int(height * COURT_POINT[1])

    ball_side = line_side(x, y, *nearest_line)
    court_side = line_side(ref_x, ref_y, *nearest_line)

    if ball_side * court_side > 0:
        return "IN", nearest_line

    return "OUT", nearest_line


def find_contact(history):
    """Find the frame where the ball hits the floor (temporal analysis).

    In image coordinates y grows downwards. While the ball falls its y increases,
    after the bounce it decreases, so the contact is a local maximum of y.
    We look at the last 8 detections and check that the middle one has the
    largest y, and that the ball moved at least 3 px down before it and 3 px up
    after it.
    """
    if len(history) < 8:
        return None

    window = history[-8:]
    ys = [h["y"] for h in window]
    k = 4

    is_peak = ys[k] == max(ys)
    went_down = ys[k] - ys[0] > 3
    went_up = ys[k] - ys[-1] > 3

    if is_peak and went_down and went_up:
        return window[k]

    return None


COLORS = {
    "IN": (0, 255, 0),
    "OUT": (0, 0, 255),
    "UNCERTAIN": (0, 255, 255),
}

# Main loop: process the video frame by frame
while True:
    success, frame = video.read()

    if not success:
        break

    frame_index += 1
    height, width = frame.shape[:2]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


    # 1) Shadow mask of the whole frame
    shadow_mask = cv2.inRange(hsv, SHADOW_LOWER, SHADOW_UPPER)
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel)
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel)


    # 2) Court lines
    detected_lines = detect_court_lines(frame)

    for (x1, y1, x2, y2) in detected_lines:
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)


    # 3) Ball
    last_point = points[-1] if points else None
    ball, mask = detect_ball(hsv, last_point)

    if ball is not None:
        x, y, radius = ball

        points.append((x, y))
        if len(points) > TRAIL_LENGTH:
            points.pop(0)

        cv2.circle(frame, (x, y), radius, (0, 255, 0), 3)
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

        # 4) Shadow around the ball and the decision for this frame
        shadow_pct, box = shadow_percentage_around(shadow_mask, x, y, radius)
        cv2.rectangle(frame, box[:2], box[2:], (255, 255, 255), 1)

        decision, line = decide(x, y, radius, detected_lines, shadow_pct, width, height)

        history.append({
            "frame": frame_index,
            "x": x,
            "y": y,
            "radius": radius,
            "shadow": shadow_pct,
            "decision": decision,
            "line": line,
        })


        # 5) The first floor contact gives the final decision
        if final_decision is None:
            contact = find_contact(history)

            if contact is not None and contact["decision"] is not None:
                final_decision = contact["decision"]
                contact_info = contact
                print(
                    f"Contact at frame {contact['frame']}: {final_decision} "
                    f"(shadow {contact['shadow']:.1f}%)"
                )

    for i in range(1, len(points)):
        cv2.line(frame, points[i - 1], points[i], (255, 0, 0), 2)


    # Draw the result on the frame
    if final_decision is None:
        cv2.putText(frame, "TRACKING...", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    else:
        c = contact_info
        color = COLORS[final_decision]


        if c["line"] is not None:
            x1, y1, x2, y2 = c["line"]
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 4)

        cv2.circle(frame, (c["x"], c["y"]), c["radius"], color, 2)
        cv2.drawMarker(frame, (c["x"], c["y"]), color, cv2.MARKER_CROSS, 20, 2)

        cv2.putText(frame, f"CONTACT FRAME {c['frame']}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, final_decision, (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 4)
        cv2.putText(frame, f"SHADOW: {c['shadow']:.1f}%", (30, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if c["shadow"] >= SHADOW_THRESHOLD:
            cv2.putText(frame, "SHADOW INTERFERENCE", (30, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)


    # Save and/or show the frame
    if args.save:
        if writer is None:
            fps = video.get(cv2.CAP_PROP_FPS) or 30
            writer = cv2.VideoWriter(
                args.save,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )
        writer.write(frame)

    if not args.headless:
        cv2.imshow("Decision Analysis", frame)
        cv2.imshow("Ball Mask", mask)
        cv2.imshow("Shadow Mask", shadow_mask)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

# Optional: write the ball position of every frame to a csv file (used by evaluate.py)
if args.log:
    with open(args.log, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "radius", "shadow", "decision", "contact"])
        contact_frame = contact_info["frame"] if contact_info else -1
        for h in history:
            w.writerow([h["frame"], h["x"], h["y"], h["radius"], f"{h['shadow']:.1f}",
                        h["decision"] or "", int(h["frame"] == contact_frame)])

if final_decision is None:
    print("No floor contact found.")

if not args.headless:
    cv2.waitKey(0)

video.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
