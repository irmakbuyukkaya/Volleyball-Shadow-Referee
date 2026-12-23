"""Development step: court line detection on its own.

Canny edges in the lower part of the frame, then the probabilistic Hough
transform. Only long and nearly horizontal lines are drawn.
"""

import cv2
import numpy as np

video = cv2.VideoCapture("videos/volleyball.mp4")

if not video.isOpened():
    print("Video could not be opened!")
    exit()

while True:
    success, frame = video.read()

    if not success:
        break

    # Edges: grayscale -> blur (less noise) -> Canny
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)

    height, width = edges.shape

    # Region of interest: only the lower part of the frame, where the court line is
    mask = np.zeros_like(edges)

    polygon = np.array([
        [
            (0, int(height * 0.63)),
            (width, int(height * 0.63)),
            (width, height),
            (0, height)
        ]
    ], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)

    roi_edges = cv2.bitwise_and(edges, mask)

    # Hough transform turns edge pixels into line segments
    lines = cv2.HoughLinesP(
        roi_edges,
        1,
        np.pi / 180,
        threshold=60,
        minLineLength=100,
        maxLineGap=20
    )

    result = frame.copy()

    if lines is not None:
        for line in lines:
            values = np.array(line).flatten()

            if len(values) < 4:
                continue

            x1, y1, x2, y2 = values[:4]

            dx = x2 - x1
            dy = y2 - y1

            length = np.sqrt(dx * dx + dy * dy)

            if dx == 0:
                continue

            angle = abs(np.degrees(np.arctan2(dy, dx)))

            # Keep long segments that are close to horizontal
            if length > 120 and angle < 25:
                cv2.line(
                    result,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

    cv2.imshow("Court Line Detection", result)
    cv2.imshow("Court ROI Edges", roi_edges)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
