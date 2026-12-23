"""Development step: ball detection and tracking on its own.

HSV color mask for the yellow ball, morphological cleaning, contour filtering
and nearest-neighbour tracking. The blue line is the ball's trajectory.
"""

import cv2
import numpy as np

video = cv2.VideoCapture("videos/volleyball.mp4")

if not video.isOpened():
    print("Video could not be opened!")
    exit()

points = []
previous_center = None

while True:
    success, frame = video.read()

    if not success:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Yellow range in HSV
    lower_color = np.array([15, 80, 80])
    upper_color = np.array([40, 255, 255])

    mask = cv2.inRange(hsv, lower_color, upper_color)

    # Opening removes small noise, closing fills small holes in the ball
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Keep contours that have a ball-like size
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if 50 < area < 2000:
            (x, y), radius = cv2.minEnclosingCircle(contour)

            if 5 < radius < 40:
                center = (int(x), int(y))
                candidates.append((center, int(radius)))

    ball_center = None
    ball_radius = None

    if candidates:
        # First detection: the biggest candidate. Later: the one closest to the last position.
        if previous_center is None:
            ball_center, ball_radius = max(
                candidates,
                key=lambda item: item[1]
            )
        else:
            ball_center, ball_radius = min(
                candidates,
                key=lambda item:
                (item[0][0] - previous_center[0]) ** 2
                + (item[0][1] - previous_center[1]) ** 2
            )

        distance = 0

        if previous_center is not None:
            distance = np.sqrt(
                (ball_center[0] - previous_center[0]) ** 2
                + (ball_center[1] - previous_center[1]) ** 2
            )

        # Ignore sudden jumps (probably a wrong object)
        if previous_center is None or distance < 100:
            points.append(ball_center)
            previous_center = ball_center

            cv2.circle(
                frame,
                ball_center,
                ball_radius,
                (0, 255, 0),
                2
            )

    # Draw the trajectory
    for i in range(1, len(points)):
        cv2.line(
            frame,
            points[i - 1],
            points[i],
            (255, 0, 0),
            2
        )

    cv2.imshow("Ball Tracking", frame)
    cv2.imshow("Ball Mask", mask)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
