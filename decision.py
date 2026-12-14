import cv2
import numpy as np

video = cv2.VideoCapture("videos/volleyball.mp4")

if not video.isOpened():
    print("Video could not be opened!")
    exit()

points = []


def point_to_line_distance(px, py, x1, y1, x2, y2):
    """Distance between a point and an infinite line."""

    denominator = np.sqrt(
        (y2 - y1) ** 2 +
        (x2 - x1) ** 2
    )

    if denominator == 0:
        return float("inf")

    numerator = abs(
        (y2 - y1) * px
        - (x2 - x1) * py
        + x2 * y1
        - y2 * x1
    )

    return numerator / denominator


def line_side(px, py, x1, y1, x2, y2):
    """Returns which side of a line the point is on."""

    return (
        (x2 - x1) * (py - y1)
        - (y2 - y1) * (px - x1)
    )


while True:
    success, frame = video.read()

    if not success:
        break

    # -------------------------
    # BALL DETECTION
    # -------------------------

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    lower_color = np.array([15, 80, 80])
    upper_color = np.array([40, 255, 255])

    mask = cv2.inRange(
        hsv,
        lower_color,
        upper_color
    )

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # -------------------------
    # SHADOW DETECTION
    # -------------------------

    shadow_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 0]),
        np.array([180, 255, 70])
    )

    shadow_mask = cv2.morphologyEx(
        shadow_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    shadow_mask = cv2.morphologyEx(
        shadow_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # -------------------------
    # COURT LINE DETECTION
    # -------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    height, width = frame.shape[:2]

    roi_mask = np.zeros_like(edges)

    roi_mask[
        int(height * 0.65):height,
        :
    ] = 255

    court_edges = cv2.bitwise_and(
        edges,
        roi_mask
    )

    # -------------------------
    # HOUGH LINE DETECTION
    # -------------------------

    lines = cv2.HoughLinesP(
        court_edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=100,
        maxLineGap=30
    )

    detected_lines = []

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line

            detected_lines.append(
                (x1, y1, x2, y2)
            )

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 255, 0),
                2
            )

    # -------------------------
    # FIND BALL CONTOURS
    # -------------------------

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if 50 < area < 2500:

            (x, y), radius = cv2.minEnclosingCircle(
                contour
            )

            if 5 < radius < 40:

                candidates.append(
                    (
                        area,
                        int(x),
                        int(y),
                        int(radius)
                    )
                )

    # -------------------------
    # SELECT BALL
    # -------------------------

    if candidates:

        if points:

            last_x, last_y = points[-1]

            candidates.sort(
                key=lambda c:
                (c[1] - last_x) ** 2
                + (c[2] - last_y) ** 2
            )

        else:

            candidates.sort(
                reverse=True
            )

        area, x, y, radius = candidates[0]

        center = (x, y)

        points.append(center)

        if len(points) > 25:
            points.pop(0)

        # -------------------------
        # BALL CIRCLE
        # -------------------------

        cv2.circle(
            frame,
            center,
            radius,
            (0, 255, 0),
            3
        )

        cv2.circle(
            frame,
            center,
            4,
            (0, 0, 255),
            -1
        )

        # -------------------------
        # BALL TRACKING
        # -------------------------

        for i in range(1, len(points)):

            cv2.line(
                frame,
                points[i - 1],
                points[i],
                (255, 0, 0),
                2
            )

        # -------------------------
        # SHADOW ROI AROUND BALL
        # -------------------------

        roi_size = max(radius * 3, 25)

        roi_x1 = max(0, x - roi_size)
        roi_y1 = max(0, y - roi_size)
        roi_x2 = min(width, x + roi_size)
        roi_y2 = min(height, y + roi_size)

        shadow_roi = shadow_mask[
            roi_y1:roi_y2,
            roi_x1:roi_x2
        ]

        shadow_percentage = 0.0

        if shadow_roi.size > 0:

            shadow_pixels = cv2.countNonZero(
                shadow_roi
            )

            total_pixels = shadow_roi.size

            shadow_percentage = (
                shadow_pixels / total_pixels
            ) * 100

        # Show ROI around the ball.
        cv2.rectangle(
            frame,
            (roi_x1, roi_y1),
            (roi_x2, roi_y2),
            (255, 255, 255),
            1
        )

        # -------------------------
        # CONTACT CANDIDATE
        # -------------------------

        if y > int(height * 0.70):

            cv2.putText(
                frame,
                "CONTACT CANDIDATE",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            cv2.putText(
                frame,
                f"SHADOW: {shadow_percentage:.1f}%",
                (30, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            # -------------------------
            # FIND NEAREST COURT LINE
            # -------------------------

            if detected_lines:

                nearest_line = None
                minimum_distance = float("inf")

                for detected_line in detected_lines:

                    x1, y1, x2, y2 = detected_line

                    distance = point_to_line_distance(
                        x,
                        y,
                        x1,
                        y1,
                        x2,
                        y2
                    )

                    if distance < minimum_distance:

                        minimum_distance = distance
                        nearest_line = detected_line

                # -------------------------
                # FINAL DECISION
                # -------------------------

                if nearest_line is not None:

                    x1, y1, x2, y2 = nearest_line

                    # Highlight line used
                    # for the decision.
                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 255),
                        4
                    )

                    uncertainty_margin = 5
                    shadow_threshold = 35.0

                    # -------------------------
                    # SHADOW INTERFERENCE
                    # -------------------------

                    if shadow_percentage >= shadow_threshold:

                        decision = "UNCERTAIN"
                        decision_color = (
                            0,
                            255,
                            255
                        )

                        cv2.putText(
                            frame,
                            "SHADOW INTERFERENCE",
                            (30, 185),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 255),
                            2
                        )

                    # -------------------------
                    # BALL TOUCHES LINE = IN
                    # -------------------------

                    elif minimum_distance <= radius:

                        decision = "IN"
                        decision_color = (
                            0,
                            255,
                            0
                        )

                    # -------------------------
                    # VERY CLOSE TO LINE
                    # -------------------------

                    elif (
                        minimum_distance
                        <= radius + uncertainty_margin
                    ):

                        decision = "UNCERTAIN"
                        decision_color = (
                            0,
                            255,
                            255
                        )

                    # -------------------------
                    # CLEAR IN / OUT
                    # -------------------------

                    else:

                        ball_side = line_side(
                            x,
                            y,
                            x1,
                            y1,
                            x2,
                            y2
                        )

                        # Reference point known
                        # to be inside the court.
                        reference_x = width // 2
                        reference_y = int(
                            height * 0.72
                        )

                        court_side = line_side(
                            reference_x,
                            reference_y,
                            x1,
                            y1,
                            x2,
                            y2
                        )

                        if ball_side * court_side > 0:

                            decision = "IN"
                            decision_color = (
                                0,
                                255,
                                0
                            )

                        else:

                            decision = "OUT"
                            decision_color = (
                                0,
                                0,
                                255
                            )

                    # -------------------------
                    # SHOW DECISION
                    # -------------------------

                    cv2.putText(
                        frame,
                        decision,
                        (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        decision_color,
                        4
                    )

    # -------------------------
    # DISPLAY
    # -------------------------

    cv2.imshow(
        "Decision Analysis",
        frame
    )

    cv2.imshow(
        "Ball Mask",
        mask
    )

    cv2.imshow(
        "Shadow Mask",
        shadow_mask
    )

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break


video.release()
cv2.destroyAllWindows()