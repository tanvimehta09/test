import cv2
import time
from ultralytics import YOLO

# -------------------------------
# Load YOLOv8 Model
# -------------------------------
model = YOLO("yolov8n.pt")

# Vehicle classes in COCO dataset
vehicle_classes = ["car", "motorcycle", "bus", "truck"]

# -------------------------------
# Load Video
# -------------------------------
cap = cv2.VideoCapture("C:\Users\eceai\Downloads\ngspice-44.2_64\Spice64\bin\test\15858442_1080_1920_30fps.mp4")

frame_number = 0
prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # -------------------------------
    # FPS Calculation
    # -------------------------------
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # -------------------------------
    # YOLO Detection
    # -------------------------------
    results = model(frame)

    vehicle_count = 0

    for result in results:
        boxes = result.boxes

        for box in boxes:

            conf = float(box.conf[0])

            if conf < 0.5:
                continue

            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]

            if class_name not in vehicle_classes:
                continue

            vehicle_count += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # GREEN Bounding Box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Label
            label = f"{class_name} {conf:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # -------------------------------
    # Blue Title Bar
    # -------------------------------
    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 50),
        (255, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        "TRAFFIC DETECTOR",
        (10, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    # -------------------------------
    # Vehicle Count
    # -------------------------------
    count_color = (0, 255, 0)

    if vehicle_count > 5:
        count_color = (0, 0, 255)

    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        count_color,
        2
    )

    # -------------------------------
    # FPS Display (Top Right)
    # -------------------------------
    fps_text = f"FPS: {fps:.1f}"

    text_size = cv2.getTextSize(
        fps_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        2
    )[0]

    cv2.putText(
        frame,
        fps_text,
        (frame.shape[1] - text_size[0] - 10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # -------------------------------
    # Frame Number (Bottom Right)
    # -------------------------------
    frame_text = f"Frame: {frame_number}"

    text_size = cv2.getTextSize(
        frame_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        2
    )[0]

    cv2.putText(
        frame,
        frame_text,
        (
            frame.shape[1] - text_size[0] - 10,
            frame.shape[0] - 10
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # -------------------------------
    # Show Frame
    # -------------------------------
    cv2.imshow("Traffic Detector", frame)

    # -------------------------------
    # Keyboard Controls
    # -------------------------------
    key = cv2.waitKey(1) & 0xFF

    # q = quit
    if key == ord('q'):
        break

    # s = save screenshot
    if key == ord('s'):
        cv2.imwrite("screenshot.jpg", frame)
        print("Screenshot saved as screenshot.jpg")

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()