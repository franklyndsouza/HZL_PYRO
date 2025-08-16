import cv2
import time
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Polygon

# --- Global Variables ---
roi_list = []
frames_to_draw = []
drawing = False
submitted = False
first_frame_copy = None
current_drawing_start = None
model_path = 'model_data/trial1.pt'  # Path to the YOLO model

# Global dictionaries to track ROI states and timestamps
roi_colors = {}
last_intersection_time = {}


def select_roi(event, x, y, flags, param):
    """
    Mouse callback function to draw a rectangle and select the ROI.
    """
    global drawing, current_drawing_start, frames_to_draw, first_frame_copy

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        current_drawing_start = (x, y)
        frames_to_draw.append(first_frame_copy.copy())

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            temp_frame = frames_to_draw[-1].copy()
            cv2.rectangle(temp_frame, current_drawing_start, (x, y), (0, 255, 0), 2)
            cv2.imshow('Select ROI', temp_frame)

    elif event == cv2.EVENT_LBUTTONUP: # This line was changed to fix the typo
        drawing = False
        p1 = current_drawing_start
        p2 = (x, y)
        roi_list.append((p1, p2))
        cv2.rectangle(first_frame_copy, p1, p2, (0, 255, 0), 2)


def main():
    """
    Main function to run the video processing pipeline.
    """
    global submitted, first_frame_copy, roi_list, frames_to_draw, current_drawing_start, roi_colors, last_intersection_time

    # --- 1. Load Video ---
    video_path = input("Please enter the full path to your video file: ")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video file at '{video_path}'")
        return

    # --- 2. Setup for ROI Selection ---
    ret, first_frame = cap.read()
    if not ret:
        print("Error: Could not read the first frame of the video.")
        cap.release()
        return

    first_frame_copy = first_frame.copy()
    window_name = 'Select ROI'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, select_roi)

    print("\n--- ROI Selection Instructions ---")
    print("Video FPS:", cap.get(cv2.CAP_PROP_FPS))
    print("1. Drag the mouse on the window to draw a rectangle.")
    print("2. Press 'c' to clear all rectangles.")
    print("3. Press 's' to submit all selections and start processing.")
    print("4. Press 'q' to quit the program.")

    while not submitted:
        cv2.imshow(window_name, first_frame_copy)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            first_frame_copy = first_frame.copy()
            roi_list = []
            frames_to_draw = []
            print("All selections cleared. Please draw again.")

        elif key == ord('s'):
            if len(roi_list) > 0:
                submitted = True
            else:
                print("No rectangles drawn. Please draw at least one before submitting.")

        elif key == ord('q'):
            print("Quitting program.")
            cap.release()
            cv2.destroyAllWindows()
            return

    # --- 3. Finalize ROIs and Process Video ---
    final_rois = []
    for p1, p2 in roi_list:
        x1 = min(p1[0], p2[0])
        y1 = min(p1[1], p2[1])
        x2 = max(p1[0], p2[0])
        y2 = max(p1[1], p2[1])
        final_rois.append((x1, y1, x2, y2))

    for i in range(len(final_rois)):
        roi_colors[i] = (0, 0, 255)  # Initialize all ROIs to RED
        last_intersection_time[i] = "Never"

    print(f"\nCoordinates submitted for {len(final_rois)} ROIs.")
    for i, (x1, y1, x2, y2) in enumerate(final_rois):
        print(f"ROI {i + 1}: Top-Left ({x1}, {y1}), Bottom-Right ({x2}, {y2})")

    cv2.destroyWindow(window_name)
    processing_window_name = 'Processed Video'
    cv2.namedWindow(processing_window_name, cv2.WINDOW_NORMAL)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # --- 4. Load YOLO Model and Process Video ---
    print("=" * 50)
    print("Loading YOLO model...")
    model = YOLO(model_path)
    print("Model classes:", model.names.values())
    print("Model loaded successfully.")
    print("Processing video... Press 'q' on the video window to stop.")

    # --- Video Writer Setup ---
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_video.mp4', fourcc, 120, (frame_width, frame_height))
    if not out.isOpened():
        print("Error: Could not create the video writer object.")
        cap.release()
        return

    results = model(video_path, stream=True, conf=0.1, save=False, vid_stride=30, batch=10, verbose=False)

    # Define a mapping for YOLO class IDs to "sensors"
    # This assumes 'Sensor 1' is class ID 0 and 'Sensor 2' is class ID 1
    # You may need to adjust this based on your model's class names
    class_id_to_sensor = {0: "Sensor 1", 1: "Sensor 2"}

    # Define the conveyor text messages based on ROI count
    conveyor_text = []
    if len(final_rois) == 2:
        conveyor_text = ["shuttle conveyor at ROI1", "shuttle conveyor at ROI2"]
    elif len(final_rois) == 3:
        conveyor_text = ["shuttle conveyor at PointA", "shuttle conveyor at PointB", "shuttle conveyor at PointC"]

    for result in results:
        frame = result.orig_img
        detected_text = ""

        # Check for intersection for each ROI
        for i, (x1, y1, x2, y2) in enumerate(final_rois):
            roi_polygon = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])

            intersection_found = False
            if len(result.boxes.xyxy) > 0:
                for box, cls in zip(result.boxes.xyxy, result.boxes.cls):
                    x_det1, y_det1, x_det2, y_det2 = box[:4].tolist()
                    detected_object_polygon = Polygon(
                        [(x_det1, y_det1), (x_det2, y_det1), (x_det2, y_det2), (x_det1, y_det2)])

                    if roi_polygon.intersects(detected_object_polygon):
                        intersection_found = True

                        # Get the sensor name based on class ID
                        sensor_name = class_id_to_sensor.get(int(cls), "Unknown Sensor")

                        # Determine the appropriate text
                        if len(final_rois) == 2:
                            detected_text = f"Shuttle conveyor at ROI{i + 1}"

                        elif len(final_rois) == 3:
                            # Specific logic for 3 ROIs
                            if sensor_name == "Sensor 1" and i == 0:
                                detected_text = "Shuttle conveyor at PointA"
                            elif sensor_name == "Sensor 2" and i == 1:
                                detected_text = "Shuttle conveyor at PointB"
                            elif (sensor_name == "Sensor 1" and i == 1) or (sensor_name == "Sensor 2" and i == 2):
                                detected_text = "Shuttle conveyor at PointC"
                        break  # Found an intersection, move to next ROI

            # Update ROI color and timestamp based on intersection
            if intersection_found:
                roi_colors[i] = (0, 255, 0)  # Green
                last_intersection_time[i] = time.strftime("%H:%M:%S")
            else:
                roi_colors[i] = (0, 0, 255)  # Red

        # Draw all ROIs and their timestamps on the frame
        for i, (x1, y1, x2, y2) in enumerate(final_rois):
            color = roi_colors[i]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            timestamp_text = f"Last Seen: {last_intersection_time[i]}"
            cv2.putText(frame, timestamp_text, (x1, y1 - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            roi_text = f"ROI {i + 1}"
            cv2.putText(frame, roi_text, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw the main detected text in a prominent location
        if detected_text:
            cv2.putText(frame, detected_text, (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3, cv2.LINE_AA)

        # Plot all YOLO detections on the frame
        annotated_frame = result.plot()
        cv2.imshow(processing_window_name, annotated_frame)

        # Write the annotated frame to the output video file
        out.write(annotated_frame)

        if cv2.waitKey(1000) & 0xFF == ord('q'):
            break

    # --- 5. Cleanup ---
    print("Processing finished.")
    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()