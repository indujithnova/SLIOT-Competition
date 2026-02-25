import cv2 as cv
from ultralytics import YOLO

# 1. Path Setup - Using a raw string (r'') to prevent SyntaxWarnings
video_path = r'F:\ITI\SLIOT Competition\Animals\Video2.mp4'
cap = cv.VideoCapture(video_path)

# 2. Load YOLO11 - "n" is the Nano version (fastest for real-time)
model = YOLO("yolo11n.pt")

# Check if video opened successfully
if not cap.isOpened():
    print(f"Error: Could not open video file: {video_path}")
    exit()

print("Processing video... Press 'q' to stop.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("End of video or read error.")
        break
    
    # 3. Run Inference
    # verbose=False cleans up the terminal spam
    # conf=0.5 ensures we only show confident detections
    results = model.predict(frame, conf=0.5, verbose=False)

    # 4. Get the annotated frame (boxes and labels)
    annotated_frame = results[0].plot()

    # 5. Extract Detection Metadata
    # We count how many boxes were detected in the current frame
    detections = results[0].boxes
    count = len(detections)

    # 6. UI Overlay: Display the count on the video
    cv.putText(
        annotated_frame, 
        f"Animals Detected: {count}", 
        (20, 40),                   # Coordinates (x, y)
        cv.FONT_HERSHEY_SIMPLEX,    # Font style
        1,                          # Font scale
        (0, 255, 0),                # Color (BGR - Green)
        2                           # Thickness
    )

    # 7. Show the Result
    cv.imshow('SLIOT Competition - Animal Detection', annotated_frame)

    # Press 'q' to exit the loop early
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up resources
cap.release()
cv.destroyAllWindows()
print("Process completed.")