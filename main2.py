import cv2 as cv
from ultralytics import YOLO

# 1. Use a raw string (r'') to avoid escape sequence warnings
video_path = r'F:\ITI\SLIOT Competition\Animals\Video2.mp4'
cap = cv.VideoCapture(video_path)

# Load the model
model = YOLO("yolo11n.pt")

if not cap.isOpened():
    print(f"Error: Could not open video file: {video_path}")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("End of video or read error.")
        break
    
    # 2. Run YOLO prediction 
    # Set verbose=False to stop the terminal spam if you prefer
    results = model.predict(frame, conf=0.5, verbose=False)

    # 3. Get annotated frame
    annotated_frame = results[0].plot()

    # Display annotated frame
    cv.imshow('YOLO11 Elephant Detection', annotated_frame)

    # Press 'q' to quit
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()