import cv2 as cv
from ultralytics import YOLO

video_path = 'F:\ITI\SLIOT Competition\Animals\Video2.mp4'
cap = cv.VideoCapture(video_path)

model = YOLO("yolo11n.pt")

if not cap.isOpened():
    print(f"Error: Could not open video file or camera source: {video_path}")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("End of video or read error.")
        break
    
    # Run YOLO prediction
    results = model.predict(frame, conf=0.5)

    # Get annotated frame
    annotated_frame = results[0].plot()

    # Display annotated frame
    cv.imshow('Video Feed', annotated_frame)

    if cv.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()