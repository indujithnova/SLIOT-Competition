from ultralytics import YOLO

model = YOLO("yolo11n.pt")

source_path = r"F:\ITI\SLIOT Competition\Animals\Video1.mp4"

results = model.predict(
    source=source_path,
    conf=0.5,
    show=True,
    save=True,
    stream=True
)

# Loop through results
for result in results:
    for box in result.boxes:
        cls_id = int(box.cls[0])              # class ID
        label = result.names[cls_id]          # class name
        if label.lower() == "elephant":       # filter only elephants
            print(f"Detected: {label}")