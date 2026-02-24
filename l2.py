from ultralytics import YOLO
import os

model = YOLO("yolo11n.pt")#try ..s or ..m

source_path = r"F:\ITI\SLIOT Competition\Animals\Video2.mp4"
results = model.predict(source_path, conf=0.5)

file_extension = os.path.splitext(source_path)[1]
output_name = f"detected_result{file_extension}"
for result in results:
    for box in result.boxes:
        label = result.names[int(box.cls[0])]
        print(f"Detceted: {label}")

result.show()  
result.save(filename=output_name)
print(f"File Saved as: {output_name}")