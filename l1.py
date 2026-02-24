from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict("F:\ITI\SLIOT Competition\Animals\Video1.mp4", conf=0.5)


for result in results:
    
    names = result.names

    for box in result.boxes:
 
        class_id = int(box.cls[0])

        label = names[class_id]

        
        print(f"Detected: {label}")

result.show()  
result.save(filename="detected_animals.mp4")