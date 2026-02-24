# Inside your 1.py loop:
results = model(frame, classes=[20]) # 20 is elephant

for r in results:
    for box in r.boxes:
        # Get confidence/visibility
        vis_score = box.conf[0] * 100
        
        # Get coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # Draw green box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Show Visibility
        cv2.putText(frame, f"Elephant: {vis_score:.1f}% Visible", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)