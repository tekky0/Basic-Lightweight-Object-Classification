from roboflow import Roboflow as rb
from ultralytics import YOLO as yolo
import cv2 as cv

model = yolo('yolov8n.pt')
green = (0,255,0)
gray = (128,128,128)

cap = cv.VideoCapture(0)
while(cap.isOpened()):
    status, frame = cap.read()
    # cv.imshow()
    if not status:
        print("frame capture fail")
        break;
    frame = cv.flip(frame, 1)
    
    res = model(frame, stream=True);
    for i in res:
        if(i.boxes is not None):
            for box in i.boxes:
                xmin,ymin,xmax,ymax = [int(x) for x in box.xyxy[0]];
                # print(xmin)
                confidence = box.conf[0].item()
                itemid = int(box.cls[0].item())
                item = i.names[itemid]
                if(confidence > .6):
                    text = f"{item}: {confidence*100:.0f}%"
                    if(confidence > .85):
                        cv.rectangle(frame, (xmin,ymin),(xmax,ymax), green,2)
                        cv.putText(frame, text, (xmin, ymin - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, green, 2)
                    else:
                        cv.rectangle(frame, (xmin,ymin),(xmax,ymax), gray, 2)
                        cv.putText(frame, text, (xmin, ymin - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, gray, 2)
                    
                    
    cv.imshow('cam feed', frame)
    if(cv.waitKey(1) == 27):
        break;
    
cap.release()
cv.destroyAllWindows();