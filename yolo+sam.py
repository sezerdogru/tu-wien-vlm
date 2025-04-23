import cv2
from ultralytics import YOLO 
from ollama import Client
import numpy as np     
 
from vqa import ask 
from sam import segment

def main():
    # YOLOv8 modelini yükle
    model = YOLO("yolo11x-seg.pt") 

    # Webcam aç
    camera_index = 2
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print(f"Camera index {camera_index} could not be opened. Please try another index (0, 1, 2, etc.).")
        exit()

    # Ollama istemcisini başlat
    ollama = Client(host='http://localhost:11434')

    # Sonuçları saklamak için değişken
    latest_objects = []
    latest_frame = None

    print("press 'a' to ask a question or 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # YOLO ile nesne tespiti yap
        results = model(frame, verbose=False)  # Hız çıktılarını kapat
        objects = [model.names[int(r.cls)] for r in results[0].boxes]

        latest_objects = objects
        latest_frame = frame
        scene_desc = ""

        # Tespit edilen nesneleri ekranda göster
        annotated_frame = results[0].plot()
        cv2.imshow("YOLO11 Segment Detection", annotated_frame)

        # Tuş girişini al
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Exiting...")
            break
        elif key == ord("a"):
            print("Question mode activated!")
            scene_desc = ", ".join(latest_objects) if latest_objects else "No objects detected" 
             
            segment(image=latest_frame)

            ask(latest_frame,scene_desc,ollama)
        elif key == ord("s"):
            ask(latest_frame,scene_desc,ollama)
        
         

    # Kaynakları serbest bırak
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()