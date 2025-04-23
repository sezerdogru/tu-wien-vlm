import cv2
import numpy as np
import torch
import os
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry, SamPredictor
from ultralytics import YOLO
from color import colored_print

# YOLO box’larıyla SAM maskelerini eşleştir
def iou(box1, mask):
        """Box (x1, y1, x2, y2) ile maskenin IoU’sunu hesaplar."""
        mask_box = cv2.boundingRect(mask["segmentation"].astype(np.uint8))
        x1, y1, w, h = mask_box
        x2, y2 = x1 + w, y1 + h
        
        x_left = max(box1[0], x1)
        y_top = max(box1[1], y1)
        x_right = min(box1[2], x2)
        y_bottom = min(box1[3], y2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        box_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        mask_area = (x2 - x1) * (y2 - y1)
        union = box_area + mask_area - intersection
        
        return intersection / union if union > 0 else 0.0

def segment(image,samplus=False):
    # Cihazı belirle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    colored_print(f"Device: {device}")

    # SAM modelini yükle
    model_type = "vit_b"
    checkpoint_path = "sam_vit_b.pth"
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path).to(device)

    # YOLOv8 modelini yükle
    yolo_model = YOLO("yolo11x.pt")  # YOLOv8 nano model, istersen 'yolov8l.pt' kullan

    # Resmi oku
    #image_path = "image.jpg"
    #image = cv2.imread(image_path)
    #if image is None:
    #    raise FileNotFoundError(f"Resim bulunamadı: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # YOLO ile nesne tespiti
    colored_print("YOLO object detection is being done...")

    yolo_results = yolo_model(image_rgb)[0]
    boxes = yolo_results.boxes.xyxy.cpu().numpy()
    classes = yolo_results.boxes.cls.cpu().numpy()
    class_names = yolo_results.names

    # SAM için embedding’leri yükle veya üret
    #embedding_path = "image_embedding.pt"
    predictor = SamPredictor(sam)

    #if os.path.exists(embedding_path):
    #    print(f"Embedding’ler {embedding_path} dosyasından yükleniyor...")
    #    predictor.set_image(image_rgb)
    #else:
    colored_print("Embeddings are being calculated...")
    predictor.set_image(image_rgb)
    #torch.save(predictor.get_image_embedding(), embedding_path)
    #print(f"Embedding’ler {embedding_path} dosyasına kaydedildi.")

    # SAM ile maskeleri üret
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.95,
        min_mask_region_area=100,
    )
    masks = mask_generator.generate(image_rgb)
    print(f"Total {len(masks)} SAM masks has been generated.") 

    selected_masks = []
    overlay = image.copy()
    if samplus:
        # Eşleşen maskeleri seç
        for box, cls_id in zip(boxes, classes):
            best_iou = 0
            best_mask = None
            for mask in masks:
                iou_score = iou(box, mask)
                if iou_score > best_iou and iou_score > 0.5:
                    best_iou = iou_score
                    best_mask = mask
            if best_mask is not None:
                selected_masks.append((best_mask, class_names[int(cls_id)], box))

        # Renkli maskeleri görselleştir ve nesne isimlerini yaz        
        for mask, name, box in selected_masks:
            # Rastgele renk üret
            color = np.random.randint(0, 255, (3), dtype=np.uint8)
            # Maskeyi uygula
            mask_image = mask["segmentation"]
            overlay[mask_image] = overlay[mask_image] * 0.4 + color * 0.6

            # Kutu koordinatları
            x1, y1, x2, y2 = box

            # Nesne ismini yaz (YOLOv8 tarzında: sol üstte, siyah arka plan)
            text = name
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6  # YOLOv8'de genellikle küçük yazı kullanılır
            thickness = 1  # İnce yazı
            text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
            text_w, text_h = text_size

            # Metin konumu: kutunun sol üstüne, biraz yukarıda
            text_x = int(x1)
            text_y = int(y1) - 10  # Kutu üstüne 10 piksel mesafe
            if text_y < text_h + 5:  # Eğer metin resim dışına çıkarsa, kutu içine al
                text_y = int(y1) + text_h + 5

            # Siyah arka plan kutusu
            cv2.rectangle(overlay, (text_x - 2, text_y - text_h - 2), 
                        (text_x + text_w + 2, text_y + 2), (0, 0, 0), -1)
            # Beyaz yazı (YOLOv8'de genelde beyaz veya açık renk)
            cv2.putText(overlay, text, (text_x, text_y), font, font_scale, 
                        (255, 255, 255), thickness, cv2.LINE_AA)
    else: 
        for mask in masks:
            # Rastgele renk üret
            color = np.random.randint(0, 255, (3), dtype=np.uint8)
            # Maskeyi uygula
            mask_image = mask["segmentation"]
            overlay[mask_image] = overlay[mask_image] * 0.4 + color * 0.6

        # YOLO ile eşleşen maskelere nesne ismi yaz 
        for box, cls_id in zip(boxes, classes):
            best_iou = 0
            best_mask = None
            for mask in masks:
                iou_score = iou(box, mask)
                if iou_score > best_iou and iou_score > 0.5:
                    best_iou = iou_score
                    best_mask = mask
            if best_mask is not None:
                selected_masks.append((best_mask, class_names[int(cls_id)], box))
                # Nesne ismini yaz
                mask_image = best_mask["segmentation"]
                contours, _ = cv2.findContours(mask_image.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    x, y, _, _ = cv2.boundingRect(contours[0])
                    # Aynı rengi kullanmak için maske için kullanılan rengi bul
                    color = np.random.randint(0, 255, (3), dtype=np.uint8)  # Aynı renk için tekrar rastgele
                    cv2.putText(overlay, class_names[int(cls_id)], (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color.tolist(), 2)
                    # YOLO kutusunu çiz
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color.tolist(), 2)

    
    cv2.destroyAllWindows()
    # Sonucu kaydet ve göster
    cv2.imwrite("yolo_sam_result.png", overlay)
    cv2.imshow("YOLO + SAM", overlay)

    cv2.waitKey(0)

    # Kaç nesne tespit edildiğini yaz
    print(f"Total {len(selected_masks)} count object detected and masked.")

if __name__ == "__main__":
    segment()