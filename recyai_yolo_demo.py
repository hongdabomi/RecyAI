from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

MATERIAL_MAP = {
    "bottle": "plastic",
    "cup": "plastic",
    "wine glass": "glass",
    "can": "metal",
}

def estimate_contamination(avg_brightness: float) -> str:
    # 밝기 기반 데모용 오염도 추정
    if avg_brightness < 130:
        return "DIRTY"
    else:
        return "CLEAN"

# 처리할 이미지 파일 목록
IMAGE_LIST = ["clean.png", "dirty.png"]

for img_path in IMAGE_LIST:
    if not os.path.exists(img_path):
        print(f"[WARN] {img_path} 파일이 없습니다.")
        continue

    results = model(img_path)[0]
    img = results.orig_img.copy()

    for box, cls_id in zip(results.boxes.xyxy, results.boxes.cls):
        x1, y1, x2, y2 = box.int().tolist()
        cls_name = results.names[int(cls_id)]
        material = MATERIAL_MAP.get(cls_name, "other")

        crop = img[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        avg_brightness = gray.mean()
        contamination = estimate_contamination(avg_brightness)

        # ★ 박스 색상: CLEAN → Blue / DIRTY → Red
        if contamination == "DIRTY":
            color = (0, 0, 255)   # 빨강 (BGR)
        else:
            color = (255, 0, 0)   # 파랑 (BGR)

        # ★ 라벨 (재질 + 깨끗/오염)
        label = f"{contamination}"

        # 그리기
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    name, _ = os.path.splitext(img_path)
    out_path = f"{name}_result.jpg"
    cv2.imwrite(out_path, img)
    print(f"[OK] {img_path} → {out_path} 저장 완료")
