import cv2
import random
import time
import numpy as np
from ultralytics import YOLO

model = YOLO("best.pt")

RPS_CHOICES = ["rock", "sci", "paper"]

def judge_rps(player, computer):
    if player == computer:
        return "DRAW"

    win_cases = {
        "rock": "sci",
        "sci": "paper",
        "paper": "rock",
    }

    if win_cases[player] == computer:
        return "PLAYER WIN"
    else:
        return "COMPUTER WIN"


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없습니다.")

result_text = "SPACE: PLAY | Q: QUIT"
result_until = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # YOLO11 Detection
    result = model.predict(
        frame,
        imgsz=640,
        conf=0.5,
        verbose=False
    )[0]

    annotated = result.plot()

    player = None
    confidence = 0.0

    # 가장 confidence가 높은 손 하나 사용
    if result.boxes is not None and len(result.boxes) > 0:

        confidences = result.boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confidences))

        cls_id = int(result.boxes.cls[best_idx].item())
        confidence = float(result.boxes.conf[best_idx].item())

        player = result.names[cls_id]

    # 게임 결과 표시
    if time.time() < result_until:
        cv2.putText(
            annotated,
            result_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )
    else:
        cv2.putText(
            annotated,
            "SPACE: PLAY | Q: QUIT",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    cv2.imshow("YOLO11 RPS Game", annotated)

    key = cv2.waitKey(1) & 0xFF

    # 종료
    if key == ord("q"):
        break

    # SPACE → 가위바위보 한 판
    if key == 32:

        if player is None:
            result_text = "NO HAND DETECTED"

        else:
            computer = random.choice(RPS_CHOICES)

            outcome = judge_rps(
                player,
                computer
            )

            result_text = (
                f"YOU: {player} "
                f"({confidence:.2f}) | "
                f"CPU: {computer} | "
                f"{outcome}"
            )

            print(result_text)

        result_until = time.time() + 2.5

cap.release()
cv2.destroyAllWindows()
