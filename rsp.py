import random
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("best.pt")

# ★ 모델 안에 실제로 저장된 클래스 이름 확인 (터미널에서 꼭 확인하세요!)
print("=" * 50)
print("내 모델(best.pt)에 등록된 클래스 목록:", model.names)
print("=" * 50)


def normalize_rps(raw_name):
    """모델 클래스 이름이 'sci', 'scissors', 'Rock', '0' 등 무엇이든 표준 이름으로 자동 변환"""
    s = str(raw_name).lower().strip()
    if s.startswith("r") or "바위" in s or "주먹" in s:
        return "rock"
    elif s.startswith("s") or "가위" in s:
        return "sci"
    elif s.startswith("p") or "보" in s:
        return "paper"
    return s


RPS_CHOICES = ["rock", "sci", "paper"]


def judge_rps(p1_raw, p2_raw, p1_name="PLAYER", p2_name="COMPUTER"):
    p1 = normalize_rps(p1_raw)
    p2 = normalize_rps(p2_raw)

    if p1 == p2:
        return "DRAW!", 0

    win_cases = {
        "rock": "sci",
        "sci": "paper",
        "paper": "rock",
    }

    if win_cases.get(p1) == p2:
        return f"{p1_name} WIN!", 1
    elif win_cases.get(p2) == p1:
        return f"{p2_name} WIN!", 2
    else:
        return f"UNKNOWN LABEL ({p1_raw})", 0


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없습니다.")

prev_single_choice = None
current_cpu_choice = random.choice(RPS_CHOICES)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    mid_x = w // 2

    # 원본 코드와 동일하게 추론 (conf를 0.35로 낮춰서 인식이 더 잘 되게 설정)
    result = model.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]
    annotated = result.plot()

    # 검출된 손 정보 모두 가져오기
    detected_hands = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy()

        for box, conf, cls_id in zip(boxes_xyxy, confs, clss):
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) / 2
            cls_name = result.names[int(cls_id)]
            detected_hands.append({
                "name": cls_name,
                "conf": float(conf),
                "cx": center_x,
                "box": (int(x1), int(y1), int(x2), int(y2)),
            })

    # ================= 자동 판정 로직 =================
    # 1. 손이 2개 이상 감지되면 -> 자동으로 둘이서 대결 (MULTI PLAY)
    if len(detected_hands) >= 2:
        # 신뢰도(conf)가 가장 높은 상위 2개의 손만 선택
        top2_hands = sorted(
            detected_hands, key=lambda x: x["conf"], reverse=True
        )[:2]
        # 화면 X좌표(`cx`) 기준으로 왼쪽에 있는 손을 P1, 오른쪽에 있는 손을 P2로 자동 정렬!
        top2_hands.sort(key=lambda x: x["cx"])
        p1_hand, p2_hand = top2_hands[0], top2_hands[1]

        outcome, winner = judge_rps(
            p1_hand["name"], p2_hand["name"], "LEFT (P1)", "RIGHT (P2)"
        )

        # 각 손 박스 위에 LEFT / RIGHT 및 WINNER 표시
        bx1, by1, bx2, by2 = p1_hand["box"]
        cv2.putText(
            annotated,
            "LEFT (P1)",
            (bx1, max(by1 - 35, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 200, 0),
            2,
        )

        rx1, ry1, rx2, ry2 = p2_hand["box"]
        cv2.putText(
            annotated,
            "RIGHT (P2)",
            (rx1, max(ry1 - 35, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 255),
            2,
        )

        # 이긴 사람에게 초록색 테두리 강조
        if winner == 1:
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 255, 0), 4)
        elif winner == 2:
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (0, 255, 0), 4)

        mode_str = "MODE: MULTI PLAY (2 Hands Detected)"
        sub_text = (
            f"LEFT: {p1_hand['name']} ({p1_hand['conf']:.2f})  vs  RIGHT:"
            f" {p2_hand['name']} ({p2_hand['conf']:.2f})"
        )
        result_text = f">>> {outcome} <<<"
        color = (0, 255, 0) if winner != 0 else (0, 255, 255)

    # 2. 손이 1개만 감지되면 -> 자동으로 컴퓨터와 대결 (SINGLE PLAY)
    elif len(detected_hands) == 1:
        player_hand = detected_hands[0]
        p_name = player_hand["name"]
        norm_p = normalize_rps(p_name)

        # 내가 손 모양을 바꿨을 때만 컴퓨터도 랜덤으로 패를 새로 냄
        if norm_p != prev_single_choice:
            current_cpu_choice = random.choice(RPS_CHOICES)
            prev_single_choice = norm_p

        outcome, winner = judge_rps(p_name, current_cpu_choice, "YOU", "CPU")

        mode_str = "MODE: SINGLE PLAY (1 Hand Detected)"
        sub_text = (
            f"YOU: {p_name} ({player_hand['conf']:.2f})  vs  CPU:"
            f" {current_cpu_choice}"
        )
        result_text = f">>> {outcome} <<<"
        color = (
            (0, 255, 0)
            if winner == 1
            else ((0, 0, 255) if winner == 2 else (0, 255, 255))
        )

    # 3. 손이 안 보일 때
    else:
        prev_single_choice = None
        mode_str = "WAITING... (Show 1 Hand for vs CPU | 2 Hands for vs Friend)"
        sub_text = "No hand detected"
        result_text = "SHOW YOUR HAND!"
        color = (200, 200, 200)

    # ================= 화면 상단/하단 텍스트 출력 =================
    cv2.rectangle(annotated, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        mode_str,
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    cv2.rectangle(annotated, (0, h - 85), (w, h), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        sub_text,
        (15, h - 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        annotated,
        result_text,
        (15, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
    )

    cv2.imshow("YOLO11 RPS Game", annotated)

    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break
    # 👇 이 두 줄만 바로 아래에 추가! (창의 X 버튼을 누르면 값이 1보다 작아짐)
    if cv2.getWindowProperty("YOLO11 RPS Game", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()