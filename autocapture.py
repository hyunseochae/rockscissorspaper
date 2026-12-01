import os
import platform
import subprocess
import time
import cv2
import numpy as np

# 1. 현재 실행 중인 파이썬 파일(.py)과 똑같은 위치에 dataset_raw 폴더 지정
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, 'dataset_raw')

CLASSES = {'r': 'rock', 'p': 'paper', 's': 'scissors'}
TARGET_COUNT = 100
CAPTURE_INTERVAL = 0.2

for cls_name in CLASSES.values():
    os.makedirs(os.path.join(BASE_DIR, cls_name), exist_ok=True)

print('=' * 60)
print(f'📂 사진이 저장될 실제 경로:\n👉 {BASE_DIR}')
print('=' * 60)


def open_folder(path):
    """프로그램 종료 시 저장 폴더를 화면에 자동으로 띄워주는 함수"""
    if platform.system() == 'Windows':
        os.startfile(path)
    elif platform.system() == 'Darwin':  # Mac
        subprocess.Popen(['open', path])
    else:  # Linux
        subprocess.Popen(['xdg-open', path])


def save_image_safe(filepath, img):
    """경로에 한글이 포함되어 있어도 깨지지 않고 안전하게 저장하는 함수"""
    result, encoded_img = cv2.imencode('.jpg', img)
    if result:
        with open(filepath, mode='w+b') as f:
            encoded_img.tofile(f)
        return True
    return False


cap = cv2.VideoCapture(0)

is_capturing = False
current_class = None
capture_count = 0
last_capture_time = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print('웹캠을 불러올 수 없습니다.')
        break

    frame = cv2.flip(frame, 1)
    clean_frame = frame.copy()
    current_time = time.time()

    # 2. 자동 캡처 로직
    if is_capturing and current_class:
        if current_time - last_capture_time >= CAPTURE_INTERVAL:
            timestamp = int(current_time * 1000)
            filename = f'{current_class}_{timestamp}_{capture_count+1:03d}.jpg'
            filepath = os.path.join(BASE_DIR, current_class, filename)

            # 한글 경로에서도 안전한 저장 방식 사용
            if save_image_safe(filepath, clean_frame):
                capture_count += 1
                last_capture_time = current_time
                print(
                    f'[{current_class}] 저장 성공:'
                    f' {capture_count}/{TARGET_COUNT}'
                )
            else:
                print(f'❌ 저장 실패: {filepath}')

            if capture_count >= TARGET_COUNT:
                print(f'>>> [{current_class}] {TARGET_COUNT}장 촬영 완료! <<<')
                is_capturing = False
                current_class = None

    # 3. 화면 안내 UI 표시
    if is_capturing:
        status_text = (
            f'CAPTURING [{current_class.upper()}]:'
            f' {capture_count}/{TARGET_COUNT}'
        )
        color = (0, 0, 255)
    else:
        status_text = 'Press [R]ock, [P]aper, [S]cissors (Click window first!)'
        color = (0, 255, 0)

    cv2.putText(
        frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
    )
    cv2.putText(
        frame,
        '[SPACE]: Stop | [Q]: Quit & Open Folder',
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    cv2.imshow('Dataset Collector', frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord(' '):
        is_capturing = False
        print('촬영 일시 중지')
    elif key in [ord('r'), ord('p'), ord('s')] and not is_capturing:
        current_class = CLASSES[chr(key)]
        existing_files = len(os.listdir(os.path.join(BASE_DIR, current_class)))
        capture_count = existing_files
        is_capturing = True
        last_capture_time = current_time
        print(f'>>> [{current_class}] 촬영 시작!')

cap.release()
cv2.destroyAllWindows()

# 종료할 때 사진이 저장된 폴더를 바로 열어줌!
print('📂 저장된 폴더를 엽니다...')
open_folder(BASE_DIR)