# YOLO11 가위바위보

웹캠에 보이는 손 모양을 YOLO11 모델로 인식해서 가위바위보를 합니다.

## 파일 구성

| 파일 | 설명 |
|---|---|
| `rsp.py` | 게임 프로그램. 손이 1개면 컴퓨터와 대결, 2개 이상이면 둘이서 대결 |
| `[프로젝트] 가위바위보_vscode.py` | 스페이스바로 한 판씩 하는 이전 버전 |
| `autocapture.py` | 학습용 손 사진을 웹캠으로 자동 촬영 |
| `best.pt` | 학습된 모델 (`rock`, `scissors`, `paper`) |
| `dataset_raw/` | 학습 데이터 (이미지와 라벨) |

## 설치

```powershell
python -m pip install ultralytics opencv-python numpy
```

## 게임 실행

`best.pt`가 있는 프로젝트 폴더에서 실행하세요.

```powershell
python rsp.py
```

`q` 키를 누르거나 창을 닫으면 종료됩니다.

## 사진 촬영

```powershell
python autocapture.py
```

촬영한 사진은 `dataset_raw/` 아래 `rock`, `paper`, `scissors` 폴더에 저장됩니다.

| 키 | 동작 |
|---|---|
| `r` / `p` / `s` | 바위 / 보 / 가위 촬영 시작 (폴더에 100장이 될 때까지) |
| `Space` | 촬영 중지 |
| `q` | 종료 후 저장 폴더 열기 |
