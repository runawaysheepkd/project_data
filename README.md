# Logistics Anomaly Detection System (물류 이상 탐지 시스템)

> 본 프로젝트는 물류 프로세스 데이터(EPCIS 등)를 분석하여 경로 이탈, 시간 역전, 데이터 무결성 오류 등 다양한 이상 징후를 딥러닝(AutoEncoder) 모델과 비즈니스 규칙(Rule-based) 검증을 통해 실시간으로 탐지하는 것을 목적으로 합니다.

## 개발 환경
- **Language**: Python 3.8+
- **Deep Learning**: PyTorch
- **Web Framework**: FastAPI, Uvicorn
- **Data Processing**: Pandas, NumPy, Scikit-learn, Joblib
- **Utilities**: Tqdm

## 실행

1. **데이터 생성** (가상 데이터셋 생성)
   ```bash
   python generate_data.py
   ```

2. **모델 학습** (점진적 학습 및 Threshold 설정)
   ```bash
   python train.py
   ```

3. **API 서버 실행** (예측 및 검증 서비스)
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

## 라이센스
- 무단복제 금지
- 공유 금지
