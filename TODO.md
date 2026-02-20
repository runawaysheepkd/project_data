# 1. 데이터 분석
- [x] 데이터 수집
   - [x] 업체 데이터 (Master Data 정의 및 로드)
   - [x] 가상 데이터 생성 (정상/이상/결함 시나리오 포함)
- [x] 탐색적 데이터 분석 (EDA)
   - [x] 이상 시나리오별 패턴 정의 (Rule-based vs Model-based)
   - [x] 임계값(Threshold) 결정 근거 마련 (Percentile 분석)

# 2. 머신러닝 (전처리)
- [x] 데이터 전처리 (날짜 파싱, 결측치 처리)
- [x] Feature Engineering (이동 거리, 속도, 시간 차이 계산)
- [x] Scaling (MinMax Scaler, Incremental Fit)
- [x] Sequence Data 변환 (Sliding Window)

# 3. 딥러닝
- [x] 모델 구현 (Transformer AutoEncoder)
- [x] 학습 파이프라인 구축 (대용량 데이터 대응 Incremental Learning)
- [x] 이상 탐지 임계값 설정 (Percentile 기반 99.9%)
- [x] 모델 경량화 및 추론 속도 개선 (현재 1.4k items/sec)

# 4. 보고서 및 서비스
- [x] FastAPI 기반 예측 API 구축
- [x] Rule-based 검증 로직 통합 (무결성, 흐름 검사)
- [x] 이상 원인 분석 (Root Cause Analysis) 리포트 생성
