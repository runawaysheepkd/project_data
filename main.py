from fastapi import FastAPI, Request, HTTPException
import numpy as np
import torch
import sys
import traceback
import pandas as pd
from contextlib import asynccontextmanager


sys.path.append('./model')
sys.path.append('./utils')

import preprocess
import dataframe_loader
import rule_validator
from utils import master_data_client
from config_loader import load_project_configuration

# ==========================================
# 설정 및 모델 정의
# ==========================================
# Model                    사용 모델 class
# SAVE_DIR                 저장 경로
# LOC_LIST_PATH            location_id의 위도, 경도 맵핑 csv 파일 경로
Model, SAVE_DIR, LOC_LIST_PATH, _, _, _, db_config = load_project_configuration()



app = FastAPI(title="Logistics Anomaly Detection API", version="2.0")

# 전역 변수 (서버 시작 시 로드됨)
model = None
scaler = None
config = None
feature_names = None
loc_df = None
id_top_n_map = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 리소스 로드 (Startup Event)
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, scaler, config, feature_names, loc_df, id_top_n_map
    
    print("🚀 서버 리소스 로딩 중...")
    
    try:
        resources = preprocess.load_resources(SAVE_DIR, LOC_LIST_PATH)

        # [추가] 외부 API를 통해 마스터 데이터 로드 및 설정
        master_data = master_data_client.fetch_master_data(db_config)
        rule_validator.set_master_data(master_data)

        config = resources['config']
        feature_names = resources['feature_names']
        id_top_n_map = resources['final_id_map']
        scaler = resources['scaler']
        loc_df = resources['loc_df']
        
        # 모델 초기화 및 가중치 로드
        model = Model(
            input_dim=config['input_dim'],
            hidden_dim=config['hidden_dim'],
            seq_len=config['seq_len']
        ).to(device)
        
        model.load_state_dict(torch.load(f'{SAVE_DIR}/weight.pth', map_location=device))
        model.eval()
        
        print("✅ 모델 및 모든 리소스 로드 완료!")
        
        yield  # 이 지점에서 서버가 시작되고 요청을 받음

    except Exception as e:
        print(f"❌ 리소스 로드 실패: {str(e)}")
        raise e

app = FastAPI(lifespan=lifespan)



def predict(df):
    df_processed = preprocess.preprocess_dataframe(df, loc_df=loc_df, id_map=id_top_n_map, feature_names=feature_names, scaler=scaler, is_eval=True)

    X_new, epc_list = preprocess.create_sequences(
        df_processed, 
        seq_len=config['seq_len']
    )
    
    if len(X_new) == 0:
        return {"status": "success", "message": "No valid data to analyze", "anomalies_found": 0}

    X_tensor = torch.FloatTensor(X_new).to(device)
    
    with torch.no_grad():
        reconstructed = model(X_tensor)
        
        # [수정 1] 원본 차원 오차 유지 (Batch, Seq, Feature)
        # 평균을 내지 않고 그대로 둡니다. (Step 정보 보존)
        raw_errors = torch.abs(X_tensor - reconstructed).cpu().numpy()
        
        # [수정 2] 판정용 MSE (Batch)
        mse = torch.mean(torch.mean((X_tensor - reconstructed) ** 2, dim=2), dim=1).cpu().numpy()

    # 4. 결과 생성
    threshold = config['threshold']
    is_anomaly = mse > threshold
    
    results = []
    
    for idx, anomaly in enumerate(is_anomaly):
        if anomaly:
            # -------------------------------------------------------
            # Step & Feature 동시 분석
            # -------------------------------------------------------
            sample_error = raw_errors[idx] # (Seq, Feature)
            
            # 1차원으로 펼쳐서 가장 오차가 큰 인덱스들 찾기
            flat_indices = np.argsort(sample_error.ravel())[::-1]
            
            top_causes = []
            for i in range(3): # Top 3
                # 인덱스를 (Step, Feature) 좌표로 변환
                flat_idx = flat_indices[i]
                step_idx, feat_idx = np.unravel_index(flat_idx, sample_error.shape)
                
                error_val = sample_error[step_idx, feat_idx]
                feat_name = feature_names[feat_idx]
                
                # 결과 포맷: "Feature명 @ Step번호 (오차값)"
                # step_idx + 1 (1-based index)
                #cause_str = f"{feat_name} @ Step{step_idx+1} ({error_val:.4f})"
                cause = {
                    "feature": feat_name,
                    "step": step_idx.item() + 1,
                    "error": error_val.item()
                }
                top_causes.append(cause)
            
            results.append({
                "epc_code": str(epc_list[idx]),
                "anomaly_score": float(mse[idx]),
                "threshold": float(threshold),
                "top_causes": top_causes,
            })
    
    # 점수 높은 순 정렬
    results = sorted(results, key=lambda x: x['anomaly_score'], reverse=True)
    
    return results



def validate_rule(df):
    # 1. 룰 검증 수행
    rule_result = rule_validator.validate_rule(df)

    # [추가] Step 정보 생성 (0부터 시작하는 인덱스에 +1 하여 1-based index 생성)
    # 만약 원본 데이터의 순서가 중요하다면 이 방식이 가장 정확합니다.
    rule_result['step'] = rule_result.groupby('epc_code').cumcount() + 1
    
    # 2. 이상 데이터 필터링 (step 컬럼 추가)
    target_df = rule_result[rule_result['label'] != 0][['epc_code', 'label', 'anomaly_type', 'step']]

    # 이상 없으면 빈 목록 반환
    if len(target_df) == 0:
        return []

    # 3. EPC 코드별로 묶고, 나머지 컬럼을 '딕셔너리 리스트'로 변환
    #    이제 결과에 step도 포함됩니다: [{'step': 4, 'label': 1, 'anomaly_type': '...'}, ...]
    grouped_df = target_df.groupby('epc_code').apply(
        lambda x: x[['step', 'label', 'anomaly_type']].to_dict(orient='records')
    ).reset_index(name='rule_violations')

    # 4. 최종 리스트 변환
    return grouped_df.to_dict(orient='records')




def merge_and_flatten_report(predict_result, rule_result):
    merged_map = {}

    # [Phase 1] Predict 결과 처리 (이전과 동일)
    for item in predict_result:
        epc = item['epc_code']
        base_causes = []
        if 'top_causes' in item:
            for cause in item['top_causes']:
                new_cause = cause.copy()
                new_cause['type'] = 'AI_MODEL'
                base_causes.append(new_cause)
        
        merged_map[epc] = {
            "epc_code": epc,
            "anomaly_score": item.get('anomaly_score', 0.0),
            "threshold": item.get('threshold', 0.0),
            #"is_anomaly": item.get('is_anomaly', False),
            "rule_violation_count": 0,
            "causes": base_causes
        }

    # [Phase 2] Rule 결과 처리 (String Split 로직 추가)
    for item in rule_result:
        epc = item['epc_code']
        
        rule_causes = []
        for violation in item['rule_violations']:
            v_copy = violation.copy()
            
            # 1. anomaly_type 추출 및 제거 (pop 사용)
            raw_type = v_copy.pop('anomaly_type', "")
            
            # 2. 세미콜론(;) 기준으로 자르고 공백 제거하여 리스트 생성
            #    예: "Error A; Error B " -> ["Error A", "Error B"]
            reasons_list = [r.strip() for r in raw_type.split(';') if r.strip()]
            
            # 3. 새로운 키 'reasons'에 할당
            v_copy['reasons'] = reasons_list
            

            # 4. 메타데이터 설정
            v_copy['type'] = "BIZ_RULE_INTEGRITY_ERROR" if v_copy['label'] == 2 else "BIZ_RULE_ABNORMAL_DATA"

            del v_copy['label']
            
            rule_causes.append(v_copy)

        if epc not in merged_map:
            merged_map[epc] = {
                "epc_code": epc,
                "anomaly_score": 0.0,
                "threshold": 0.0,
                #"is_anomaly": False,
                "rule_violation_count": 0,
                "causes": []
            }

        merged_map[epc]['rule_violation_count'] = len(rule_causes)
        merged_map[epc]['causes'].extend(rule_causes)
        
        # Step 기준 정렬
        #merged_map[epc]['causes'].sort(key=lambda x: x.get('step', 999))

    return list(merged_map.values())




# ==========================================
# API 엔드포인트
# ==========================================
@app.post("/predict")
async def predict_anomaly(request: Request):
    # 1. 텍스트 읽기 (공통 로직)
    try:
        body_bytes = await request.body()
        text_data = body_bytes.decode('utf-8')
        
        if not text_data.strip():
            raise HTTPException(status_code=400, detail="Empty body")
            
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Invalid encoding. UTF-8 expected.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading body: {str(e)}")

    # DataFrame 변환 (헤더 확인 + 자동 감지)
    content_type = request.headers.get("content-type", "").lower()
    is_json = None

    if "application/json" in content_type:
        is_json = True
    elif "text/csv" in content_type:
        is_json = False

    try:
        # DataFrame 읽기
        df = dataframe_loader.str_to_dataframe(text_data, is_json)

        #pd.set_option('display.max_rows', None, 'display.max_columns', None)
        #print(df.columns)
        #print(df.head())

        check_count = len(df['epc_code'].unique())

        # DataFrame 전처리 & 모델 예측
        predict_result = predict(df)

        # Rule 검증
        rule_result = validate_rule(df)

        merged = merge_and_flatten_report(predict_result, rule_result)


        # 반환
        return {
            'success': True,
            'check_count': check_count,
            'error_count': len(merged),
            'error_report': merged,
        }    
        
    except Exception as e:
        print(f"Prediction Error: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}\n{traceback.format_exc()}")


# 실행 명령 (터미널에서):
# uvicorn main:app --reload --host 0.0.0.0 --port 8000
