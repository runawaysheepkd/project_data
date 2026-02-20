import pandas as pd
import numpy as np
import json
import joblib
from tqdm import tqdm
import os
import gc
from sklearn.preprocessing import MinMaxScaler


# event_step 순서 매핑 정의
EVENT_STEPS = [
    'Aggregation',         # 1
    'WMS_Inbound',         # 2
    'WMS_Outbound',        # 3
    'HUB_Inbound',         # 4
    'HUB_Outbound',        # 5
    'W_Stock_Inbound',     # 6
    'W_Stock_Outbound',    # 7
    'R_Stock_Inbound',     # 8
    'R_Stock_Outbound',    # 9
    'POS_Sell'             # 10
]
STEP_MAP = {step: i+1 for i, step in enumerate(EVENT_STEPS)}


# ==========================================
# 1. 기초 유틸리티 함수
# ==========================================


# 날짜 파싱 함수
def robust_parse_date(series):
    # 1차 시도: 그냥 자동 변환 (가장 빠름)
    try:
        return pd.to_datetime(series)
    except:
        pass
    
    # 2차 시도: 포맷 지정해서 하나씩 시도
    formats = [
        '%Y-%m-%d %H:%M:%S', # "2025-07-01 10:23:39"
        '%Y-%m-%d',          # "2025-07-01"
        '%Y%m%d',            # "20250701"
        '%Y/%m/%d'           # "2025/07/01" (혹시 몰라서)
    ]
    
    result = pd.to_datetime(series, errors='coerce') # 일단 변환 시도
    
    # 여전히 NaT(실패)인 것들만 골라서 다른 포맷으로 재시도
    for fmt in formats:
        mask = result.isnull() # 아직 변환 안 된 행들
        if not mask.any(): break # 다 변환됐으면 종료
        
        try:
            # 해당 포맷으로 변환해서 빈 곳 채우기
            result = result.fillna(pd.to_datetime(series[mask], format=fmt, errors='coerce'))
        except:
            continue
            
    return result


# 거리 계산 (Haversine)
def haversine_np(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c



# 이벤트 타입 수치 매핑
def get_step_score(event_type):
    return STEP_MAP.get(event_type, 0)


# ==========================================
# 2. 리소스 로더 (설정, 스케일러 등)
# ==========================================

def load_resources(save_dir, location_list_path=None):
    """학습된 리소스(Config, Scaler, Map)를 한 번에 로드"""
    resources = {}
    
    # 1. Location List
    if location_list_path and os.path.exists(location_list_path):
        resources['loc_df'] = pd.read_csv(location_list_path)
    else:
        resources['loc_df'] = None

    # 2. Model Config
    try:
        with open(f'{save_dir}/model_config.json', 'r') as f:
            resources['config'] = json.load(f)
    except FileNotFoundError:
        resources['config'] = None

    # 3. Feature Names
    try:
        with open(f'{save_dir}/feature_names.json', 'r') as f:
            resources['feature_names'] = json.load(f)
    except FileNotFoundError:
        resources['feature_names'] = None

    # 4. ID Map
    try:
        with open(f'{save_dir}/id_top_n_map.json', 'r') as f:
            resources['final_id_map'] = json.load(f)
    except FileNotFoundError:
        resources['final_id_map'] = None

    # 5. Scaler
    try:
        resources['scaler'] = joblib.load(f'{save_dir}/scaler.pkl')
    except FileNotFoundError:
        resources['scaler'] = None
        
    return resources

# ==========================================
# 3. 핵심 전처리 함수 (Train/API 공용)
# ==========================================
def preprocess_dataframe(df, loc_df=None, id_map=None, feature_names=None, scaler=None, save_train_ready=False, is_eval=False):
    """
    df: 입력 데이터프레임
    is_train: 학습 모드 여부 (True면 fit을 위한 전처리, False면 API용 transform)
    """

    # 위치 정보 매핑
    if loc_df is not None:
         df = pd.merge(df, loc_df[['location_id', 'lat', 'lon']], on='location_id', how='left')
 
    # 날짜 변환 적용
    #print("날짜 변환 시작...")
    df['event_time'] = robust_parse_date(df['event_time'])
    df['manufacture_date'] = robust_parse_date(df['manufacture_date'])
    df['expiry_date'] = robust_parse_date(df['expiry_date'].astype(str))
 
    # 결과 확인
    null_cnt = df['manufacture_date'].isnull().sum()
    if null_cnt > 0:
        print(f"⚠️ 경고: 여전히 변환 실패한 데이터 {null_cnt}건 발생 (삭제 처리)")
        df = df.dropna(subset=['event_time', 'manufacture_date', 'expiry_date'])
    else:
        #print("✨ 모든 날짜 변환 성공!")
        pass
 
    # 날짜 전처리 계속
    df['days_to_expiry'] = (df['expiry_date'] - df['event_time']).dt.days
    df['days_since_mfg'] = (df['event_time'] - df['manufacture_date']).dt.days
    df['event_weekday'] = df['event_time'].dt.dayofweek
    df['event_hour'] = df['event_time'].dt.hour
 
    # 정렬 (EPC별, 시간순)
    df = df.sort_values(by=['epc_code', 'event_time'])
 
    # 이전 좌표 및 시간 가져오기
    # 위경도 컬럼명이 lat, lon (location_list.csv 기준)
    if 'lat' in df.columns and 'lon' in df.columns:
        df['prev_lat'] = df.groupby('epc_code')['lat'].shift(1)
        df['prev_lon'] = df.groupby('epc_code')['lon'].shift(1)
        df['prev_time'] = df.groupby('epc_code')['event_time'].shift(1)
 
        # 거리 (km)
        df['dist_km'] = haversine_np(
            df['prev_lat'].fillna(df['lat']), 
            df['prev_lon'].fillna(df['lon']), 
            df['lat'], df['lon']
        )
        
        # 시간 차이 (시간 단위 h)
        # 0인 경우 나눗셈 에러 방지 위해 아주 작은 값(1초) 대체
        time_diff_sec = (df['event_time'] - df['prev_time']).dt.total_seconds().fillna(0)
        time_diff_hour = time_diff_sec / 3600.0
        safe_duration = time_diff_hour.replace(0, 1/3600) 
        
        # 속도 (km/h)
        df['speed_kmh'] = df['dist_km'] / safe_duration
        
        # 첫 행(shift로 인한 NaN) 처리 -> 속도 0
        df.loc[df['prev_time'].isnull(), 'speed_kmh'] = 0
        df.loc[df['prev_time'].isnull(), 'dist_km'] = 0
 
        # 시간 델타(분 단위)
        df['time_delta_min'] = time_diff_sec / 60.0
 
        # 임시 컬럼 삭제
        df = df.drop(columns=['prev_lat', 'prev_lon', 'prev_time'])
    else:
        print("⚠️ 위경도 컬럼(lat, lon)이 없어 속도 계산 실패")
 
 
    # event_type 에 대한 순서 맵핑
    df['event_type'] = df['event_type'].apply(get_step_score)
    
    # event_type 변화 정도 맵핑
    df['event_type_diff'] = df['event_type'].diff().fillna(0).abs()
    is_new_epc = df['epc_code'] != df['epc_code'].shift(1)
    df.loc[is_new_epc, 'event_type_diff'] = 0.0  # 첫 step은 0으로 설정
 
    # hub_type의 지역 코드 추출
    df['region_code'] = df['hub_type'].apply(lambda x: str(x).split('_')[0])
 
    # ==========================================================
 
    # 불필요 컬럼 삭제
    cols_to_drop = [
        'location_id',
        'source_file', 
        'epc_header', 'epc_company', 'epc_product', 'epc_lot', 'epc_manufacture', 'epc_serial',
        'manufacture_date', 'expiry_date',
        # 'scan_location', 'epc_code', 'event_time', 'label' -> 이건 나중에 시퀀스 때 뺌
        'lat', 'lon', # 계산 끝났으니 삭제.
        'location_id','business_step',
        'hub_type', # 정보 과다로 제거
        'product_name' # epc_product와 1:1 매칭됨
    ]
    df_clean = df.drop(columns=cols_to_drop, errors='ignore')
 
    # 적용할 ID 컬럼들
    id_cols_to_reduce = ['operator_id', 'device_id']
 
    # (ID Map 생성은 별도 함수 fit_scaler_incremental에서 수행함)
    if id_map is not None:
        for col in id_cols_to_reduce:
            if col in df_clean.columns and col in id_map:
                top_vals = set(id_map[col])
                df_clean[col] = df_clean[col].apply(lambda x: x if x in top_vals else 'Others')
    else:
        pass 
 
    
 
    # 인코딩
    categorical_cols = ['operator_id', 'device_id', 'region_code']
    df_encoded = pd.get_dummies(df_clean, columns=categorical_cols, prefix=categorical_cols, dtype=int)
 
 
 
    # 저장
    if save_train_ready:
        df_encoded.to_csv('train_ready.csv', index=False, encoding='utf-8-sig')
        print("✓ 학습용 데이터 'train_ready.csv' 저장 완료!")
 
    #df_encoded.to_csv('test1.csv', index=False, encoding='utf-8-sig')

    # 9. Feature Alignment & Scaling (API 모드일 때 필수)
    if is_eval and feature_names is not None and scaler is not None:
        valid_epcs = df_encoded['epc_code'].values 
        # 학습된 컬럼 순서로 강제 정렬 (없는 건 0)
        df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)
        # 스케일링 적용
        scaled_values = scaler.transform(df_encoded)
        # 다시 DataFrame으로 (컬럼명 유지)
        df_encoded = pd.DataFrame(scaled_values, columns=feature_names)

        df_encoded['temp_epc'] = valid_epcs

    #df_encoded.to_csv('test2.csv', index=False, encoding='utf-8-sig')
    

    return df_encoded




# ==========================================
# 스케일러 사전 학습 (Partial Fit)
# ==========================================
def fit_scaler_incremental(parquet_files, SAVE_DIR, loc_df):
    print("📊 [Phase 1] 전체 데이터 스캔하여 ID Map 확정 중 (All Unique)...")
    
    unique_ids = {
        'operator_id': set(),
        'device_id': set()
    }
    
    # 유니크 값 수집
    for file_path in tqdm(parquet_files, desc="Scanning Unique IDs"):
        # 필요한 컬럼만 로드
        try:
            df = pd.read_parquet(file_path, columns=['operator_id', 'device_id'])
            
            # 결측치 제거 후 set에 추가
            unique_ids['operator_id'].update(df['operator_id'].dropna().unique())
            unique_ids['device_id'].update(df['device_id'].dropna().unique())
            
        except Exception as e:
            print(f"⚠️ 파일 로드 에러 ({file_path}): {e}")
            continue
            
    # Map 확정 및 저장
    final_id_map = {}
    
    for col, val_set in unique_ids.items():
        # 정렬하여 리스트로 변환 (순서 고정)
        sorted_vals = sorted(list(val_set))
        final_id_map[col] = [int(x) for x in sorted_vals]  #  numpy.int64 -> python int로 변환
        print(f"✅ {col}: 총 {len(sorted_vals)}개 ID 확정")

    # 저장
    with open(f'{SAVE_DIR}/id_top_n_map.json', 'w') as f:
        json.dump(final_id_map, f)
    
    print("💾 id_top_n_map.json 저장 완료")

    # ---------------------------------------------------------
    
    print("\n📊 [Phase 2] Feature 목록 확정 중...")
    unique_features = set()
    
    # 모든 파일에서 나올 수 있는 One-Hot 컬럼 수집
    for file_path in tqdm(parquet_files, desc="Scanning Features"):
        df = pd.read_parquet(file_path)
        
        # ID Map 적용
        df_encoded = preprocess_dataframe(df, loc_df=loc_df, id_map=final_id_map)
        
        #print("df_encoded.columns", list(df_encoded.columns))

        # 컬럼명 수집 (메타데이터 제외)
        cols = [c for c in df_encoded.columns if c not in ['label', 'epc_code', 'event_time', 'scan_location']]
        unique_features.update(cols)
        #print("unique_features", list(unique_features))
        del df, df_encoded
        gc.collect()

    feature_names = sorted(list(unique_features))
    with open(f'{SAVE_DIR}/feature_names.json', 'w') as f:
        json.dump(feature_names, f)
    print(f"✅ 전체 Feature 목록 확정: {len(feature_names)}개")

    # ---------------------------------------------------------

    print("\n📊 [Phase 3] 스케일러 학습 (Partial Fit)...")
    scaler = MinMaxScaler()
    
    # 스케일러 학습
    for file_path in tqdm(parquet_files, desc="Fitting Scaler"):
        df = pd.read_parquet(file_path)
        
        # ID Map 적용
        df_encoded = preprocess_dataframe(df, loc_df=loc_df, id_map=final_id_map)
        
        # One-Hot 인코딩이 안 된 컬럼(파일에 없던 데이터) 처리
        # feature_names에 있는 모든 컬럼을 강제로 맞춤 (없으면 0, 순서 통일)
        df_align = df_encoded.reindex(columns=feature_names, fill_value=0)
        
        scaler.partial_fit(df_align)
        
        del df, df_encoded, df_align
        gc.collect()
        
    joblib.dump(scaler, f'{SAVE_DIR}/scaler.pkl')
    print("✅ 스케일러 학습 및 저장 완료!")
    
    return scaler, feature_names, final_id_map




def create_sequences(df_scaled, seq_len=20):
    """API용 시퀀스 생성기 (Numpy 방식)"""
    # df_scaled: 스케일링이 완료된 데이터프레임 (temp_epc 포함 가능)
    # epc_col: 그룹핑할 EPC 리스트 (없으면 df 내부에 temp_epc가 있어야 함)
    
    # 1. EPC 정보가 별도 리스트로 왔다면 임시 부착
    #if epc_col is not None:
    #    df_scaled['temp_epc'] = epc_col
    #elif 'temp_epc' not in df_scaled.columns:
    #     raise ValueError("EPC information missing for sequence creation")
         
    sequences = []
    epc_list = []
    
    # Numpy 변환
    feature_cols = [c for c in df_scaled.columns if c not in ['temp_epc']]
    
    grouped = df_scaled.groupby('temp_epc', sort=False)
    
    for epc, group in grouped:
        seq = group[feature_cols].values.astype(np.float32)
        
        if len(seq) < seq_len:
            pad_len = seq_len - len(seq)
            seq = np.pad(seq, ((0, pad_len), (0, 0)), 'constant')
        else:
            seq = seq[:seq_len]
            
        sequences.append(seq)
        epc_list.append(epc)
        
    return np.array(sequences, dtype=np.float32), epc_list
