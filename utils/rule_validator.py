import pandas as pd
import math
import numpy as np

import dataframe_loader


# -------------------------------------------------------
# 마스터 데이터 정의
# -------------------------------------------------------

# (1) Business Step <-> Event Type 매핑 규칙
# Key: event_type, Value: allowed business_step
EVENT_TO_BUSINESS_MAP = {
    "Aggregation": "Factory",
    "WMS_Inbound": "WMS",
    "WMS_Outbound": "WMS",
    "HUB_Inbound": "Logistics_HUB",
    "HUB_Outbound": "Logistics_HUB",
    "W_Stock_Inbound": "W_Stock_Inbound",
    "W_Stock_Outbound": "W_Stock_Outbound",
    "R_Stock_Inbound": "R_Stock_Inbound",
    "R_Stock_Outbound": "R_Stock_Outbound",
    "POS_Sell": "POS_Sell"
}

# (2) Location Master Data (ID -> Name, Lat, Lon, Initial)
# location_id를 Key로 사용
LOCATION_MASTER = {}

# (3) 기타 참조 데이터
OPERATOR_MAP = {}
ALLOWED_PRODUCT_LOT = {}
ALLOWED_COMBINATIONS = set()

EVENT_RANK = {
    "Aggregation": 1, "WMS_Inbound": 2, "WMS_Outbound": 3,
    "HUB_Inbound": 4, "HUB_Outbound": 5, "W_Stock_Inbound": 6, "W_Stock_Outbound": 7,
    "R_Stock_Inbound": 8, "R_Stock_Outbound": 9, "POS_Sell": 10
}

FLOW_RULES = {
    "Aggregation": ["WMS_Inbound"],
    "WMS_Inbound": ["WMS_Outbound"],
    "WMS_Outbound": ["HUB_Inbound"],
    "HUB_Inbound": ["HUB_Outbound"],
    "HUB_Outbound": ["HUB_Inbound", "W_Stock_Inbound"],
    "W_Stock_Inbound": ["W_Stock_Outbound"],
    "W_Stock_Outbound": ["W_Stock_Inbound", "R_Stock_Inbound"],
    "R_Stock_Inbound": ["R_Stock_Outbound"],
    "R_Stock_Outbound": ["POS_Sell","R_Stock_Inbound"],
    "POS_Sell": []
}
ALLOWED_END_STATES = ["WMS_Inbound", "HUB_Inbound", "W_Stock_Inbound", "R_Stock_Inbound", "POS_Sell"]


def set_master_data(data):
    """외부에서 주입받은 마스터 데이터로 전역 변수 초기화"""
    global LOCATION_MASTER, OPERATOR_MAP, ALLOWED_PRODUCT_LOT, ALLOWED_COMBINATIONS
    
    LOCATION_MASTER = data.get('location_master', {})
    OPERATOR_MAP = data.get('operator_map', {})
    ALLOWED_PRODUCT_LOT = data.get('allowed_product_lot', {})
    ALLOWED_COMBINATIONS = data.get('allowed_combinations', set())
    print(f"[RuleValidator] Master data initialized. Locations: {len(LOCATION_MASTER)}, Products: {len(ALLOWED_PRODUCT_LOT)}")

# -------------------------------------------------------
# Helper Functions
# -------------------------------------------------------

def calculate_distance(coord1, coord2):
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    R = 6371
    dLat = math.radians(lat2 - lat1)
    dLon = math.radians(lon2 - lon1)
    a = math.sin(dLat / 2) * math.sin(dLat / 2) + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
        math.sin(dLon / 2) * math.sin(dLon / 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def check_integrity(row):
    reasons = []

    # 1. Missing Values
    if row.isnull().any():
        missing_cols = row.index[row.isnull()].tolist()
        reasons.append(f"Missing Values in: {missing_cols}")

    # 2. Location ID Validation (Scan Location Name Match & Initial Match)
    loc_id = row['location_id']
    hub_type_str = str(row['hub_type'])
    scan_loc_str = str(row['scan_location'])

    if loc_id in LOCATION_MASTER:
        master_info = LOCATION_MASTER[loc_id]
        
        # (A) Scan Location Name Matching
        if scan_loc_str != master_info['name']:
            reasons.append(f"Scan Location Name Mismatch: Expected '{master_info['name']}', got '{scan_loc_str}'")
        
        # (B) HubType Initial Matching
        expected_initial = master_info['initial']
        if not hub_type_str.startswith(expected_initial):
            reasons.append(f"HubType Initial Mismatch: Expected '{expected_initial}...', got '{hub_type_str}'")
    else:
        reasons.append(f"Unknown Location ID: {loc_id}")

    # 3. Business Step & Event Type Matching
    expected_step = EVENT_TO_BUSINESS_MAP.get(row['event_type'])
    if expected_step:
        if row['business_step'] != expected_step:
            reasons.append(f"Business Step Mismatch: Event '{row['event_type']}' requires '{expected_step}', got '{row['business_step']}'")
    else:
        reasons.append(f"Unknown Event Type: {row['event_type']}")

    # 4. Device ID
    if row['operator_id'] != row['device_id']: reasons.append("DeviceID mismatch")
    
    # 5. Operator ID
    try:
        region_code = hub_type_str.split('_')[0]
        if region_code in OPERATOR_MAP and row['operator_id'] not in OPERATOR_MAP[region_code]:
            reasons.append(f"Invalid Operator for {region_code}")
    except: pass

    # 6. EPC Code
    try:
        parts = str(row['epc_code']).split('.')
        if len(parts) != 6: reasons.append("EPC format invalid")
        else:
            if parts[0] != str(row['epc_header']).zfill(3): reasons.append("EPC Header mismatch")
            if parts[1] != str(row['epc_company']).zfill(7): reasons.append("EPC Company mismatch")
            if parts[2] != str(row['epc_product']).zfill(7): reasons.append("EPC Product mismatch")
            if parts[3] != str(row['epc_lot']).zfill(6): reasons.append("EPC Lot mismatch")
            m_date_compact = str(row['manufacture_date']).replace('-', '').split(' ')[0]
            if parts[4] != m_date_compact: reasons.append("EPC Manufacture Date mismatch")
            if parts[5] != str(row['epc_serial']).zfill(9): reasons.append("EPC Serial mismatch")
    except: reasons.append("EPC Check Error")

    # 7. Reference Data
    if row['epc_company'] not in [8805843, 8809437, 8804823]: reasons.append("Unknown Company ID")
    if row['epc_product'] in ALLOWED_PRODUCT_LOT and row['epc_lot'] not in ALLOWED_PRODUCT_LOT[row['epc_product']]:
        reasons.append("Invalid Lot for Product")
    elif row['epc_product'] not in ALLOWED_PRODUCT_LOT: reasons.append("Unknown Product ID")

    if (row['epc_company'], row['epc_product'], row['product_name']) not in ALLOWED_COMBINATIONS:
        reasons.append("Invalid Comp-Prod-Name Combo")
        
    # 8. Expiry Date
    if pd.notnull(row['event_time_dt']) and pd.notnull(row['expiry_date_dt']):
        if row['event_time_dt'].date() > row['expiry_date_dt'].date():
                reasons.append("Event after Expiry Date")

    if reasons: return 2, "; ".join(reasons)
    return 0, ""

def calculate_distance_vectorized(lat1, lon1, lat2, lon2):
    """Haversine 공식 벡터화"""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c












def validate_rule(df):
    # -------------------------------------------------------
    # 1. 전처리 및 정렬 (Global Sorting)
    # -------------------------------------------------------
    try:
        df['event_time_dt'] = pd.to_datetime(df['event_time'], errors='coerce')
        df['expiry_date_dt'] = pd.to_datetime(df['expiry_date'].astype(str), format='%Y%m%d', errors='coerce')
    except Exception as e:
        return f"CSV 파싱/로드 오류: {str(e)}"

    df['label'] = 0
    df['anomaly_type'] = ""
    df['event_rank'] = df['event_type'].map(EVENT_RANK).fillna(99)

    # [핵심] 전체 데이터를 EPC -> 시간 -> Rank 순으로 정렬
    # 이렇게 하면 GroupBy 없이도 Shift 연산으로 이전 행 참조 가능
    df.sort_values(by=['epc_code', 'event_time_dt', 'event_rank'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # -------------------------------------------------------
    # 2. 무결성 검사 (Integrity Check)
    # -------------------------------------------------------
    # 로직 복잡도에 따라 apply 사용 (벡터화가 가능하다면 조건문이 더 빠름)
    # 기존 check_integrity 함수 재사용
    integrity_results = df.apply(check_integrity, axis=1)
    
    # 결과 적용
    labels = integrity_results.apply(lambda x: x[0])
    reasons = integrity_results.apply(lambda x: x[1])
    
    mask_integrity = (labels == 2)
    df.loc[mask_integrity, 'label'] = 2
    df.loc[mask_integrity, 'anomaly_type'] = reasons[mask_integrity]

    # -------------------------------------------------------
    # 3. 정적 데이터 일관성 (Inconsistent Static Data)
    # -------------------------------------------------------
    # Label 2가 아닌 행들에 대해, 그룹별 첫 번째 값과 비교
    # transform('first')는 그룹 내 모든 행에 첫 번째 값을 복사해줌
    valid_rows_mask = df['label'] != 2
    
    first_products = df.groupby('epc_code')['product_name'].transform('first')
    first_expiries = df.groupby('epc_code')['expiry_date'].transform('first')
    
    mask_static = valid_rows_mask & (
        (df['product_name'] != first_products) | 
        (df['expiry_date'] != first_expiries)
    )
    
    df.loc[mask_static, 'label'] = 2
    df.loc[mask_static, 'anomaly_type'] = "Inconsistent Static Data"

    # -------------------------------------------------------
    # 4. 흐름 및 속도 검사 (Flow & Speed) - Vectorized
    # -------------------------------------------------------
    # [핵심] Label 2인 행은 흐름 계산에서 제외 ("continue" 효과)
    # 이를 위해 유효한 행들만 추출하여 별도 DataFrame(View) 생성
    valid_mask = df['label'] != 2
    df_valid = df[valid_mask].copy()

    # 이전 행 데이터 가져오기 (Shift)
    df_valid['prev_epc'] = df_valid['epc_code'].shift(1)
    df_valid['prev_time'] = df_valid['event_time_dt'].shift(1)
    df_valid['prev_event'] = df_valid['event_type'].shift(1)
    df_valid['prev_rank'] = df_valid['event_rank'].shift(1)
    df_valid['prev_loc_name'] = df_valid['scan_location'].shift(1)
    df_valid['prev_loc_id'] = df_valid['location_id'].shift(1)

    # 같은 EPC 그룹 내인지 확인
    is_same_epc = df_valid['epc_code'] == df_valid['prev_epc']

    # --- 에러 메시지 누적을 위한 임시 리스트 ---
    # 벡터화 연산 후 조건에 맞는 메시지를 합치기 위함
    error_msgs = pd.Series(["" for _ in range(len(df_valid))], index=df_valid.index)

    # [A. Start State]
    # 같은 EPC가 아니거나(첫 행), 이전 데이터가 없는데 Aggregation이 아님
    mask_invalid_start = (~is_same_epc) & (df_valid['event_type'] != "Aggregation")
    error_msgs[mask_invalid_start] += "; Invalid Start State: " + df_valid.loc[mask_invalid_start, 'event_type']

    # [B. Flow Check]
    # 1. Valid Transitions Set 생성 (검색 속도 최적화)
    valid_transitions = set()
    for prev, next_list in FLOW_RULES.items():
        for nxt in next_list:
            valid_transitions.add((prev, nxt))
    
    # 2. 현재 전이(Transition) 확인
    # Zip을 이용해 튜플 리스트 생성 후 Set 조회 (Pandas Apply보다 빠름)
    transitions = list(zip(df_valid['prev_event'], df_valid['event_type']))
    is_valid_transition = [t in valid_transitions for t in transitions]
    
    # 마스크 생성 (같은 EPC이면서 전이가 유효하지 않은 경우)
    mask_flow_issue = is_same_epc & (~pd.Series(is_valid_transition, index=df_valid.index))
    
    # 3. Rank 비교 (Back to Past vs Invalid Flow)
    mask_back_past = mask_flow_issue & (df_valid['event_rank'] < df_valid['prev_rank'])
    mask_invalid_flow = mask_flow_issue & (~mask_back_past)

    # 메시지 추가
    if mask_back_past.any():
        msg = "; Time/Flow Anomaly (Back to Past): " + df_valid['prev_event'] + " -> " + df_valid['event_type']
        error_msgs[mask_back_past] += msg[mask_back_past]
    
    if mask_invalid_flow.any():
        msg = "; Invalid Flow: " + df_valid['prev_event'] + " -> " + df_valid['event_type']
        error_msgs[mask_invalid_flow] += msg[mask_invalid_flow]

    # [C. Speed Check]
    # 시간 차이 (시간 단위)
    time_diff = (df_valid['event_time_dt'] - df_valid['prev_time']).dt.total_seconds() / 3600.0
    
    # 좌표 매핑 (Vectorized Map)
    def get_coord(loc_id):
        if pd.isna(loc_id):
            return (np.nan, np.nan)
        
        # ID를 정수형으로 변환하여 매핑 시도
        try:
            clean_id = int(float(loc_id)) 
            info = LOCATION_MASTER.get(clean_id)
            if info:
                return info['coord']
            else:
                print('없어', loc_id)
        except:
            pass
        return (np.nan, np.nan)

    # map 함수 적용
    coords_curr = df_valid['location_id'].map(get_coord)
    coords_prev = df_valid['prev_loc_id'].map(get_coord)
    
    # 거리 계산
    # x[0]은 위도, x[1]은 경도
    lat1 = coords_prev.apply(lambda x: x[0] if isinstance(x, tuple) else np.nan)
    lon1 = coords_prev.apply(lambda x: x[1] if isinstance(x, tuple) else np.nan)
    lat2 = coords_curr.apply(lambda x: x[0] if isinstance(x, tuple) else np.nan)
    lon2 = coords_curr.apply(lambda x: x[1] if isinstance(x, tuple) else np.nan)
    dist_km = calculate_distance_vectorized(np.array(lat1), np.array(lon1), np.array(lat2), np.array(lon2))

    # 속도 위반
    MAX_SPEED_THRESHOLD = 200.0
    speed = dist_km / time_diff
    
    mask_impossible_speed = is_same_epc & (time_diff > 0) & (speed > MAX_SPEED_THRESHOLD)
    mask_teleport = is_same_epc & (time_diff == 0) & (dist_km > 0)

    if mask_impossible_speed.any():
        # f-string 포맷팅을 벡터화하기 위해 문자열 연산 사용
        # (speed 값을 문자열로 변환하여 결합)
        speed_str = speed[mask_impossible_speed].round(1).astype(str)
        error_msgs[mask_impossible_speed] += "; Impossible Speed: " + speed_str + " km/h"

    if mask_teleport.any():
        dist_str = pd.Series(dist_km)[mask_teleport].round(1).astype(str)
        error_msgs[mask_teleport] += "; Teleportation Error: Moved " + dist_str + " km in 0 time"

    # [D. Factory-Warehouse Mapping]
    mask_fw = is_same_epc & (df_valid['prev_event'] == "Aggregation") & (df_valid['event_type'] == "WMS_Inbound")
    
    # 예상 창고 매핑
    expected_wh = df_valid['prev_loc_name'] + "창고"
    mask_fw_error = mask_fw & (df_valid['scan_location'] != expected_wh)

    if mask_fw_error.any():
        msg = "; Invalid Factory-Warehouse Pair: " + df_valid['prev_loc_name'] + " -> " + df_valid['scan_location']
        error_msgs[mask_fw_error] += msg[mask_fw_error]

    # [E. End State]
    # 다음 행의 EPC가 다르거나(그룹 끝), 다음 행이 NaN(데이터 끝)
    next_epc = df_valid['epc_code'].shift(-1)
    is_last_row = (df_valid['epc_code'] != next_epc) | next_epc.isna()
    
    mask_end_error = is_last_row & (~df_valid['event_type'].isin(ALLOWED_END_STATES))
    if mask_end_error.any():
        error_msgs[mask_end_error] += "; Abnormal End State: " + df_valid.loc[mask_end_error, 'event_type']

    # -------------------------------------------------------
    # 5. 결과 업데이트
    # -------------------------------------------------------
    # 에러 메시지가 있는 행 찾기
    has_error = error_msgs != ""
    
    # df_valid에 임시 저장
    df_valid.loc[has_error, 'label'] = 1
    # 앞의 "; " 제거 및 기존 anomaly_type이 있다면 병합
    df_valid.loc[has_error, 'anomaly_type'] = error_msgs[has_error].str.lstrip("; ")

    # 원본 DF에 반영 (Index 기준 업데이트)
    # update 메서드는 NaN을 무시하므로, 에러가 있는 행만 명시적으로 할당
    target_idx = df_valid[has_error].index
    df.loc[target_idx, 'label'] = 1
    df.loc[target_idx, 'anomaly_type'] = df_valid.loc[target_idx, 'anomaly_type']

    return df.drop(columns=['event_time_dt', 'event_rank', 'expiry_date_dt'])



if __name__ == "__main__":
    from master_data_client import get_constants 
    set_master_data(get_constants())

#     content = """scan_location,location_id,hub_type,business_step,event_type,operator_id,device_id,epc_code,epc_header,epc_company,epc_product,epc_lot,epc_manufacture,epc_serial,product_name,event_time,manufacture_date,expiry_date
# 양산공장,3,YGS_Factory,Factory,Aggregation,3,3,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-01-21 18:41,2025-01-21 18:41,20250720
# 양산공장창고,9,YGS_WMS_Inbound,WMS,WMS_Inbound,9,3,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-01-22 1:21,2025-01-21 18:41,20250720
# 양산공장창고,9,YGS_WMS_Outbound,WMS,WMS_Outbound,9,9,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-02-03 2:41,2025-01-21 18:41,20250720
# 경북물류센터,19,KB_Logi_HUB_Inbound,Logistics_HUB,HUB_Inbound,149,149,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-02-03 5:57,2025-01-21 18:41,20250720
# 경북물류센터,19,KB_Logi_HUB_Outbound,Logistics_HUB,HUB_Outbound,149,149,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-03-08 3:27,2025-01-21 18:41,20250720
# 경북_도매상2,43,KB_WS2_Stock_Inbound,W_Stock_Inbound,W_Stock_Inbound,137,137,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-03-08 5:36,2025-01-21 18:41,20250720
# 경북_도매상2,43,KB_WS2_Stock_Outbound,W_Stock_Outbound,W_Stock_Inbound,137,137,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-04-07 1:25,2025-01-21 18:41,20250720
# 경북_도매상2_권역_소매상2,146,KB_WS2_Rsell2_Stock_Inbound,R_Stock_Inbound,R_Stock_Inbound,158,158,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-04-07 10:52,2025-01-21 18:41,20250720
# 경북_도매상2_권역_소매상2,146,KB_WS2_Rsell2_Stock_Outbound,R_Stock_Outbound,R_Stock_Outbound,158,158,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-04-30 4:27,2025-01-21 18:41,20250720
# 경북_도매상2_권역_소매상2,146,KB_WS2_Rsell2_POS_Sell,POS_Sell,POS_Sell,158,158,001.8804823.1293291.010004.20250121.000002378,1,8804823,1293291,10004,20250121,2378,Product 4,2025-05-28 14:37,2025-01-21 18:41,20250720
# """

    content = """scan_location,location_id,hub_type,business_step,event_type,operator_id,device_id,epc_code,epc_header,epc_company,epc_product,epc_lot,epc_manufacture,epc_serial,product_name,event_time,manufacture_date,expiry_date,aaa,bbb
화성공장,2,HWS_Factory,Factory,Aggregation,7,7,001.8804823.4282032.050007.20250804.000000005,1,8804823,4282032,50007,20250804,5,Product 7,2025-08-04 12:23,2025-08-04 12:23,20260131,0,Normal
화성공장창고,7,HWS_WMS_Inbound,WMS,WMS_Inbound,7,7,001.8804823.4282032.050007.20250804.000000005,1,8804823,4282032,50007,20250804,5,Product 7,2025-08-04 12:53,2025-08-04 12:23,20260131,0,Normal
화성공장창고,7,HWS_WMS_Outbound,WMS,WMS_Outbound,7,7,001.8804823.4282032.050007.20250804.000000005,1,8804823,4282032,50007,20250804,5,Product 7,2025-09-11 23:14,2025-08-04 12:23,20260131,0,Normal
경북물류센터,19,KB_Logi_HUB_Inbound,Logistics_HUB,HUB_Inbound,143,143,001.8804823.4282032.050007.20250804.000000005,1,8804823,4282032,50007,20250804,5,Product 7,2025-09-11 23:15,2025-08-04 12:23,20260131,1,Speed_Violation
경북물류센터,19,KB_Logi_HUB_Outbound,Logistics_HUB,HUB_Outbound,143,143,001.8804823.4282032.050007.20250804.000000005,1,8804823,4282032,50007,20250804,5,Product 7,2025-10-04 22:18,2025-08-04 12:23,20260131,0,Normal
전남_도매상3,39,JN_WS3_Stock_Inbound,W_Stock_Inbound,W_Stock_Inbound,17,17,001.8804823.4282032.050007.20250804.000000005,1,8804823,4282032,50007,20250804,5,Product 7,2025-10-05 3:34,2025-08-04 12:23,20260131,0,Normal
"""

    pd.set_option('display.max_colwidth', None)

    #with open('../../data_input/data/logistics_data_defects_part_0.csv', mode='r', encoding='utf-8-sig') as file:
    #    content = file.read()

    df = dataframe_loader.str_to_dataframe(content, is_json=False)

    result_df = validate_rule(df)
    print(result_df[['epc_code', 'event_type', 'label', 'anomaly_type']])

    #df_label_only = result_df[['epc_code', 'label']].drop_duplicates()

    result_df.to_csv('validate_result3.csv', index=False, encoding='utf-8-sig')
