import pandas as pd
import random
import os
import gc
from datetime import datetime, timedelta
from joblib import Parallel, delayed
import multiprocessing

# ==========================================
# 1. 설정 및 기초 데이터
# ==========================================

OUTPUT_DIR = "logistics_data_test7_ok"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

TOTAL_ITEMS = 1000 # 10_000_000
FILE_COUNT = 1#50
ITEMS_PER_FILE = TOTAL_ITEMS // FILE_COUNT
NUM_CORES = 5 # max(1, multiprocessing.cpu_count() - 2)
ANOMALY_RATIO = 0.0 # 0.05 
DEFECT_RATIO = 0.0 #0.3    # 이상 데이터 중 무결성 오류(Label 2)의 비율 (30%)

SAVE_CSV = True   # parquet 뿐만 아니라 CSV도 저장 여부


BASE_DATE = datetime(2024, 1, 1)

# [New] 실제 데이터 통계 기반 (단위: 분)
# (Mean, Std_Dev, Min_Limit)
TIME_STATS = {
    "Agg_to_WMS_In": (172, 135, 30),
    "WMS_Storage": (28253, 15116, 60),
    "WMS_to_HUB": (311, 149, 60),
    "HUB_Storage": (28096, 14744, 60),
    "HUB_to_WS": (336, 154, 60),
    "WS_Storage": (25503, 13538, 60),
    "WS_to_RS": (316, 159, 60),
    "RS_Storage": (25901, 15275, 60),
    "RS_to_Sell": (26614, 15186, 60)
}

# ---------------------------------------------------------
# 상수 데이터 (반드시 포함)
# ---------------------------------------------------------
LOCATION_MAPPING_DATA = [
  {"location_id": 2, "scan_location": "화성공장"},
  {"location_id": 7, "scan_location": "화성공장창고"},
  {"location_id": 15, "scan_location": "전북물류센터"},
  {"location_id": 19, "scan_location": "경북물류센터"},
  {"location_id": 17, "scan_location": "전남물류센터"},
  {"location_id": 29, "scan_location": "전북_도매상1"},
  {"location_id": 41, "scan_location": "경북_도매상1"},
  {"location_id": 104, "scan_location": "전북_도매상3_권역_소매상3"},
  {"location_id": 86, "scan_location": "전북_도매상1_권역_소매상3"},
  {"location_id": 89, "scan_location": "전북_도매상2_권역_소매상1"},
  {"location_id": 98, "scan_location": "전북_도매상3_권역_소매상1"},
  {"location_id": 101, "scan_location": "전북_도매상3_권역_소매상2"},
  {"location_id": 83, "scan_location": "전북_도매상1_권역_소매상2"},
  {"location_id": 80, "scan_location": "전북_도매상1_권역_소매상1"},
  {"location_id": 92, "scan_location": "전북_도매상2_권역_소매상2"},
  {"location_id": 95, "scan_location": "전북_도매상2_권역_소매상3"},
  {"location_id": 140, "scan_location": "경북_도매상1_권역_소매상3"},
  {"location_id": 137, "scan_location": "경북_도매상1_권역_소매상2"},
  {"location_id": 134, "scan_location": "경북_도매상1_권역_소매상1"},
  {"location_id": 155, "scan_location": "경북_도매상3_권역_소매상2"},
  {"location_id": 158, "scan_location": "경북_도매상3_권역_소매상3"},
  {"location_id": 146, "scan_location": "경북_도매상2_권역_소매상2"},
  {"location_id": 149, "scan_location": "경북_도매상2_권역_소매상3"},
  {"location_id": 152, "scan_location": "경북_도매상3_권역_소매상1"},
  {"location_id": 143, "scan_location": "경북_도매상2_권역_소매상1"},
  {"location_id": 1, "scan_location": "인천공장"},
  {"location_id": 5, "scan_location": "인천공장창고"},
  {"location_id": 13, "scan_location": "수도권물류센터"},
  {"location_id": 23, "scan_location": "수도권_도매상1"},
  {"location_id": 43, "scan_location": "경북_도매상2"},
  {"location_id": 25, "scan_location": "수도권_도매상2"},
  {"location_id": 39, "scan_location": "전남_도매상3"},
  {"location_id": 33, "scan_location": "전북_도매상3"},
  {"location_id": 27, "scan_location": "수도권_도매상3"},
  {"location_id": 74, "scan_location": "수도권_도매상3_권역_소매상2"},
  {"location_id": 65, "scan_location": "수도권_도매상2_권역_소매상2"},
  {"location_id": 71, "scan_location": "수도권_도매상3_권역_소매상1"},
  {"location_id": 56, "scan_location": "수도권_도매상1_권역_소매상2"},
  {"location_id": 77, "scan_location": "수도권_도매상3_권역_소매상3"},
  {"location_id": 68, "scan_location": "수도권_도매상2_권역_소매상3"},
  {"location_id": 59, "scan_location": "수도권_도매상1_권역_소매상3"},
  {"location_id": 62, "scan_location": "수도권_도매상2_권역_소매상1"},
  {"location_id": 53, "scan_location": "수도권_도매상1_권역_소매상1"},
  {"location_id": 110, "scan_location": "전남_도매상1_권역_소매상2"},
  {"location_id": 128, "scan_location": "전남_도매상3_권역_소매상2"},
  {"location_id": 119, "scan_location": "전남_도매상2_권역_소매상2"},
  {"location_id": 122, "scan_location": "전남_도매상2_권역_소매상3"},
  {"location_id": 113, "scan_location": "전남_도매상1_권역_소매상3"},
  {"location_id": 125, "scan_location": "전남_도매상3_권역_소매상1"},
  {"location_id": 131, "scan_location": "전남_도매상3_권역_소매상3"},
  {"location_id": 107, "scan_location": "전남_도매상1_권역_소매상1"},
  {"location_id": 116, "scan_location": "전남_도매상2_권역_소매상1"},
  {"location_id": 4, "scan_location": "구미공장"},
  {"location_id": 11, "scan_location": "구미공장창고"},
  {"location_id": 31, "scan_location": "전북_도매상2"},
  {"location_id": 3, "scan_location": "양산공장"},
  {"location_id": 9, "scan_location": "양산공장창고"},
  {"location_id": 35, "scan_location": "전남_도매상1"}
]
LOCATION_MAP = {item["scan_location"]: item["location_id"] for item in LOCATION_MAPPING_DATA}

AVAILABLE_WHOLESALERS = {"JN": [], "JB": [], "KB": [], "SEL": []}
AVAILABLE_RETAILERS = {}
for loc_name in LOCATION_MAP.keys():
    if "도매상" in loc_name:
        if "소매상" in loc_name:
            parent_wholesaler = loc_name.split("_권역_")[0]
            if parent_wholesaler not in AVAILABLE_RETAILERS:
                AVAILABLE_RETAILERS[parent_wholesaler] = []
            AVAILABLE_RETAILERS[parent_wholesaler].append(loc_name)
        else:
            region_str = loc_name[:2]
            region_code = {"전남": "JN", "전북": "JB", "경북": "KB", "수도": "SEL"}.get(region_str)
            if region_code:
                AVAILABLE_WHOLESALERS[region_code].append(loc_name)

FACTORIES = {
    "YGS": {"name": "양산공장", "wms": "양산공장창고", "region_code": "YGS"},
    "KUM": {"name": "구미공장", "wms": "구미공장창고", "region_code": "KUM"},
    "HWS": {"name": "화성공장", "wms": "화성공장창고", "region_code": "HWS"},
    "ICN": {"name": "인천공장", "wms": "인천공장창고", "region_code": "ICN"},
}
HUBS = [
    {"code": "JN", "name": "전남물류센터"},
    {"code": "KB", "name": "경북물류센터"},
    {"code": "JB", "name": "전북물류센터"},
    {"code": "SEL", "name": "수도권물류센터"},
]
OPERATORS = {
    "HWS": [2, 7], "ICN": [1, 5], "JB": [15, 29, 104, 86, 89, 98, 101, 83, 80, 92, 95, 31, 33],
    "JN": [17, 35, 128, 113, 116, 131, 125, 119, 110, 107, 122, 39],
    "KB": [19, 41, 140, 137, 134, 155, 158, 146, 149, 152, 143, 43],
    "KUM": [4, 11], "SEL": [13, 23, 25, 27, 74, 65, 71, 56, 77, 68, 59, 62, 53], "YGS": [3, 9],
}
PRODUCTS = [
    ("8805843", "2932031", "Product 1"), ("8809437", "1203199", "Product 2"), ("8805843", "3812382", "Product 3"),
    ("8804823", "1293291", "Product 4"), ("8809437", "1240424", "Product 5"), ("8805843", "3842332", "Product 6"),
    ("8804823", "4282032", "Product 7"), ("8805843", "2190354", "Product 8"), ("8809437", "1059560", "Product 9"),
    ("8805843", "102313", "Product 10"), ("8804823", "2031932", "Product 11"), ("8804823", "1424444", "Product 12"),
    ("8809437", "1232127", "Product 13"), ("8804823", "2031921", "Product 14"), ("8809437", "1239213", "Product 15"),
]
PRODUCT_LOTS = {
    "102313": [10010, 10025, 10040, 50010, 50025, 100010, 150010],
    "1059560": [10009, 10024, 10039, 50009, 50024, 100009, 150009],
    "1203199": [10002, 10017, 10032, 10047, 50002, 50017, 100002, 150002],
    "1232127": [10013, 10028, 10043, 50013, 100013],
    "1239213": [10015, 10030, 10045, 50015, 100015],
    "1240424": [10005, 10020, 10035, 10050, 50005, 50020, 100005, 150005],
    "1293291": [10004, 10019, 10034, 10049, 50004, 50019, 100004, 150004],
    "1424444": [10012, 10027, 10042, 50012, 100012],
    "2031921": [10014, 10029, 10044, 50014, 100014],
    "2031932": [10011, 10026, 10041, 50011, 50026, 100011, 150011],
    "2190354": [10008, 10023, 10038, 50008, 50023, 100008, 150008],
    "2932031": [10001, 10016, 10031, 10046, 50001, 50016, 100001, 100016, 150001],
    "3812382": [10003, 10018, 10033, 10048, 50003, 50018, 100003, 150003],
    "3842332": [10006, 10021, 10036, 10051, 50006, 50021, 100006, 150006],
    "4282032": [10007, 10022, 10037, 50007, 50022, 100007, 150007],
}

# ==========================================
# 2. 유틸리티 함수 (가우시안 분포 적용)
# ==========================================

def get_location_id_safe(name):
    return LOCATION_MAP.get(name)

def get_random_operator(region_code):
    ops = OPERATORS.get(region_code)
    if ops:
        return random.choice(ops)
    return 0

def add_time_by_step(current_time, step_key):
    """
    Mean, Std를 이용한 정규분포(Gaussian) 시간 추가.
    최소값(Min Limit)을 두어 음수나 0분 이동 방지.
    """
    if step_key not in TIME_STATS:
        minutes = 60
    else:
        mean, std_dev, min_limit = TIME_STATS[step_key]
        generated_minutes = random.gauss(mean, std_dev)
        minutes = max(min_limit, int(generated_minutes))
    
    return current_time + timedelta(minutes=minutes)

def generate_epc(company, product, lot, date_str, serial):
    return f"001.{str(company).zfill(7)}.{str(product).zfill(7)}.{str(lot).zfill(6)}.{date_str}.{str(serial).zfill(9)}"

def extract_numbers_from_name(name, type_key):
    import re
    if type_key == 'WS':
        match = re.search(r'도매상(\d+)', name)
        return match.group(1) if match else "1"
    elif type_key == 'Rsell':
        match = re.search(r'소매상(\d+)', name)
        return match.group(1) if match else "1"
    return "1"



# ==========================================
# 3. 데이터 손상(Defect) 적용 함수
# ==========================================
def apply_integrity_defect(row_data, defect_type):
    """
    row_data(Dictionary)를 직접 수정하여 무결성 오류(Label 2)를 주입함
    """
    
    # 1. ID Mismatch: Location ID가 랜덤 값
    if defect_type == "ID_Mismatch":
        original_id = row_data["location_id"]
        fake_id = random.randint(1, 999)
        while fake_id == original_id:
            fake_id = random.randint(1, 999)
        row_data["location_id"] = fake_id

    # 2. Region Mismatch: Hub Type의 지역 코드가 실제와 다름
    elif defect_type == "Region_Mismatch":
        original_hub = row_data["hub_type"]
        current_region = original_hub.split("_")[0]
        all_regions = ["SEL", "JN", "JB", "KB", "ICN", "KUM", "HWS", "YGS"]
        # 현재 지역 제외하고 선택
        candidates = [r for r in all_regions if r != current_region]
        wrong_region = random.choice(candidates)
        
        parts = original_hub.split("_", 1)
        suffix = parts[1] if len(parts) > 1 else "Unknown"
        row_data["hub_type"] = f"{wrong_region}_{suffix}"

    # 3. Type Mismatch: Event Type과 로직이 반대 (In <-> Out)
    elif defect_type == "Type_Mismatch":
        if "Inbound" in row_data["event_type"]:
            row_data["event_type"] = row_data["event_type"].replace("Inbound", "Outbound")
        elif "Outbound" in row_data["event_type"]:
            row_data["event_type"] = row_data["event_type"].replace("Outbound", "Inbound")
        else:
            row_data["business_step"] = "Corrupted_Step"

    # 4. EPC Mismatch: 개별 컬럼 값이 오염됨
    elif defect_type == "EPC_Mismatch":
        # 문자열로 변환하여 에러 방지
        row_data["epc_product"] = "9999999" 

    # 5. Missing Data: 필수 필드 누락
    elif defect_type == "Missing_Data":
        target_col = random.choice(["location_id", "event_time", "operator_id", "hub_type"])
        row_data[target_col] = None

    # 6. Date Logic Error: 유통기한이 제조일보다 과거
    elif defect_type == "Date_Logic_Error":
        # 제조일(yyyyMMdd) 가져오기
        m_date = row_data["epc_manufacture"] 
        # 유통기한을 제조일 1년 전으로 설정 (논리적 모순)
        try:
            dt = datetime.strptime(m_date, "%Y%m%d")
            wrong_expiry = (dt - timedelta(days=365)).strftime("%Y%m%d")
            row_data["expiry_date"] = wrong_expiry
        except:
            row_data["expiry_date"] = "00000000"

    # 7. EPC String Mismatch: 조합된 epc_code 문자열이 개별 컬럼과 다름
    elif defect_type == "EPC_String_Mismatch":
        # epc_code 문자열을 훼손 (중간에 X 삽입)
        parts = row_data["epc_code"].split(".")
        if len(parts) > 2:
            parts[2] = "9999999" # Product ID 부분 훼손
            row_data["epc_code"] = ".".join(parts)
        else:
            row_data["epc_code"] = "INVALID.EPC.STRING"

    # 8. Unknown Operator: 마스터 데이터에 없는 작업자 ID
    elif defect_type == "Unknown_Operator":
        # 보통 DB ID는 양수이므로, 음수나 매우 큰 수 사용
        row_data["operator_id"] = -999

    # 9. Device Sync Error: 작업자 ID와 장비 ID가 다름
    elif defect_type == "Device_Sync_Error":
        # 장비 ID를 작업자 ID + 1로 변경
        if isinstance(row_data["operator_id"], int):
            row_data["device_id"] = row_data["operator_id"] + 1
        else:
            row_data["device_id"] = 0

    # 10. Business Context Mismatch: 장소 유형과 업무 단계가 매칭 안 됨
    elif defect_type == "Context_Mismatch":
        # 현재 공장(Factory)인데 업무는 판매(POS_Sell)로 기록됨
        if "Factory" in row_data["hub_type"]:
            row_data["business_step"] = "POS_Sell"
        elif "HUB" in row_data["hub_type"]:
            row_data["business_step"] = "Factory"
        else:
            row_data["business_step"] = "Aggregation" # 뜬금없는 생산 단계

    return row_data




# ==========================================
# 4. Worker 함수
# ==========================================

def process_chunk(file_idx, num_items, start_serial_idx):
    print(f"[Worker-{file_idx}] 시작: {num_items}개 생성")
    batch_data = []
    
    for i in range(num_items):
        # --- 기초 정보 생성 ---
        company, product_id, product_name = random.choice(PRODUCTS)
        lot_num = random.choice(PRODUCT_LOTS.get(product_id, [10000]))
        serial_num = start_serial_idx + i + 1
        
        base_date = BASE_DATE + timedelta(days=random.randint(0, 250))
        manufacture_dt = base_date.replace(hour=random.randint(8, 18), minute=random.randint(0, 59))
        date_str = manufacture_dt.strftime("%Y%m%d")
        expiry_date_str = (manufacture_dt + timedelta(days=180)).strftime("%Y%m%d")
        epc_code = generate_epc(company, product_id, lot_num, date_str, serial_num)
        
        # --- [라벨링 및 시나리오 결정] ---
        item_label = 0  # 0: Normal, 1: Anomaly, 2: Defect
        scenario = "Normal"
        
        rand_val = random.random()
        
        if rand_val <= ANOMALY_RATIO:
            # 이상 데이터 당첨 (Label 1 or 2)
            if random.random() <= DEFECT_RATIO:
                # -> Label 2 (Integrity Defect)
                item_label = 2
                scenario = random.choice([
                    "ID_Mismatch", "Region_Mismatch", "Type_Mismatch", 
                    "EPC_Mismatch", "Missing_Data",
                    "Date_Logic_Error", "EPC_String_Mismatch", 
                    "Unknown_Operator", "Device_Sync_Error", "Context_Mismatch"
                ])
            else:
                # -> Label 1 (Process Anomaly)
                item_label = 1
                scenario = random.choice([
                    "Time_Reversal", "Route_Violation", "Process_Skipping", 
                    "Speed_Violation", "Unauthorized_Op"
                ])
        
        #if item_label == 0:
        #    print("label = 0 ===> ", epc_code)

        # 공통 데이터
        base_common = {
            "epc_code": epc_code,
            "epc_header": 1,
            "epc_company": company,
            "epc_product": product_id,
            "epc_lot": lot_num,
            "epc_manufacture": date_str,
            "epc_serial": serial_num,
            "product_name": product_name,
            "manufacture_date": manufacture_dt.strftime("%Y-%m-%d %H:%M"),
            "expiry_date": expiry_date_str,
            "label": 0,                # 기본 0 (이벤트별로 변경)
            "anomaly_type": "Normal"   # 기본 Normal
        }

        stop_stage = random.choices(["WMS_IN", "HUB_IN", "WS_IN", "RS_IN", "POS"], weights=[5, 10, 20, 20, 45])[0]
        current_time = manufacture_dt
        
        # 무결성 오류(L2)를 주입할 랜덤 단계 선택 (1~6단계 중 하나)
        # (L1은 시나리오에 따라 발생 위치가 고정적이지만, L2는 어디서든 발생 가능하므로 랜덤 지정)
        defect_target_step_idx = -1
        if item_label == 2:
            defect_target_step_idx = random.randint(1, 10) # 넉넉하게 잡음

        step_counter = 0 # 단계 카운터
        
        # --- (1) Factory ---
        step_counter += 1
        factory_key = random.choice(list(FACTORIES.keys()))
        factory_info = FACTORIES[factory_key]
        region = factory_info["region_code"]
        location_id = get_location_id_safe(factory_info["name"])
        op_id = location_id
        #op_id = get_random_operator(region)
        
        row = {
            **base_common,
            "scan_location": factory_info["name"],
            "location_id": location_id, #get_location_id_safe(factory_info["name"]),
            "hub_type": f"{region}_Factory",
            "business_step": "Factory",
            "event_type": "Aggregation",
            "operator_id": op_id,
            "device_id": op_id,
            "event_time": current_time.strftime("%Y-%m-%d %H:%M")
        }
        
        # Defect 적용 (만약 여기가 타겟이라면)
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
            
        batch_data.append(row)

        # --- (2) WMS Inbound ---
        step_counter += 1
        wms_location = factory_info["wms"]
        wms_region = region
        
        # [Label 1] Route Violation 로직
        current_label = 0
        current_anom_type = "Normal"
        if item_label == 1 and scenario == "Route_Violation":
            all_r = list(FACTORIES.keys()); all_r.remove(region)
            wrong_r = random.choice(all_r)
            wms_location = FACTORIES[wrong_r]["wms"]
            wms_region = FACTORIES[wrong_r]["region_code"]
            current_label = 1
            current_anom_type = scenario
        
        current_time = add_time_by_step(current_time, "Agg_to_WMS_In")
        
        location_id = get_location_id_safe(wms_location)
        op_id = location_id

        row = {
            **base_common,
            "scan_location": wms_location,
            "location_id": location_id, #get_location_id_safe(wms_location),
            "hub_type": f"{wms_region}_WMS_Inbound",
            "business_step": "WMS",
            "event_type": "WMS_Inbound",
            "operator_id": op_id, #get_random_operator(wms_region),
            "device_id": op_id, #get_random_operator(wms_region),
            "event_time": current_time.strftime("%Y-%m-%d %H:%M"),
            "label": current_label,
            "anomaly_type": current_anom_type
        }
        
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
            
        batch_data.append(row)
        
        if stop_stage == "WMS_IN": continue
        
        # WMS Outbound
        step_counter += 1
        current_time = add_time_by_step(current_time, "WMS_Storage")
        #op_id = get_random_operator(wms_region)
        
        location_id = get_location_id_safe(wms_location)
        op_id = location_id

        row = {
            **base_common,
            "scan_location": wms_location,
            "location_id": get_location_id_safe(wms_location),
            "hub_type": f"{wms_region}_WMS_Outbound",
            "business_step": "WMS",
            "event_type": "WMS_Outbound",
            "operator_id": op_id,
            "device_id": op_id,
            "event_time": current_time.strftime("%Y-%m-%d %H:%M")
        }
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
        batch_data.append(row)

        # --- (3) HUB ---
        # [Label 1] Process Skipping
        if not (item_label == 1 and scenario == "Process_Skipping"):
            step_counter += 1
            target_hub = random.choice(HUBS)
            last_hub_region = target_hub["code"]
            #op_id = get_random_operator(last_hub_region)            
            location_id = get_location_id_safe(target_hub["name"])
            op_id = location_id

            # [Label 1] Speed Violation
            current_label = 0
            current_anom_type = "Normal"
            if item_label == 1 and scenario == "Speed_Violation":
                current_time = current_time + timedelta(minutes=1)
                current_label = 1
                current_anom_type = scenario
            else:
                current_time = add_time_by_step(current_time, "WMS_to_HUB")
            
            row = {
                **base_common,
                "scan_location": target_hub["name"],
                "location_id": location_id, #get_location_id_safe(target_hub["name"]),
                "hub_type": f"{last_hub_region}_Logi_HUB_Inbound",
                "business_step": "Logistics_HUB",
                "event_type": "HUB_Inbound",
                "operator_id": op_id,
                "device_id": op_id,
                "event_time": current_time.strftime("%Y-%m-%d %H:%M"),
                "label": current_label,
                "anomaly_type": current_anom_type
            }
            if item_label == 2 and step_counter == defect_target_step_idx:
                row = apply_integrity_defect(row, scenario)
                row["label"] = 2
                row["anomaly_type"] = scenario
            batch_data.append(row)

            if stop_stage == "HUB_IN": continue

            # HUB Outbound
            step_counter += 1
            current_label = 0
            current_anom_type = "Normal"
            # [Label 1] Time Reversal
            if item_label == 1 and scenario == "Time_Reversal":
                current_time = current_time - timedelta(minutes=30)
                current_label = 1
                current_anom_type = scenario
            else:
                current_time = add_time_by_step(current_time, "HUB_Storage")
                
            row = {
                **base_common,
                "scan_location": target_hub["name"],
                "location_id": get_location_id_safe(target_hub["name"]),
                "hub_type": f"{last_hub_region}_Logi_HUB_Outbound",
                "business_step": "Logistics_HUB",
                "event_type": "HUB_Outbound",
                "operator_id": op_id,
                "device_id": op_id,
                "event_time": current_time.strftime("%Y-%m-%d %H:%M"),
                "label": current_label,
                "anomaly_type": current_anom_type
            }
            if item_label == 2 and step_counter == defect_target_step_idx:
                row = apply_integrity_defect(row, scenario)
                row["label"] = 2
                row["anomaly_type"] = scenario
            batch_data.append(row)

        # --- (4) Wholesaler ---
        step_counter += 1
        ws_regions = [r for r in AVAILABLE_WHOLESALERS if len(AVAILABLE_WHOLESALERS[r]) > 0]
        ws_r = random.choice(ws_regions)
        ws_n = random.choice(AVAILABLE_WHOLESALERS[ws_r])
        ws_idx = extract_numbers_from_name(ws_n, 'WS')
        ws_hub = f"{ws_r}_WS{ws_idx}_Stock"
        #op_id = get_random_operator(ws_r)
        location_id = get_location_id_safe(ws_n)
        op_id = location_id
        
        
        current_label = 0
        current_anom_type = "Normal"
        
        # [Label 1] Process Skipping Detection Point
        if item_label == 1 and scenario == "Process_Skipping":
            current_label = 1
            current_anom_type = scenario
        # [Label 1] Unauthorized Op
        elif item_label == 1 and scenario == "Unauthorized_Op":
             all_r = ["JN", "JB", "KB", "SEL"]
             if ws_r in all_r: all_r.remove(ws_r)
             op_id = get_random_operator(random.choice(all_r))
             current_label = 1
             current_anom_type = scenario

        current_time = add_time_by_step(current_time, "HUB_to_WS")
        row = {
            **base_common,
            "scan_location": ws_n,
            "location_id": location_id, #get_location_id_safe(ws_n),
            "hub_type": f"{ws_hub}_Inbound",
            "business_step": "W_Stock_Inbound",
            "event_type": "W_Stock_Inbound",
            "operator_id": op_id,
            "device_id": op_id,
            "event_time": current_time.strftime("%Y-%m-%d %H:%M"),
            "label": current_label,
            "anomaly_type": current_anom_type
        }
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
        batch_data.append(row)

        if stop_stage == "WS_IN": continue
        
        # WS Outbound
        step_counter += 1
        current_time = add_time_by_step(current_time, "WS_Storage")
        row = {
            **base_common,
            "scan_location": ws_n,
            "location_id": get_location_id_safe(ws_n),
            "hub_type": f"{ws_hub}_Outbound",
            "business_step": "W_Stock_Outbound",
            "event_type": "W_Stock_Outbound",
            "operator_id": op_id,
            "device_id": op_id,
            "event_time": current_time.strftime("%Y-%m-%d %H:%M")
        }
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
        batch_data.append(row)

        # --- (5) Retailer ---
        if ws_n in AVAILABLE_RETAILERS and len(AVAILABLE_RETAILERS[ws_n]) > 0:
            rs_n = random.choice(AVAILABLE_RETAILERS[ws_n])
        else: continue
        
        step_counter += 1
        rs_idx = extract_numbers_from_name(rs_n, 'Rsell')
        rs_hub = f"{ws_r}_WS{ws_idx}_Rsell{rs_idx}"
        #op_id = get_random_operator(ws_r)
        location_id = get_location_id_safe(rs_n)
        op_id = location_id
        

        current_time = add_time_by_step(current_time, "WS_to_RS")
        row = {
            **base_common,
            "scan_location": rs_n,
            "location_id": location_id, #get_location_id_safe(rs_n),
            "hub_type": f"{rs_hub}_Stock_Inbound",
            "business_step": "R_Stock_Inbound",
            "event_type": "R_Stock_Inbound",
            "operator_id": op_id,
            "device_id": op_id,
            "event_time": current_time.strftime("%Y-%m-%d %H:%M")
        }
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
        batch_data.append(row)

        if stop_stage == "RS_IN": continue

        # RS Outbound
        step_counter += 1
        current_time = add_time_by_step(current_time, "RS_Storage")
        row = {
            **base_common,
            "scan_location": rs_n,
            "location_id": get_location_id_safe(rs_n),
            "hub_type": f"{rs_hub}_Stock_Outbound",
            "business_step": "R_Stock_Outbound",
            "event_type": "R_Stock_Outbound",
            "operator_id": op_id,
            "device_id": op_id,
            "event_time": current_time.strftime("%Y-%m-%d %H:%M")
        }
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
        batch_data.append(row)

        # (6) POS Sell
        step_counter += 1
        current_time = add_time_by_step(current_time, "RS_to_Sell")
        row = {
            **base_common,
            "scan_location": rs_n,
            "location_id": get_location_id_safe(rs_n),
            "hub_type": f"{rs_hub}_POS_Sell",
            "business_step": "POS_Sell",
            "event_type": "POS_Sell",
            "operator_id": op_id,
            "device_id": op_id,
            "event_time": current_time.strftime("%Y-%m-%d %H:%M")
        }
        if item_label == 2 and step_counter == defect_target_step_idx:
            row = apply_integrity_defect(row, scenario)
            row["label"] = 2
            row["anomaly_type"] = scenario
        batch_data.append(row)

    # DataFrame Save
    df = pd.DataFrame(batch_data)
    cols = [
        "scan_location", "location_id", "hub_type", "business_step", "event_type",
        "operator_id", "device_id", "epc_code", "epc_header", "epc_company",
        "epc_product", "epc_lot", "epc_manufacture", "epc_serial", "product_name",
        "event_time", "manufacture_date", "expiry_date"
    ]
    if ANOMALY_RATIO > 0:
        cols.extend(["label", "anomaly_type"])
        
    df = df[cols]
    file_path = os.path.join(OUTPUT_DIR, f"logistics_data_defects_part_{file_idx}.parquet")
    df.to_parquet(file_path, engine='pyarrow', index=False)

    if SAVE_CSV:
        df.to_csv(os.path.join(OUTPUT_DIR, f"logistics_data_defects_part_{file_idx}.csv"), index=False, encoding="utf-8-sig")
    
    row_count = len(df)
    del df; del batch_data; gc.collect()
    return f"File {file_idx} Saved: {row_count} rows"




# ==========================================
# 5. 메인 실행
# ==========================================

if __name__ == "__main__":
    start_time = datetime.now()
    
    print(f"시스템 스펙: {multiprocessing.cpu_count()} Cores Detected.")
    print(f"작업 설정: 총 {TOTAL_ITEMS}개")
    
    results = Parallel(n_jobs=NUM_CORES)(
        delayed(process_chunk)(
            file_idx=i, 
            num_items=ITEMS_PER_FILE,
            start_serial_idx=i * ITEMS_PER_FILE
        ) 
        for i in range(FILE_COUNT)
    )
    
    end_time = datetime.now()
    print("\n[완료] 모든 작업 종료.")
    print(f"소요 시간: {end_time - start_time}")
    for res in results:
        print(res)
