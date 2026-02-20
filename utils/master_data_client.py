import psycopg
from psycopg.rows import dict_row

def fetch_master_data(db_config):

    #return get_constants()
    """
    DB에서 마스터 데이터를 조회하여 반환합니다.
    """
    if not db_config:
        print("[System] DB Config is empty. Returning empty master data.")
        return {}

    print(f"[System] Fetching master data from DB ({db_config.get('host')}:{db_config.get('port')})...")
    
    # psycopg3 호환성: 'database' 키를 'dbname'으로 변경
    conn_params = db_config.copy()
    if 'database' in conn_params:
        conn_params['dbname'] = conn_params.pop('database')

    try:
        with psycopg.connect(**conn_params, row_factory=dict_row) as conn:
            with conn.cursor() as cur:
            
                # 1. Location Master
                # location_master => location table
                cur.execute('SELECT location_id, location_name, latitude, longtitude, initial FROM public."location"')
                rows = cur.fetchall()
                
                location_master = {}
                for row in rows:
                    loc_id = row['location_id']
                    # Decimal -> float 변환
                    lat = float(row['latitude']) if row['latitude'] is not None else 0.0
                    lon = float(row['longtitude']) if row['longtitude'] is not None else 0.0
                    
                    location_master[loc_id] = {
                        'name': row['location_name'],
                        'coord': (lat, lon),
                        'initial': row['initial']
                    }

                # 2. Operator Map
                # operator_map => operator table JOIN location table (for initial/region)
                cur.execute("""
                    SELECT o.operator_id, l.initial
                    FROM public."operator" o
                    JOIN public."location" l ON o.location_id = l.location_id
                    WHERE l.initial IS NOT NULL
                """)
                rows = cur.fetchall()
                
                operator_map = {}
                for row in rows:
                    region = row['initial']
                    op_id = row['operator_id']
                    
                    if region not in operator_map:
                        operator_map[region] = []
                    operator_map[region].append(op_id)

                # 3. Allowed Product Lot
                # allowed_product_lot => lot table
                cur.execute('SELECT epc_product, epc_lot FROM public.lot')
                rows = cur.fetchall()
                
                allowed_product_lot = {}
                for row in rows:
                    prod_id = row['epc_product']
                    lot_id = row['epc_lot']
                    
                    if prod_id is not None:
                        if prod_id not in allowed_product_lot:
                            allowed_product_lot[prod_id] = []
                        allowed_product_lot[prod_id].append(lot_id)

                # 4. Allowed Combinations
                # allowed_combinations => product table
                cur.execute('SELECT epc_company, epc_product, product_name FROM public.product')
                rows = cur.fetchall()
                
                allowed_combinations = set()
                for row in rows:
                    # (company, product, name) tuple
                    combo = (row['epc_company'], row['epc_product'], row['product_name'])
                    allowed_combinations.add(combo)

                print(f"[System] Master Data Loaded. Locations: {len(location_master)}, Products: {len(allowed_combinations)}")
                
                return {
                    "location_master": location_master,
                    "operator_map": operator_map,
                    "allowed_product_lot": allowed_product_lot,
                    "allowed_combinations": allowed_combinations
                }

    except Exception as e:
        print(f"[Error] Failed to fetch master data from DB: {e}")
        print('==> Use default constants')
        return get_constants()


def get_constants():
    location_master = {
        41: {'name': '경북_도매상1', 'coord': (36.3535525, 128.6969601), 'initial': 'KB'},
        134: {'name': '경북_도매상1_권역_소매상1', 'coord': (36.34414841, 128.6685988), 'initial': 'KB'},
        137: {'name': '경북_도매상1_권역_소매상2', 'coord': (36.31713359, 128.762797), 'initial': 'KB'},
        140: {'name': '경북_도매상1_권역_소매상3', 'coord': (36.41697659, 128.6772908), 'initial': 'KB'},
        43: {'name': '경북_도매상2', 'coord': (36.64673307, 128.4382302), 'initial': 'KB'},
        143: {'name': '경북_도매상2_권역_소매상1', 'coord': (36.61141113, 128.352093), 'initial': 'KB'},
        146: {'name': '경북_도매상2_권역_소매상2', 'coord': (36.58114461, 128.5188838), 'initial': 'KB'},
        149: {'name': '경북_도매상2_권역_소매상3', 'coord': (36.71970665, 128.5287712), 'initial': 'KB'},
        152: {'name': '경북_도매상3_권역_소매상1', 'coord': (36.381536, 129.3582894), 'initial': 'KB'},
        155: {'name': '경북_도매상3_권역_소매상2', 'coord': (36.38435683, 129.3023946), 'initial': 'KB'},
        158: {'name': '경북_도매상3_권역_소매상3', 'coord': (36.35077259, 129.2796638), 'initial': 'KB'},
        19: {'name': '경북물류센터', 'coord': (36.0759336, 128.3769277), 'initial': 'KB'},
        4: {'name': '구미공장', 'coord': (36.1172459, 128.3509342), 'initial': 'KUM'},
        11: {'name': '구미공장창고', 'coord': (36.1172459, 128.3509342), 'initial': 'KUM'},
        23: {'name': '수도권_도매상1', 'coord': (37.28944514, 127.1065148), 'initial': 'SEL'},
        53: {'name': '수도권_도매상1_권역_소매상1', 'coord': (37.27012849, 127.1046836), 'initial': 'SEL'},
        56: {'name': '수도권_도매상1_권역_소매상2', 'coord': (37.27966795, 127.0718614), 'initial': 'SEL'},
        59: {'name': '수도권_도매상1_권역_소매상3', 'coord': (37.28103295, 127.1526899), 'initial': 'SEL'},
        25: {'name': '수도권_도매상2', 'coord': (37.32379786, 126.960342), 'initial': 'SEL'},
        62: {'name': '수도권_도매상2_권역_소매상1', 'coord': (37.32984641, 126.9444518), 'initial': 'SEL'},
        65: {'name': '수도권_도매상2_권역_소매상2', 'coord': (37.33475737, 126.9704468), 'initial': 'SEL'},
        68: {'name': '수도권_도매상2_권역_소매상3', 'coord': (37.30101971, 126.960354), 'initial': 'SEL'},
        27: {'name': '수도권_도매상3', 'coord': (37.78654698, 127.0483729), 'initial': 'SEL'},
        71: {'name': '수도권_도매상3_권역_소매상1', 'coord': (37.77198772, 127.047637), 'initial': 'SEL'},
        74: {'name': '수도권_도매상3_권역_소매상2', 'coord': (37.78828521, 127.0191294), 'initial': 'SEL'},
        77: {'name': '수도권_도매상3_권역_소매상3', 'coord': (37.78927461, 127.0707172), 'initial': 'SEL'},
        13: {'name': '수도권물류센터', 'coord': (37.41543082, 126.8788253), 'initial': 'SEL'},
        3: {'name': '양산공장', 'coord': (35.3537542, 129.0432396), 'initial': 'YGS'},
        9: {'name': '양산공장창고', 'coord': (35.3537542, 129.0432396), 'initial': 'YGS'},
        1: {'name': '인천공장', 'coord': (37.4751578, 126.6312666), 'initial': 'ICN'},
        5: {'name': '인천공장창고', 'coord': (37.4751578, 126.6312666), 'initial': 'ICN'},
        35: {'name': '전남_도매상1', 'coord': (34.70890049, 126.9052181), 'initial': 'JN'},
        107: {'name': '전남_도매상1_권역_소매상1', 'coord': (34.68438002, 126.9031508), 'initial': 'JN'},
        110: {'name': '전남_도매상1_권역_소매상2', 'coord': (34.74149089, 126.8988909), 'initial': 'JN'},
        113: {'name': '전남_도매상1_권역_소매상3', 'coord': (34.72450078, 126.9432817), 'initial': 'JN'},
        116: {'name': '전남_도매상2_권역_소매상1', 'coord': (34.74053438, 126.5068238), 'initial': 'JN'},
        119: {'name': '전남_도매상2_권역_소매상2', 'coord': (34.73172377, 126.5404183), 'initial': 'JN'},
        122: {'name': '전남_도매상2_권역_소매상3', 'coord': (34.79104566, 126.5149148), 'initial': 'JN'},
        39: {'name': '전남_도매상3', 'coord': (35.16421508, 126.9094346), 'initial': 'JN'},
        125: {'name': '전남_도매상3_권역_소매상1', 'coord': (35.14057286, 126.9231552), 'initial': 'JN'},
        128: {'name': '전남_도매상3_권역_소매상2', 'coord': (35.1517964, 126.890133), 'initial': 'JN'},
        131: {'name': '전남_도매상3_권역_소매상3', 'coord': (35.18237852, 126.8994018), 'initial': 'JN'},
        17: {'name': '전남물류센터', 'coord': (35.14821699, 126.8475582), 'initial': 'JN'},
        29: {'name': '전북_도매상1', 'coord': (35.80823117, 126.881447), 'initial': 'JB'},
        80: {'name': '전북_도매상1_권역_소매상1', 'coord': (35.75397103, 126.8461461), 'initial': 'JB'},
        83: {'name': '전북_도매상1_권역_소매상2', 'coord': (35.77135999, 126.942371), 'initial': 'JB'},
        86: {'name': '전북_도매상1_권역_소매상3', 'coord': (35.8175166, 127.0216552), 'initial': 'JB'},
        31: {'name': '전북_도매상2', 'coord': (35.78098986, 127.429376), 'initial': 'JB'},
        89: {'name': '전북_도매상2_권역_소매상1', 'coord': (35.75644352, 127.5113307), 'initial': 'JB'},
        92: {'name': '전북_도매상2_권역_소매상2', 'coord': (35.77897997, 127.3359296), 'initial': 'JB'},
        95: {'name': '전북_도매상2_권역_소매상3', 'coord': (35.92746823, 127.4372582), 'initial': 'JB'},
        33: {'name': '전북_도매상3', 'coord': (35.37212433, 127.1412631), 'initial': 'JB'},
        98: {'name': '전북_도매상3_권역_소매상1', 'coord': (35.35353952, 127.2243166), 'initial': 'JB'},
        101: {'name': '전북_도매상3_권역_소매상2', 'coord': (35.31558624, 127.146795), 'initial': 'JB'},
        104: {'name': '전북_도매상3_권역_소매상3', 'coord': (35.35488063, 127.0708201), 'initial': 'JB'},
        15: {'name': '전북물류센터', 'coord': (35.82107309, 127.1101841), 'initial': 'JB'},
        2: {'name': '화성공장', 'coord': (37.1688927, 126.8941169), 'initial': 'HWS'},
        7: {'name': '화성공장창고', 'coord': (37.1688927, 126.8941169), 'initial': 'HWS'}
    }

    # (3) 기타 참조 데이터
    operator_map = {
        "HWS": [2, 7], "ICN": [1, 5], "YGS": [3, 9], "KUM": [4, 11],
        "SEL": [13, 23, 25, 27, 74, 65, 71, 56, 77, 68, 59, 62, 53],
        "JB": [15, 29, 104, 86, 89, 98, 101, 83, 80, 92, 95, 31, 33],
        "JN": [17, 35, 128, 113, 116, 131, 125, 119, 110, 107, 122, 39],
        "KB": [19, 41, 140, 137, 134, 155, 158, 146, 149, 152, 143, 43]
    }
    
    allowed_product_lot = {
        102313: [10010, 10025, 10040, 50010, 50025, 100010, 150010],
        1059560: [10009, 10024, 10039, 50009, 50024, 100009, 150009],
        1203199: [10002, 10017, 10032, 10047, 50002, 50017, 100002, 150002],
        1232127: [10013, 10028, 10043, 50013, 100013],
        1239213: [10015, 10030, 10045, 50015, 100015],
        1240424: [10005, 10020, 10035, 10050, 50005, 50020, 100005, 150005],
        1293291: [10004, 10019, 10034, 10049, 50004, 50019, 100004, 150004],
        1424444: [10012, 10027, 10042, 50012, 100012],
        2031921: [10014, 10029, 10044, 50014, 100014],
        2031932: [10011, 10026, 10041, 50011, 50026, 100011, 150011],
        2190354: [10008, 10023, 10038, 50008, 50023, 100008, 150008],
        2932031: [10001, 10016, 10031, 10046, 50001, 50016, 100001, 100016, 150001],
        3812382: [10003, 10018, 10033, 10048, 50003, 50018, 100003, 150003],
        3842332: [10006, 10021, 10036, 10051, 50006, 50021, 100006, 150006],
        4282032: [10007, 10022, 10037, 50007, 50022, 100007, 150007]
    }
    
    allowed_combinations = {
        (8805843, 2932031, "Product 1"), (8809437, 1203199, "Product 2"),
        (8805843, 3812382, "Product 3"), (8804823, 1293291, "Product 4"),
        (8809437, 1240424, "Product 5"), (8805843, 3842332, "Product 6"),
        (8804823, 4282032, "Product 7"), (8805843, 2190354, "Product 8"),
        (8809437, 1059560, "Product 9"), (8805843, 102313, "Product 10"),
        (8804823, 2031932, "Product 11"), (8804823, 1424444, "Product 12"),
        (8809437, 1232127, "Product 13"), (8804823, 2031921, "Product 14"),
        (8809437, 1239213, "Product 15")
    }

    return {
        "location_master": location_master,
        "operator_map": operator_map,
        "allowed_product_lot": allowed_product_lot,
        "allowed_combinations": allowed_combinations
    }