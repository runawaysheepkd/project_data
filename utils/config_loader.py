import json
import importlib
import os

def load_project_configuration(config_path='config.json'):
    """
    config.json을 읽어 변수와 동적 로드된 Model 클래스를 담은 객체를 반환합니다.
    """
    
    # 1. Config 파일 존재 여부 확인
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {config_path}")

    # 2. JSON 로드
    with open(config_path, 'r', encoding='utf-8') as f:
        raw_config = json.load(f)

    try:
        # 3. 데이터 추출 (KeyError 방지를 위해 .get 사용 권장)
        model_cfg = raw_config['model_config']
        paths_cfg = raw_config['data_paths']
        properties_cfg = raw_config['properties']
        db_config = raw_config.get('db_config', {})

        # 4. 동적 모듈 임포트 (Dynamic Import)
        module_name = model_cfg['module_name']
        class_name = model_cfg['class_name']
        
        module = importlib.import_module(module_name)
        ModelClass = getattr(module, class_name)
        
        print(f"[System] Model Loaded: {class_name} (from {module_name})")

        return ModelClass, \
                paths_cfg['save_dir'], paths_cfg['loc_list_path'], paths_cfg['parquet_dir'], \
                properties_cfg['seq_len'], properties_cfg['hidden_dim'], \
                db_config


    except (ImportError, AttributeError, KeyError) as e:
        print(f"[Error] 설정 로드 중 오류 발생: {e}")
        raise e
