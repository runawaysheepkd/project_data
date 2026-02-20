import pandas as pd
import io

def str_to_dataframe(text_data, is_json=None):
    if is_json is None:
        # 헤더가 없거나 불명확할 경우, 첫 글자로 추론 (Fallback)
        if text_data.startswith("{") or text_data.startswith("["):
            is_json = True
        else:
            is_json = False # 기본값을 CSV로 가정

    if is_json:
        # JSON 파싱 (orient='records'는 상황에 맞춰 조정 가능)
        df = pd.read_json(io.StringIO(text_data))
    else:
        # CSV 파싱
        df = pd.read_csv(io.StringIO(text_data))

    return df