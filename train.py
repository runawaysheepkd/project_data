import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import os
import json
import pandas as pd
import sys
import glob
import gc
import random

sys.path.append('./model')
sys.path.append('./utils')

#from CNNLSTMAutoEncoder import CNNLSTMAutoEncoder as Model
#from TransformerAutoEncoder import TransformerAutoEncoder as Model

import preprocess
from config_loader import load_project_configuration



# Model                    사용 모델 class
# SAVE_DIR                 저장 경로
# LOC_LIST_PATH            location_id의 위도, 경도 맵핑 csv 파일 경로
# PARQUET_DIR              parquet 파일들이 있는 폴더 경로
# SEQ_LEN                  물류 스텝 최대 길이(초과시 후반만 사용)
# HIDDEN_DIM               딥러닝 은닉층 차원
Model, \
SAVE_DIR, LOC_LIST_PATH, PARQUET_DIR, \
SEQ_LEN, HIDDEN_DIM, _ = load_project_configuration()



os.makedirs(SAVE_DIR, exist_ok=True)




def prepare_tensor_files(parquet_files, loc_df, save_dir, scaler, feature_names, final_id_map):
    print("\n🚀 [Pre-computation] 학습용 시퀀스 데이터 생성 및 저장 중...")
    
    # 저장할 폴더 생성
    tensor_dir = f"{save_dir}/train_tensors"
    os.makedirs(tensor_dir, exist_ok=True)
    
    saved_files = []
    
    for i, file_path in enumerate(tqdm(parquet_files, desc="Preprocessing")):
        # 파일명 생성 (part_0.npy, part_1.npy ...)
        save_path = f"{tensor_dir}/seq_part_{i}.npy"
        
        # 이미 변환된 파일이 있으면 건너뛰기 (이어하기 기능)
        if os.path.exists(save_path):
            saved_files.append(save_path)
            continue

        df = pd.read_parquet(file_path)
        
        # 전처리
        df_encoded = preprocess.preprocess_dataframe(df, loc_df=loc_df, id_map=final_id_map)
        
        # 메타데이터 백업 & 컬럼 동기화
        temp_meta = df_encoded[['epc_code', 'event_time']].copy()
        df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)
        
        # 결합 및 정렬
        df_final = pd.concat([df_encoded, temp_meta], axis=1)
        df_final['event_time'] = pd.to_datetime(df_final['event_time'])
        df_final = df_final.sort_values(by=['epc_code', 'event_time'])
        
        # 스케일링
        features_only = df_final[feature_names].copy()
        scaled_values = scaler.transform(features_only)
        
        # DataFrame 재생성 (float 타입)
        features_only = pd.DataFrame(scaled_values, index=features_only.index, columns=feature_names)
        features_only['temp_epc'] = df_final['epc_code']
        
        # 시퀀스 생성 (Numpy Loop)

        # Pandas DataFrame -> Numpy 배열로 변환
        # (float32로 변환하여 메모리 절약)
        data_matrix = features_only[feature_names].values.astype(np.float32)
        epc_codes = features_only['temp_epc'].values

        # 그룹 경계 찾기
        # epc_codes는 이미 정렬되어 있으므로, 값(EPC)이 바뀌는 지점이 그룹의 경계
        # 예: [A, A, B, B, C] -> [False, True, False, True] (달라지는 지점)
        change_indices = np.where(epc_codes[:-1] != epc_codes[1:])[0] + 1

        # 시작점과 끝점 배열 생성
        start_indices = np.concatenate(([0], change_indices))
        end_indices = np.concatenate((change_indices, [len(epc_codes)]))

        # 결과 텐서 미리 할당 (Pre-allocation)
        n_samples = len(start_indices)
        n_features = len(feature_names)
        X_seq = np.zeros((n_samples, SEQ_LEN, n_features), dtype=np.float32) # 전체를 0으로 채워두면 'Zero Padding' 안해도 됨.

        # 슬라이싱 루프
        for i, (start, end) in enumerate(zip(tqdm(start_indices, desc="Slicing Arrays"), end_indices)):
            seq_len = end - start
            
            # 데이터 가져오기
            if seq_len >= SEQ_LEN:
                # 길이가 길면: 앞에서부터 SEQ_LEN만큼 자름
                X_seq[i] = data_matrix[start : start + SEQ_LEN]
            else:
                # 길이가 짧으면: 앞부분에 데이터 채우고, 나머지는 이미 0(Pre-allocated)이므로 둠
                X_seq[i, :seq_len, :] = data_matrix[start : end]

        np.save(save_path, X_seq)
        saved_files.append(save_path)
        
        # 메모리 정리
        del df, df_encoded, df_final, features_only, X_seq
        gc.collect()
        
    print(f"✓ 전처리 완료! 총 {len(saved_files)}개 파일이 {tensor_dir}에 저장됨.")
    return saved_files






# ==========================================
# 대용량 학습 루프 (Incremental Training)
# ==========================================
def train_incremental(parquet_dir, location_list_path, save_dir, num_epochs=5):
    # 파일 리스트
    parquet_files = sorted(glob.glob(f"{parquet_dir}/*.parquet"))
    loc_df = pd.read_csv(location_list_path)
    
    # 사전 학습 (스케일러, ID맵, Feature 목록 로드 또는 생성)
    resources = preprocess.load_resources(save_dir, location_list_path)

    if('scaler' in resources and resources['scaler'] != None):
        print("기존 설정 로드...")
        scaler = resources['scaler']
        feature_names = resources['feature_names']
        final_id_map = resources['final_id_map']
    else:
        scaler, feature_names, final_id_map = preprocess.fit_scaler_incremental(parquet_files, save_dir, loc_df)
    

    tensor_files = prepare_tensor_files(
        parquet_files, loc_df, save_dir, 
        scaler, feature_names, final_id_map
    )


    # 모델 초기화
    INPUT_DIM = len(feature_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, seq_len=SEQ_LEN).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print(f"\n🚀 학습 시작 (Feature 수: {INPUT_DIM})")
    
    for epoch in range(num_epochs):
        # [Outer Loop] 파일 단위
        file_iterator = tqdm(tensor_files, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        total_epoch_loss = 0.0 # Epoch 전체 Loss 합계
        
        for npy_path in file_iterator:
            # 로드
            X_seq = np.load(npy_path)
            X_tensor = torch.from_numpy(X_seq).to(device)
            
            # Loader 생성
            dataset = TensorDataset(X_tensor)
            loader = DataLoader(dataset, batch_size=256, shuffle=True)
            
            # 학습
            file_loss_sum = 0.0 # 현재 파일의 Loss 합계
            
            # [Inner Loop] 배치 단위
            batch_iterator = tqdm(loader, desc="  Batch", leave=False)
            
            for inputs in batch_iterator:
                inputs = inputs[0]
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, inputs)
                loss.backward()
                optimizer.step()
                
                current_loss = loss.item()
                file_loss_sum += current_loss
                
                # [실시간] 현재 배치의 Loss를 진행바 옆에 표시
                batch_iterator.set_postfix({'loss': f"{current_loss:.5f}"})
            
            # 파일 하나 완료 후 처리. 해당 파일의 평균 Loss 계산
            avg_file_loss = file_loss_sum / len(loader)
            total_epoch_loss += avg_file_loss
            
            # Outer Loop 진행바에 "방금 끝난 파일의 평균 Loss" 업데이트
            file_iterator.set_postfix({'avg_file_loss': f"{avg_file_loss:.5f}"})
            
            # 메모리 정리
            del X_seq, X_tensor, dataset, loader


        # Epoch 완료 후 처리
        avg_epoch_loss = total_epoch_loss / len(tensor_files)
        print(f"Epoch {epoch+1} Final Avg Loss: {avg_epoch_loss:.6f}")
        
        # Epoch마다 가중치 저장
        torch.save(model.state_dict(), f'{save_dir}/weight_epoch_{epoch+1}.pth')
            
    # 평가
    threshold = eval(device, model, tensor_files)

    # 최종 저장
    save_model(model, save_dir, threshold, INPUT_DIM, HIDDEN_DIM, SEQ_LEN)




# 모델 저장
def save_model(model, save_dir, threshold, input_dim, hidden_dim, seq_len):
    print(f"모델 및 설정 저장 중... ({save_dir})")

    # 모델 가중치 저장 (.pth)
    torch.save(model.state_dict(), f'{save_dir}/weight.pth')

    # 모델 구조 및 하이퍼파라미터 저장
    model_config = {
        'input_dim': input_dim,
        'hidden_dim': hidden_dim,
        'seq_len': seq_len,
        'threshold': float(threshold)
    }

    with open(f'{save_dir}/model_config.json', 'w') as f:
        json.dump(model_config, f, indent=4)

    print("✓ 모든 저장 완료!")
    print(f"   - 가중치: {save_dir}/weight.pth")
    print(f"   - 설정값: {save_dir}/model_config.json")






def eval(device, model, tensor_files):
    print("\n⚖️ 최종 Threshold 설정을 위한 평가 시작...")
    
    model.eval()
    
    mse_list = []
    batch_size = 256

    # [수정] 데이터 편향 방지를 위해 여러 파일에서 랜덤 샘플링
    # 파일이 많을 경우 최대 5개 랜덤 선택
    # 데이터가 1000만 건으로 많으므로 샘플링 파일 수를 늘림 (5 -> 10)
    eval_files = random.sample(tensor_files, min(len(tensor_files), 10))
    
    with torch.no_grad():
        for file_path in tqdm(eval_files, desc="Evaluating Files"):
            X_seq = np.load(file_path)
            
            n_total = len(X_seq)
            n_sample = min(n_total, 5000) # 샘플링 개수 상향 (3000 -> 5000)
            
            if n_total > 0:
                indices = np.random.choice(n_total, n_sample, replace=False)
                X_sample = X_seq[indices]
                
                X_tensor = torch.from_numpy(X_sample).to(device)
                dataset = TensorDataset(X_tensor)
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
                
                for inputs in loader:
                    inputs = inputs[0]
                    outputs = model(inputs)
                    # (Batch)
                    mse = torch.mean(torch.mean((inputs - outputs) ** 2, dim=2), dim=1)
                    mse_list.extend(mse.cpu().numpy())
                
                del X_seq, X_sample, X_tensor, dataset, loader
                gc.collect()

    mse_loss = np.array(mse_list)
    
    # Threshold 계산
    mean_val = np.mean(mse_loss)
    std_val = np.std(mse_loss)
    
    threshold_3sigma = mean_val + (3 * std_val)
    # 3-Sigma 대신 Percentile 사용 (이상치에 더 강건함)
    # 정상 데이터 1000만 건 기준, 99% 설정 시 10만 건이 오탐될 수 있음 -> 99.9%로 상향
    threshold_percentile = np.percentile(mse_loss, 99.9)
    
    print(f"\n📊 Threshold 비교 (Total Samples: {len(mse_loss)})")
    print(f"   - Mean: {mean_val:.6f}")
    print(f"   - Std:  {std_val:.6f}")
    print(f"   - 3-Sigma Threshold: {threshold_3sigma:.6f}")
    print(f"   - Max MSE: {np.max(mse_loss):.6f}")
    print(f"   ------------------------------------------")
    print(f"   [Option 1] 3-Sigma (Mean+3*Std): {threshold_3sigma:.6f}")
    print(f"   [Option 2] 99.9% Percentile    : {threshold_percentile:.6f} (Selected)")
    
    return threshold_percentile








if __name__ == '__main__':    
    train_incremental(PARQUET_DIR, LOC_LIST_PATH, SAVE_DIR)
