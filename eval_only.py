import torch
import sys
import glob

from train import eval

sys.path.append('./model')
sys.path.append('./utils')

from config_loader import load_project_configuration
from preprocess import load_resources



Model, \
SAVE_DIR, LOC_LIST_PATH, PARQUET_DIR, \
SEQ_LEN, HIDDEN_DIM, _ = load_project_configuration()




if __name__ == '__main__':

    resources = load_resources(SAVE_DIR)
    INPUT_DIM = resources['config']['input_dim']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, seq_len=SEQ_LEN).to(device)
    model.load_state_dict(torch.load(f'{SAVE_DIR}/weight.pth'))
    model.eval()
    tensor_files = sorted(glob.glob(f"{SAVE_DIR}/train_tensors/*.npy"))
    
    threshold_percentile = eval(device, model, tensor_files)


    print(threshold_percentile)
    #eval_and_update_threshold(SAVE_DIR)