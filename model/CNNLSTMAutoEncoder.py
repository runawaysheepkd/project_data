import torch.nn as nn

# CNN-LSTM-Autoencoder 모델 정의
class CNNLSTMAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_len, num_layers=1, kernel_size=3):
        super(CNNLSTMAutoEncoder, self).__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=input_dim, 
                out_channels=hidden_dim, 
                kernel_size=kernel_size, 
                padding=1 # 시퀀스 길이 유지
            ),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Encoder: 시퀀스를 압축 (Input -> Latent)
        self.encoder = nn.LSTM(
            #input_size=input_dim,  # lstm 전용
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Decoder: 압축을 해제 (Latent -> Output)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Output Layer: 원래 Feature 차원으로 복원
        self.output_layer = nn.Linear(hidden_dim, input_dim)
        
        
    def encode(self, x):
        # x: (batch, seq_len, input_dim)

        # CNN 연산을 위해 차원 변경
        # Conv1d는 (batch, channel, length)를 원함 -> (batch, input_dim, seq_len)
        x = x.transpose(1, 2)
        
        # CNN 통과
        # output shape: (batch, hidden_dim, seq_len)
        x = self.cnn(x)
        
        # LSTM 입력을 위해 다시 차원 원복
        # (batch, seq_len, hidden_dim)
        x = x.transpose(1, 2)


        _, (hidden, _) = self.encoder(x)
        
        # 마지막 타임스텝의 Hidden State 추출 (Latent Vector)
        # (num_layers, batch, hidden_dim) -> (batch, hidden_dim)
        latent = hidden[-1]
        return latent


    def decode(self, latent):
        # latent: (batch, hidden_dim)
        
        # Latent Vector를 시퀀스 길이만큼 복제 (Repeat)
        # (batch, hidden) -> (batch, seq_len, hidden)
        decoder_input = latent.unsqueeze(1).repeat(1, self.seq_len, 1)
        
        # LSTM 통과
        decoded, _ = self.decoder(decoder_input)
        
        # 원래 차원으로 복원
        reconstructed = self.output_layer(decoded)
        return reconstructed


    def forward(self, x):
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed