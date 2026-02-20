import torch
import torch.nn as nn
import math

# 위치 정보 주입을 위한 Positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        # 위치별로 고유한 값을 미리 계산해둠 (sin, cos 주기 함수 사용)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # (Seq_Len, 1, d_model) -> (1, Seq_Len, d_model) 형태로 저장
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # 입력값(x)에 위치 정보(pe)를 더해줌
        # x: (Batch, Seq_Len, Feature)
        return x + self.pe[:, :x.size(1), :]


# 메인 모델 Class
# nhead = (Multi-Head Attention의 헤드 개수)
class TransformerAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_len, num_layers=2, nhead=4, dropout=0.1):
        super(TransformerAutoEncoder, self).__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # --------------------------------------------------------
        # [Encoder Part]
        # --------------------------------------------------------
        # 1) Input Embedding: 입력 차원을 Transformer 내부 차원(hidden_dim)으로 뻥튀기
        self.embedding = nn.Linear(input_dim, hidden_dim)
        
        # 2) Positional Encoding: 순서 정보 주입 (Transformer는 순서를 모르기 때문)
        self.pos_encoder = PositionalEncoding(hidden_dim, max_len=seq_len)
        
        # 3) Transformer Encoder Layer (핵심)
        # Self-Attention을 통해 시퀀스 전체의 관계를 학습
        encoder_layers = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # --------------------------------------------------------
        # [Decoder Part]
        # --------------------------------------------------------
        # Decoder는 여러 방식이 있지만, AE에서는 보통 대칭 구조 사용
        # 여기서는 간단하게 Encoder와 동일한 구조의 Transformer Decoder 사용
        
        # 4) Transformer Decoder Layer
        # (원래는 Target이 필요하지만, AE에서는 압축된 Latent를 다시 품)
        # 여기서는 간단히 Encoder의 역연산 개념으로 Linear Projection을 사용하거나, 
        # 혹은 Transpose Conv 등을 쓰기도 함. 
        # 가장 쉬운 방법: TransformerEncoder를 한 번 더 통과시켜 복원 (BERT 방식)
        
        decoder_layers = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim*4, dropout=dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerEncoder(decoder_layers, num_layers=num_layers)
        
        # 5) Output Projection: 다시 원래 Feature 차원으로 복원
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        # x: (Batch, Seq_Len, Input_Dim)
        
        # 임베딩 + 위치 인코딩
        x = self.embedding(x) * math.sqrt(self.hidden_dim)
        x = self.pos_encoder(x)
        
        # Transformer 통과
        # output: (Batch, Seq_Len, Hidden_Dim) -> 모든 시점의 특징을 다 가지고 있음
        encoded = self.transformer_encoder(x)
        
        # Latent Vector 추출 방법
        # 1. 평균(Mean Pooling): 전체 시퀀스 요약 (추천)
        # 2. 마지막(Last Token): LSTM처럼 마지막만 사용
        # 3. CLS Token: BERT처럼 맨 앞에 특수 토큰 사용
        
        # 여기서는 평균(Mean) 사용 -> (Batch, Hidden_Dim)
        latent = torch.mean(encoded, dim=1) 
        return latent

    def decode(self, latent):
        # latent: (Batch, Hidden_Dim)
        
        # 시퀀스 길이만큼 복제 (Batch, Seq_Len, Hidden_Dim)
        decoder_input = latent.unsqueeze(1).repeat(1, self.seq_len, 1)
        
        # 위치 인코딩 다시 추가 (복원할 때도 순서가 중요하므로)
        decoder_input = self.pos_encoder(decoder_input)
        
        # Transformer 통과
        decoded = self.transformer_decoder(decoder_input)
        
        # 원래 차원으로 복원
        reconstructed = self.output_layer(decoded)
        return reconstructed

    def forward(self, x):
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed
