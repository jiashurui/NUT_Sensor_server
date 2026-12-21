import math

import torch
from torch import nn


# 位置编码模块
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# 纯Transformer结构的分类器
class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, output_dim, d_model=512, transformer_layers=3, nhead=8, dropout=0.1):
        super(TransformerClassifier, self).__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)

        self.dropout = nn.Dropout(dropout)

        # 分类头（保持与已有学生模型权重一致）
        self.fc1 = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.Dropout(dropout)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.Dropout(dropout)
        )
        self.fc3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.Dropout(dropout)
        )
        self.fc4 = nn.Sequential(
            nn.Linear(64, 32),
            nn.Dropout(dropout)
        )
        self.fc5 = nn.Linear(32, output_dim)

        self.init_weights()

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = self.dropout(x)

        x = torch.mean(x, dim=1)

        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.fc4(x)
        x = self.fc5(x)
        return x
