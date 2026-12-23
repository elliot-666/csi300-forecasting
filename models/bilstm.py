"""
基线模型2: 纯BiLSTM模型
用于与CNN-BiLSTM-AM对比
"""
import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class BiLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=config.LSTM_HIDDEN_SIZE,
                 num_layers=config.LSTM_NUM_LAYERS, dropout=config.LSTM_DROPOUT):
        super().__init__()
        self.hidden_size = hidden_size

        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # BiLSTM输出维度是 hidden_size * 2（正向+反向拼接）
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(config.FC_DROPOUT),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.bilstm(x)          # (batch, seq_len, hidden_size*2)
        out = out[:, -1, :]              # 取最后一个时间步 (batch, hidden_size*2)
        out = self.fc(out)               # (batch, 1)
        return out.squeeze(-1)           # (batch,)
