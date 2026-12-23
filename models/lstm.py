"""
基线模型1: 纯LSTM模型
用于与CNN-BiLSTM-AM对比
"""
import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=config.LSTM_HIDDEN_SIZE,
                 num_layers=config.LSTM_NUM_LAYERS, dropout=config.LSTM_DROPOUT):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(config.FC_DROPOUT),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)       # (batch, seq_len, hidden_size)
        out = lstm_out[:, -1, :]         # 取最后一个时间步 (batch, hidden_size)
        out = self.fc(out)               # (batch, 1)
        return out.squeeze(-1)           # (batch,)
