"""
核心模型: CNN-BiLSTM-Attention 混合模型

架构:
    输入 (batch, seq_len, features)
      -> Conv1D + BatchNorm + ReLU    (提取局部时间模式)
      -> BiLSTM                     (建模双向时序依赖)
      -> Attention                  (加权聚合关键时间步)
      -> FC                         (输出预测值)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class Attention(nn.Module):
    """
    改进版加性注意力机制
    - 温度缩放 (temperature < 1): 使权重分布更尖锐, 聚焦关键时间步
    - 残差连接: context += BiLSTM最后时间步输出, 保留近期信息
    输入: BiLSTM所有时间步的输出 (batch, seq_len, hidden_dim)
    输出: 加权上下文向量 (batch, hidden_dim)
          注意力权重 (batch, seq_len) —— 用于可视化
    """
    def __init__(self, hidden_dim, attention_dim=config.ATTENTION_DIM, temperature=0.3):
        super().__init__()
        self.temperature = temperature
        self.W = nn.Linear(hidden_dim, attention_dim, bias=True)
        self.V = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_dim)

        # Step 1: 计算注意力分数 (带温度缩放)
        energy = torch.tanh(self.W(lstm_output))   # (batch, seq_len, attention_dim)
        scores = self.V(energy).squeeze(-1)        # (batch, seq_len)
        scores = scores / self.temperature         # 温度缩放，使分布更尖锐

        # Step 2: Softmax归一化为概率分布
        weights = F.softmax(scores, dim=1)         # (batch, seq_len)

        # Step 3: 加权求和
        context = torch.bmm(
            weights.unsqueeze(1),  # (batch, 1, seq_len)
            lstm_output            # (batch, seq_len, hidden_dim)
        ).squeeze(1)               # (batch, hidden_dim)

        # Step 4: 残差连接，加上最后时间步输出，保留最近信息
        context = context + lstm_output[:, -1, :]

        return context, weights


class CNNBiLSTMAttention(nn.Module):
    """CNN-BiLSTM-Attention 混合模型"""

    def __init__(self, input_size,
                 cnn_out_channels=config.CNN_OUT_CHANNELS,
                 cnn_kernel_size=config.CNN_KERNEL_SIZE,
                 lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
                 lstm_num_layers=config.LSTM_NUM_LAYERS,
                 lstm_dropout=config.LSTM_DROPOUT,
                 attention_dim=config.ATTENTION_DIM,
                 fc_dropout=config.FC_DROPOUT):
        super().__init__()

        self.input_size = input_size

        # ---- CNN特征提取 ----
        # 单层卷积 + BatchNorm，same padding保持序列长度
        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, cnn_out_channels, kernel_size=cnn_kernel_size,
                      padding=cnn_kernel_size // 2),
            nn.BatchNorm1d(cnn_out_channels),
            nn.ReLU(),
        )

        # ---- BiLSTM层 ----
        # CNN输出保持原始序列长度 seq_len
        self.bilstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
        )

        # ---- Attention层 ----
        bilstm_output_dim = lstm_hidden_size * 2
        self.attention = Attention(bilstm_output_dim, attention_dim)

        # ---- 全连接输出层 ----
        self.fc = nn.Sequential(
            nn.Linear(bilstm_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, return_attention=False):
        """
        x: (batch, seq_len, input_size)
        return_attention: 是否返回注意力权重（用于可视化）
        """
        # ---- CNN ----
        cnn_input = x.permute(0, 2, 1)            # (batch, features, seq_len)
        cnn_out = self.cnn(cnn_input)              # (batch, cnn_channels, seq_len)
        cnn_out = cnn_out.permute(0, 2, 1)         # (batch, seq_len, cnn_channels)

        # ---- BiLSTM ----
        lstm_out, _ = self.bilstm(cnn_out)         # (batch, seq_len, hidden*2)

        # ---- Attention ----
        context, attn_weights = self.attention(lstm_out)  # (batch, hidden*2)

        # ---- FC ----
        out = self.fc(context)                     # (batch, 1)
        out = out.squeeze(-1)                      # (batch,)

        if return_attention:
            return out, attn_weights
        return out


# ==================== 消融实验模型 ====================

class CNNBiLSTM(nn.Module):
    """消融: CNN-BiLSTM (去掉Attention)"""

    def __init__(self, input_size,
                 cnn_out_channels=config.CNN_OUT_CHANNELS,
                 cnn_kernel_size=config.CNN_KERNEL_SIZE,
                 lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
                 lstm_num_layers=config.LSTM_NUM_LAYERS,
                 lstm_dropout=config.LSTM_DROPOUT,
                 fc_dropout=config.FC_DROPOUT):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, cnn_out_channels, cnn_kernel_size,
                      padding=cnn_kernel_size // 2),
            nn.BatchNorm1d(cnn_out_channels),
            nn.ReLU(),
        )

        self.bilstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
        )

        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        cnn_input = x.permute(0, 2, 1)
        cnn_out = self.cnn(cnn_input).permute(0, 2, 1)
        lstm_out, _ = self.bilstm(cnn_out)
        out = lstm_out[:, -1, :]                   # 取最后时间步（无Attention）
        out = self.fc(out)
        return out.squeeze(-1)


class BiLSTMAttention(nn.Module):
    """消融: BiLSTM-Attention (去掉CNN)"""

    def __init__(self, input_size,
                 lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
                 lstm_num_layers=config.LSTM_NUM_LAYERS,
                 lstm_dropout=config.LSTM_DROPOUT,
                 attention_dim=config.ATTENTION_DIM,
                 fc_dropout=config.FC_DROPOUT):
        super().__init__()

        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
        )

        bilstm_output_dim = lstm_hidden_size * 2
        self.attention = Attention(bilstm_output_dim, attention_dim)

        self.fc = nn.Sequential(
            nn.Linear(bilstm_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, return_attention=False):
        lstm_out, _ = self.bilstm(x)               # 直接输入BiLSTM（无CNN）
        context, weights = self.attention(lstm_out)
        out = self.fc(context).squeeze(-1)
        if return_attention:
            return out, weights
        return out
