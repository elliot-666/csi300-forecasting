"""
全局超参数配置
集中管理所有可调参数，方便实验对比
"""
import os

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

RAW_DATA_PATH = os.path.join(DATA_DIR, "hs300_daily.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "hs300_processed.csv")

# ==================== 数据配置 ====================
SEQ_LEN = 30           # 回看窗口长度（用过去30天预测下一天）
PRED_LEN = 1           # 预测未来天数
TRAIN_RATIO = 0.7      # 训练集比例
VAL_RATIO = 0.15       # 验证集比例
TEST_RATIO = 0.15      # 测试集比例

# 输入特征列（技术指标会在预处理阶段自动添加）
FEATURE_COLS = [
    "open", "high", "low", "close", "volume",
    "MA5", "MA10", "MA20", "MA60",
    "RSI",
    "MACD", "MACD_signal", "MACD_hist",
    "K", "D", "J",
    "daily_return", "volatility_20d",
]
TARGET_COL = "close"   # 预测目标

# ==================== 模型配置 ====================
# CNN
CNN_OUT_CHANNELS = 32   # 卷积输出通道数
CNN_KERNEL_SIZE = 3     # 卷积核大小

# BiLSTM
LSTM_HIDDEN_SIZE = 128  # LSTM隐藏层维度
LSTM_NUM_LAYERS = 2     # LSTM层数
LSTM_DROPOUT = 0.2      # LSTM层间Dropout

# Attention
ATTENTION_DIM = 64      # 注意力中间维度

# 全连接层
FC_DROPOUT = 0.3        # 全连接层Dropout

# ==================== 训练配置 ====================
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5     # L2正则化
PATIENCE = 15           # 早停耐心值（验证损失连续15轮不下降则停止）
LR_FACTOR = 0.5         # 学习率衰减因子
LR_PATIENCE = 8         # 学习率衰减耐心值

# ==================== 随机种子 ====================
SEED = 42
