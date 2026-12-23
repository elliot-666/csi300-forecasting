"""
数据预处理模块
1. 计算技术指标（MA, RSI, MACD, KDJ）
2. 归一化
3. 滑动窗口构建样本
4. 划分训练/验证/测试集
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
from torch.utils.data import Dataset, DataLoader
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ==================== 技术指标计算 ====================

def compute_RSI(series, period=14):
    """相对强弱指标 RSI"""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_MACD(series, fast=12, slow=26, signal=9):
    """MACD指标: MACD线, 信号线, 柱状图"""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_KDJ(df, n=9, m1=3, m2=3):
    """KDJ随机指标"""
    low_min = df["low"].rolling(window=n, min_periods=n).min()
    high_max = df["high"].rolling(window=n, min_periods=n).max()
    rsv = (df["close"] - low_min) / (high_max - low_min) * 100
    rsv = rsv.fillna(50)
    K = rsv.ewm(alpha=1/m1, adjust=False).mean()
    D = K.ewm(alpha=1/m2, adjust=False).mean()
    J = 3 * K - 2 * D
    return K, D, J


def add_technical_indicators(df):
    """为DataFrame添加所有技术指标"""
    df = df.copy()

    # 移动平均线
    df["MA5"] = df["close"].rolling(window=5).mean()
    df["MA10"] = df["close"].rolling(window=10).mean()
    df["MA20"] = df["close"].rolling(window=20).mean()
    df["MA60"] = df["close"].rolling(window=60).mean()

    # RSI
    df["RSI"] = compute_RSI(df["close"])

    # MACD
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = compute_MACD(df["close"])

    # KDJ
    df["K"], df["D"], df["J"] = compute_KDJ(df)

    # 日收益率
    df["daily_return"] = df["close"].pct_change() * 100

    # 20日滚动波动率
    df["volatility_20d"] = df["daily_return"].rolling(window=20).std()

    # 删除因计算指标产生的NaN行（前60行左右）
    df = df.dropna().reset_index(drop=True)

    return df


# ==================== 数据集类 ====================

class StockDataset(Dataset):
    """股票时序数据集：滑动窗口构建样本"""

    def __init__(self, X, y):
        """
        X: (num_samples, seq_len, num_features) numpy array
        y: (num_samples,) numpy array
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ==================== 核心数据处理流程 ====================

def load_and_preprocess():
    """
    完整的数据处理流程:
    1. 加载原始数据
    2. 计算技术指标
    3. 归一化
    4. 滑动窗口
    5. 划分数据集
    返回: train_loader, val_loader, test_loader, scaler, feature_scaler
    """
    # --- 1. 加载数据 ---
    df = pd.read_csv(config.RAW_DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if df["date"].isna().any() or df["date"].duplicated().any():
        raise ValueError("Expected one row per trading date.")
    print(f"原始数据: {len(df)} 条")

    # --- 2. 计算技术指标 ---
    df = add_technical_indicators(df)
    print(f"添加技术指标后: {len(df)} 条 (去除前期NaN行)")
    print(f"特征列: {config.FEATURE_COLS}")

    # 保存处理后的数据
    df.to_csv(config.PROCESSED_DATA_PATH, index=False, encoding="utf-8-sig")

    # --- 3. 提取特征和目标 ---
    features = df[config.FEATURE_COLS].values  # (N, num_features)
    target = df[config.TARGET_COL].values      # (N,)

    # --- 4. 先确定分界，再仅用训练期数据拟合归一化参数 ---
    total = len(df) - config.SEQ_LEN
    train_end = int(total * config.TRAIN_RATIO)
    val_end = int(total * (config.TRAIN_RATIO + config.VAL_RATIO))
    if not 0 < train_end < val_end < total:
        raise ValueError("Too few observations for the requested chronological split.")

    # 样本 i 的输入行是 [i, i + SEQ_LEN)，目标行是 i + SEQ_LEN。
    # 最后一个训练样本的输入到 last_target - 1 为止。
    last_target = config.SEQ_LEN + train_end - 1
    feature_scaler = MinMaxScaler().fit(features[:last_target])
    features_scaled = feature_scaler.transform(features)
    target_column = target.reshape(-1, 1)
    target_scaler = MinMaxScaler().fit(target_column[config.SEQ_LEN:last_target + 1])
    target_scaled = target_scaler.transform(target_column).flatten()

    # --- 5. 滑动窗口构建样本 ---
    X, y = [], []
    for i in range(config.SEQ_LEN, len(features_scaled)):
        X.append(features_scaled[i - config.SEQ_LEN : i])  # 过去SEQ_LEN天的特征
        y.append(target_scaled[i])                          # 第i天的收盘价
    X = np.array(X)  # (num_samples, SEQ_LEN, num_features)
    y = np.array(y)  # (num_samples,)
    print(f"滑动窗口样本: X={X.shape}, y={y.shape}")

    # --- 6. 按时间顺序划分数据集（不能随机打乱！） ---
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"数据集划分: 训练={len(X_train)}, 验证={len(X_val)}, 测试={len(X_test)}")

    # --- 7. 创建DataLoader ---
    train_dataset = StockDataset(X_train, y_train)
    val_dataset = StockDataset(X_val, y_val)
    test_dataset = StockDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader, target_scaler, feature_scaler


if __name__ == "__main__":
    # 测试数据处理流程
    train_loader, val_loader, test_loader, target_scaler, feature_scaler = load_and_preprocess()
    # 打印一个batch看看形状
    for X_batch, y_batch in train_loader:
        print(f"\n单个batch形状: X={X_batch.shape}, y={y_batch.shape}")
        print(f"X范围: [{X_batch.min():.4f}, {X_batch.max():.4f}]")
        print(f"y范围: [{y_batch.min():.4f}, {y_batch.max():.4f}]")
        break
