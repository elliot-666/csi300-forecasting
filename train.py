"""
统一训练脚本
支持训练所有模型（LSTM, BiLSTM, CNN-BiLSTM, BiLSTM-AM, CNN-BiLSTM-AM）
包含: 早停机制、学习率调度、训练过程记录
"""
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from utils.data_loader import load_and_preprocess
from utils.metrics import evaluate_all
from models.lstm import LSTMModel
from models.bilstm import BiLSTMModel
from models.cnn_bilstm_am import CNNBiLSTMAttention, CNNBiLSTM, BiLSTMAttention


def set_seed(seed=config.SEED):
    """固定随机种子，确保实验可复现"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name, input_size):
    """根据名称创建模型"""
    models = {
        "LSTM": lambda: LSTMModel(input_size),
        "BiLSTM": lambda: BiLSTMModel(input_size),
        "CNN-BiLSTM": lambda: CNNBiLSTM(input_size),
        "BiLSTM-AM": lambda: BiLSTMAttention(input_size),
        "CNN-BiLSTM-AM": lambda: CNNBiLSTMAttention(input_size),
    }
    if model_name not in models:
        raise ValueError(f"未知模型: {model_name}, 可选: {list(models.keys())}")
    return models[model_name]()


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(train_loader.dataset)


def validate(model, val_loader, criterion, device):
    """验证集评估"""
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item() * len(y_batch)
    return total_loss / len(val_loader.dataset)


def predict(model, data_loader, device):
    """用模型做预测，返回所有预测值"""
    model.eval()
    predictions = []
    actuals = []
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch)
            predictions.append(y_pred.cpu().numpy())
            actuals.append(y_batch.numpy())
    return np.concatenate(predictions), np.concatenate(actuals)


def train_model(model_name, train_loader, val_loader, test_loader, target_scaler):
    """
    完整训练流程
    返回: 测试集指标字典, 训练历史
    """
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = len(config.FEATURE_COLS)

    # 创建模型
    model = build_model(model_name, input_size).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*60}")
    print(f"训练模型: {model_name}  |  参数量: {param_count:,}  |  设备: {device}")
    print(f"{'='*60}")

    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.LR_FACTOR,
        patience=config.LR_PATIENCE,
    )

    # 训练循环
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    save_path = os.path.join(config.MODEL_DIR, f"{model_name}.pth")

    start_time = time.time()

    for epoch in range(1, config.EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # 早停判断
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1 or patience_counter == config.PATIENCE:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch:3d}/{config.EPOCHS} | "
                  f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
                  f"LR: {current_lr:.2e} | Patience: {patience_counter}/{config.PATIENCE} | "
                  f"Time: {elapsed:.0f}s")

        if patience_counter >= config.PATIENCE:
            print(f"  >>> 早停触发! 在第 {epoch} 轮停止训练")
            break

    total_time = time.time() - start_time
    print(f"  训练完成! 耗时: {total_time:.1f}s, 最佳验证损失: {best_val_loss:.6f}")

    # 加载最佳模型进行测试
    model.load_state_dict(torch.load(save_path, weights_only=True))

    # 测试集预测
    y_pred_scaled, y_true_scaled = predict(model, test_loader, device)

    # 反归一化还原真实价格
    y_pred_real = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true_real = target_scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()

    # 计算评估指标
    metrics = evaluate_all(y_true_real, y_pred_real)
    print(f"\n  测试集指标:")
    print(f"    MAE  = {metrics['MAE']:.2f}")
    print(f"    RMSE = {metrics['RMSE']:.2f}")
    print(f"    MAPE = {metrics['MAPE']:.2f}%")
    print(f"    R2   = {metrics['R2']:.4f}")

    return {
        "model_name": model_name,
        "metrics": metrics,
        "history": history,
        "y_pred": y_pred_real,
        "y_true": y_true_real,
        "train_time": total_time,
        "param_count": param_count,
    }


# ==================== 主入口 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="训练股票预测模型")
    parser.add_argument(
        "--model", type=str, default="all",
        help="模型名称: LSTM, BiLSTM, CNN-BiLSTM, BiLSTM-AM, CNN-BiLSTM-AM, 或 all",
    )
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Maximum training epochs")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    config.EPOCHS = args.epochs

    # 加载数据（所有模型共享同一份数据）
    print("正在加载和预处理数据...")
    train_loader, val_loader, test_loader, target_scaler, feature_scaler = load_and_preprocess()

    if args.model == "all":
        model_names = ["LSTM", "BiLSTM", "CNN-BiLSTM", "BiLSTM-AM", "CNN-BiLSTM-AM"]
    else:
        model_names = [args.model]

    all_results = {}
    for name in model_names:
        result = train_model(name, train_loader, val_loader, test_loader, target_scaler)
        all_results[name] = result

    # 保存所有结果
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # 保存预测值（用于后续可视化）
    for name, result in all_results.items():
        np.savez(
            os.path.join(config.OUTPUT_DIR, f"{name}_predictions.npz"),
            y_pred=result["y_pred"],
            y_true=result["y_true"],
        )

    # 保存对比指标汇总
    summary = {}
    for name, result in all_results.items():
        summary[name] = {
            "MAE": round(float(result["metrics"]["MAE"]), 2),
            "RMSE": round(float(result["metrics"]["RMSE"]), 2),
            "MAPE": round(float(result["metrics"]["MAPE"]), 2),
            "R2": round(float(result["metrics"]["R2"]), 4),
            "params": int(result["param_count"]),
            "train_time_s": float(round(result["train_time"], 1)),
        }

    # 保存训练历史（用于绘制loss曲线）
    history_data = {}
    for name, result in all_results.items():
        history_data[name] = result["history"]
    with open(os.path.join(config.OUTPUT_DIR, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history_data, f, indent=2)

    with open(os.path.join(config.OUTPUT_DIR, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 打印汇总表格
    print(f"\n\n{'='*80}")
    print(f"{'模型对比汇总':^70}")
    print(f"{'='*80}")
    print(f"{'模型':<20} {'MAE':>8} {'RMSE':>8} {'MAPE(%)':>8} {'R²':>8} {'参数量':>10} {'耗时(s)':>8}")
    print(f"{'-'*80}")
    for name, s in summary.items():
        print(f"{name:<20} {s['MAE']:>8.2f} {s['RMSE']:>8.2f} {s['MAPE']:>8.2f} {s['R2']:>8.4f} {s['params']:>10,} {s['train_time_s']:>8.1f}")
    print(f"{'='*80}")
