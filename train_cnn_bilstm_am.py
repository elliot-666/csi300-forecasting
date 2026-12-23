"""
CNN-BiLSTM-AM 专用训练脚本
使用经过超参数搜索确认的最佳配置直接训练，无需再次搜索。

原实验第二轮搜索选定的超参数:
  temperature = 0.3   (注意力温度缩放，使权重分布更尖锐)
  attention_dim = 64
  learning_rate = 0.0005
  fc_dropout = 0.3
  seed = 42

改进注意力机制 (已写入 models/cnn_bilstm_am.py):
  - 温度缩放: scores = scores / 0.3
  - 残差连接: context = context + lstm_output[:, -1, :]

运行方式:
  python train_cnn_bilstm_am.py
"""

import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from utils.data_loader import load_and_preprocess
from utils.metrics import evaluate_all
from train import train_one_epoch, validate, predict
from models.cnn_bilstm_am import CNNBiLSTMAttention

# ==================== 最佳超参数 ====================
BEST_SEED = 42
BEST_LR = 0.0005
BEST_FC_DROPOUT = 0.3
EPOCHS = 200
PATIENCE = 25
LR_PATIENCE = 8
LR_FACTOR = 0.5
WEIGHT_DECAY = 1e-5
# 注意: temperature=0.3 和 attention_dim=64 已直接写入
# models/cnn_bilstm_am.py 的 Attention 类，无需在此重复设置


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    print("=" * 60)
    print("  CNN-BiLSTM-AM 训练 (最佳超参数)")
    print("=" * 60)
    print("  seed={}, lr={}, fc_dropout={}, patience={}".format(
        BEST_SEED, BEST_LR, BEST_FC_DROPOUT, PATIENCE))
    print("  attention: temperature=0.3 + 残差连接")
    print("=" * 60)

    # 加载数据
    print("\n[1/4] 加载数据...")
    train_loader, val_loader, test_loader, target_scaler, _ = load_and_preprocess()

    # 固定随机种子
    set_seed(BEST_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("  设备: {}".format(device))

    # 创建模型（使用最佳 fc_dropout）
    print("\n[2/4] 创建模型...")
    model = CNNBiLSTMAttention(
        input_size=len(config.FEATURE_COLS),
        fc_dropout=BEST_FC_DROPOUT,
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print("  参数量: {:,}".format(param_count))

    # 优化器和调度器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=BEST_LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE
    )

    # 训练
    print("\n[3/4] 开始训练...")
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    save_path = os.path.join(config.MODEL_DIR, "CNN-BiLSTM-AM.pth")

    best_val_loss = float("inf")
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1 or patience_counter == PATIENCE:
            elapsed = time.time() - start_time
            print("  Epoch {:3d}/{} | Train={:.6f} Val={:.6f} | "
                  "LR={:.2e} | Pat={}/{} | {:.0f}s".format(
                      epoch, EPOCHS, train_loss, val_loss,
                      current_lr, patience_counter, PATIENCE, elapsed))

        if patience_counter >= PATIENCE:
            print("  >>> 早停触发! 第 {} 轮停止".format(epoch))
            break

    total_time = time.time() - start_time
    print("  训练完成! 耗时: {:.1f}s, 最佳验证损失: {:.6f}".format(
        total_time, best_val_loss))

    # 评估
    print("\n[4/4] 测试集评估...")
    model.load_state_dict(torch.load(save_path, weights_only=True))
    y_pred_scaled, y_true_scaled = predict(model, test_loader, device)
    y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = target_scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()
    m = evaluate_all(y_true, y_pred)

    print("\n  ===== 测试集指标 =====")
    print("  MAE  = {:.2f}".format(m["MAE"]))
    print("  RMSE = {:.2f}".format(m["RMSE"]))
    print("  MAPE = {:.2f}%".format(m["MAPE"]))
    print("  R2   = {:.4f}".format(m["R2"]))
    print("  模型已保存至: {}".format(save_path))

    # 保存预测结果
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    pred_path = os.path.join(config.OUTPUT_DIR, "CNN-BiLSTM-AM_predictions.npz")
    np.savez(pred_path, y_pred=y_pred, y_true=y_true)
    print("  预测值已保存至: {}".format(pred_path))

    # 更新 metrics_summary.json
    json_path = os.path.join(config.OUTPUT_DIR, "metrics_summary.json")
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {}

    summary["CNN-BiLSTM-AM"] = {
        "MAE": round(float(m["MAE"]), 2),
        "RMSE": round(float(m["RMSE"]), 2),
        "MAPE": round(float(m["MAPE"]), 2),
        "R2": round(float(m["R2"]), 4),
        "params": int(param_count),
        "train_time_s": round(total_time, 1),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("  metrics_summary.json 已更新")

    print("\n训练完毕! 如需生成图表请运行: python evaluate.py")


if __name__ == "__main__":
    main()
