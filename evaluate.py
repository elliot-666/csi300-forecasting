"""
实验结果可视化
生成论文所需的所有对比图表:
1. 各模型训练损失曲线
2. 各模型测试集预测 vs 真实值
3. 模型对比柱状图 (MAE, RMSE, MAPE, R2)
4. CNN-BiLSTM-AM注意力权重热力图
"""
import os
import sys
import json
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC", "Heiti TC", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

OUTPUT_DIR = config.OUTPUT_DIR
MODEL_NAMES = ["LSTM", "BiLSTM", "CNN-BiLSTM", "BiLSTM-AM", "CNN-BiLSTM-AM"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]


def plot_training_curves():
    """图1: 各模型训练/验证损失曲线"""
    with open(os.path.join(OUTPUT_DIR, "training_history.json"), encoding="utf-8") as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    for i, name in enumerate(MODEL_NAMES):
        if name not in history:
            continue
        h = history[name]
        axes[0].plot(h["train_loss"], label=name, color=COLORS[i], linewidth=1.2)
        axes[1].plot(h["val_loss"], label=name, color=COLORS[i], linewidth=1.2)

    axes[0].set_title("训练损失 (Training Loss)", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("验证损失 (Validation Loss)", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "08_training_curves.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"[图8] 训练损失曲线 -> {path}")


def plot_predictions():
    """图2: 各模型在测试集上的预测值 vs 真实值"""
    fig, axes = plt.subplots(len(MODEL_NAMES), 1, figsize=(16, 4 * len(MODEL_NAMES)),
                             sharex=True)

    for i, name in enumerate(MODEL_NAMES):
        npz_path = os.path.join(OUTPUT_DIR, f"{name}_predictions.npz")
        if not os.path.exists(npz_path):
            continue
        data = np.load(npz_path)
        y_true, y_pred = data["y_true"], data["y_pred"]

        ax = axes[i]
        ax.plot(y_true, label="真实值", color="#1f77b4", linewidth=1)
        ax.plot(y_pred, label="预测值", color="#d62728", linewidth=1, alpha=0.8)
        ax.set_title(f"{name} 模型预测结果", fontsize=12)
        ax.set_ylabel("收盘价 (点)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("测试集样本序号")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "09_predictions_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"[图9] 预测对比图 -> {path}")


def plot_attention_model_detail():
    """图3: CNN-BiLSTM-AM 模型预测细节（单独大图）"""
    npz_path = os.path.join(OUTPUT_DIR, "CNN-BiLSTM-AM_predictions.npz")
    if not os.path.exists(npz_path):
        print("CNN-BiLSTM-AM预测结果不存在，跳过")
        return
    data = np.load(npz_path)
    y_true, y_pred = data["y_true"], data["y_pred"]

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), gridspec_kw={"height_ratios": [3, 1]})

    # 预测 vs 真实
    axes[0].plot(y_true, label="真实值", color="#1f77b4", linewidth=1.2)
    axes[0].plot(y_pred, label="预测值", color="#d62728", linewidth=1.2, alpha=0.85)
    axes[0].fill_between(range(len(y_true)), y_true, y_pred, alpha=0.15, color="#d62728")
    axes[0].set_title("CNN-BiLSTM-AM 模型测试集预测结果", fontsize=14)
    axes[0].set_ylabel("沪深300收盘价 (点)")
    axes[0].legend(loc="upper left", fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # 预测误差
    error = y_pred - y_true
    axes[1].bar(range(len(error)), error, color=["#2ca02c" if e >= 0 else "#d62728" for e in error],
                alpha=0.7, width=1)
    axes[1].axhline(y=0, color="black", linewidth=0.5)
    axes[1].set_title("预测误差 (预测值 - 真实值)", fontsize=12)
    axes[1].set_xlabel("测试集样本序号")
    axes[1].set_ylabel("误差 (点)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "10_attention_model_detail.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"[图10] CNN-BiLSTM-AM预测细节 -> {path}")


def plot_metrics_comparison():
    """图4: 模型指标对比柱状图"""
    json_path = os.path.join(OUTPUT_DIR, "metrics_summary.json")
    if not os.path.exists(json_path):
        print("指标汇总文件不存在，跳过")
        return
    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    metrics_to_plot = ["MAE", "RMSE", "MAPE", "R2"]
    titles = ["MAE (越小越好)", "RMSE (越小越好)", "MAPE % (越小越好)", "R² (越大越好)"]

    names = [n for n in MODEL_NAMES if n in summary]
    x = np.arange(len(names))
    width = 0.5

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
        values = [summary[n][metric] for n in names]
        bars = axes[idx].bar(x, values, width, color=COLORS[:len(names)], edgecolor="white")
        axes[idx].set_title(title, fontsize=12)
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        axes[idx].grid(True, alpha=0.3, axis="y")
        # 在柱上显示数值
        for bar, val in zip(bars, values):
            fmt = f"{val:.4f}" if metric == "R2" else f"{val:.2f}"
            axes[idx].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                           fmt, ha="center", va="bottom", fontsize=9)

    plt.suptitle("各模型评估指标对比", fontsize=15, y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "11_metrics_comparison.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[图11] 指标对比柱状图 -> {path}")


def plot_attention_heatmap():
    """图5: CNN-BiLSTM-AM 注意力权重热力图"""
    from utils.data_loader import load_and_preprocess
    from models.cnn_bilstm_am import CNNBiLSTMAttention

    model_path = os.path.join(config.MODEL_DIR, "CNN-BiLSTM-AM.pth")
    if not os.path.exists(model_path):
        print("CNN-BiLSTM-AM模型权重不存在，跳过注意力可视化")
        return

    device = torch.device("cpu")
    input_size = len(config.FEATURE_COLS)
    model = CNNBiLSTMAttention(input_size).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
    model.eval()

    # 加载测试数据
    _, _, test_loader, _, _ = load_and_preprocess()

    # 获取前20个样本的注意力权重
    n_samples = min(20, len(test_loader.dataset))
    all_weights = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            _, attn_weights = model(X_batch.to(device), return_attention=True)
            all_weights.append(attn_weights.cpu().numpy())
            if sum(len(w) for w in all_weights) >= n_samples:
                break
    all_weights = np.concatenate(all_weights)[:n_samples]

    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(all_weights, aspect="auto", cmap="YlOrRd")
    ax.set_title(f"CNN-BiLSTM-AM 注意力权重热力图 (测试集前{n_samples}个样本)", fontsize=13)
    ax.set_xlabel("时间步")
    ax.set_ylabel("样本编号")
    ax.set_yticks(range(n_samples))
    fig.colorbar(im, ax=ax, shrink=0.8, label="注意力权重")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "12_attention_heatmap.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"[图12] 注意力权重热力图 -> {path}")


if __name__ == "__main__":
    print("正在生成实验结果图表...\n")
    try:
        plot_training_curves()
    except Exception as e:
        print(f"[跳过] 训练曲线图 (训练历史文件不可用): {e}")
    plot_predictions()
    plot_attention_model_detail()
    plot_metrics_comparison()
    plot_attention_heatmap()
    print("\n所有图表生成完成!")
