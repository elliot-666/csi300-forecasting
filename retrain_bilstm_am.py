"""
重训 BiLSTM-AM (使用改进后的注意力: 温度缩放+残差连接)
保证消融实验中 BiLSTM-AM 与 CNN-BiLSTM-AM 使用相同的注意力机制
"""
import os, sys, time, json
import numpy as np
import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from utils.data_loader import load_and_preprocess
from utils.metrics import evaluate_all
from train import train_one_epoch, validate, predict
from models.cnn_bilstm_am import BiLSTMAttention

print("Loading data...")
train_loader, val_loader, test_loader, target_scaler, _ = load_and_preprocess()

lr = 0.0005
patience_val = 25
epochs = 200
seeds = [0, 7, 13, 21, 42, 99]

os.makedirs(config.MODEL_DIR, exist_ok=True)
os.makedirs(config.OUTPUT_DIR, exist_ok=True)
start_time = time.time()
best_overall_val = float("inf")
best_seed = None
save_path = os.path.join(config.MODEL_DIR, "BiLSTM-AM.pth")

for seed in seeds:
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")

    model = BiLSTMAttention(len(config.FEATURE_COLS)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8)

    best_val = float("inf")
    pat = 0
    start = time.time()

    for ep in range(1, epochs + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va = validate(model, val_loader, criterion, device)
        scheduler.step(va)
        if va < best_val:
            best_val = va
            pat = 0
            if va < best_overall_val:
                best_overall_val = va
                best_seed = seed
                torch.save(model.state_dict(), save_path)
        else:
            pat += 1
        if ep % 20 == 0 or pat == patience_val:
            elapsed = time.time() - start
            print("  s={} ep={:3d} Va={:.6f} Pat={}/{} {:.0f}s".format(
                seed, ep, va, pat, patience_val, elapsed))
        if pat >= patience_val:
            print("  s={} early stop ep={}".format(seed, ep))
            break

# 只根据验证集选取种子和检查点，最后评估一次测试集
if best_seed is None:
    raise RuntimeError("No valid checkpoint")
print("Best validation MSE: {:.6f}, seed: {}".format(best_overall_val, best_seed))
model.load_state_dict(torch.load(save_path, weights_only=True, map_location=device))
yp, yt = predict(model, test_loader, device)
y_pred = target_scaler.inverse_transform(yp.reshape(-1, 1)).flatten()
y_true = target_scaler.inverse_transform(yt.reshape(-1, 1)).flatten()
m = evaluate_all(y_true, y_pred)
print("MAE={:.2f} RMSE={:.2f} MAPE={:.2f}% R2={:.4f}".format(
    m["MAE"], m["RMSE"], m["MAPE"], m["R2"]))

# 保存预测结果
np.savez(
    os.path.join(config.OUTPUT_DIR, "BiLSTM-AM_predictions.npz"),
    y_pred=y_pred,
    y_true=y_true,
)

# 更新 metrics_summary.json
json_path = os.path.join(config.OUTPUT_DIR, "metrics_summary.json")
summary = {}
if os.path.exists(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
summary["BiLSTM-AM"] = {
    "MAE": round(float(m["MAE"]), 2),
    "RMSE": round(float(m["RMSE"]), 2),
    "MAPE": round(float(m["MAPE"]), 2),
    "R2": round(float(m["R2"]), 4),
    "params": sum(p.numel() for p in model.parameters()),
    "seed": best_seed,
    "train_time_s": round(time.time() - start_time, 1),
}
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("\nmetrics_summary.json updated:")
print(json.dumps(summary, indent=2, ensure_ascii=False))
