"""
沪深300指数历史数据获取脚本
使用 akshare 库从新浪财经获取日线数据，并保存为CSV文件
"""
import argparse
import akshare as ak
import pandas as pd
import os

# ==================== 配置 ====================
SYMBOL = "sh000300"          # 沪深300指数代码
START_DATE = "2005-04-08"    # 沪深300正式发布日期
SAVE_DIR = os.path.join(os.path.dirname(__file__), "data")
SAVE_PATH = os.path.join(SAVE_DIR, "hs300_daily.csv")

# ==================== 获取数据 ====================
print(f"正在获取沪深300指数({SYMBOL})历史日线数据...")
parser = argparse.ArgumentParser(description="Download daily CSI 300 index data")
parser.add_argument("--end-date", default="2026-05-08",
                    help="Last date to include (YYYY-MM-DD)")
args = parser.parse_args()
end_date = pd.Timestamp(args.end_date)
if end_date < pd.Timestamp(START_DATE):
    parser.error("End date precedes the start of the sample.")
if hasattr(ak, "index_zh_daily_sina"):
    df = ak.index_zh_daily_sina(symbol=SYMBOL)
else:
    df = ak.stock_zh_index_daily(symbol=SYMBOL)

# 数据类型处理
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 只保留2005年正式发布后的数据（之前的数据不完整）
df = df[df["date"].between(START_DATE, end_date)].reset_index(drop=True)
if df.empty:
    raise ValueError("No trading data in the selected date range.")

# 根据列名提取输入数据，避免上游列顺序变化
df = df.loc[:, ["date", "open", "high", "low", "close", "volume"]].copy()

# ==================== 数据概览 ====================
print(f"\n{'='*50}")
print(f"数据获取成功！")
print(f"{'='*50}")
print(f"时间范围: {df['date'].min().strftime('%Y-%m-%d')} ~ {df['date'].max().strftime('%Y-%m-%d')}")
print(f"数据条数: {len(df)} 条")
print(f"字段说明:")
print(f"  date   - 日期")
print(f"  open   - 开盘价")
print(f"  high   - 最高价")
print(f"  low    - 最低价")
print(f"  close  - 收盘价")
print(f"  volume - 成交量")

print(f"\n--- 前5条数据 ---")
print(df.head().to_string(index=False))

print(f"\n--- 基本统计信息 ---")
print(df.describe().round(2).to_string())

# 检查缺失值
missing = df.isnull().sum()
print(f"\n--- 缺失值统计 ---")
if missing.sum() == 0:
    print("无缺失值")
else:
    print(missing[missing > 0])

# ==================== 保存数据 ====================
os.makedirs(SAVE_DIR, exist_ok=True)
df.to_csv(SAVE_PATH, index=False, encoding="utf-8-sig")
print(f"\n数据已保存至: {SAVE_PATH}")
