"""
沪深300指数数据可视化与探索性分析
生成多张图表帮助熟悉数据特征，为后续建模做准备
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无GUI环境下保存图片
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

# ==================== 配置 ====================
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC", "Heiti TC", "Noto Sans CJK SC", "DejaVu Sans"]       # 中文显示
plt.rcParams["axes.unicode_minus"] = False          # 负号显示
plt.rcParams["figure.dpi"] = 150

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "hs300_daily.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 加载数据 ====================
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
print(f"已加载数据: {len(df)} 条, 时间范围: {df['date'].min()} ~ {df['date'].max()}")

# ==================== 图1: 收盘价走势图 ====================
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df["date"], df["close"], color="#1f77b4", linewidth=0.8)
ax.set_title("沪深300指数收盘价走势", fontsize=14)
ax.set_xlabel("日期")
ax.set_ylabel("收盘价 (点)")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(True, alpha=0.3)
plt.tight_layout()
path1 = os.path.join(OUTPUT_DIR, "01_close_price_trend.png")
fig.savefig(path1)
plt.close(fig)
print(f"[图1] 收盘价走势图 -> {path1}")

# ==================== 图2: 成交量走势图 ====================
fig, ax = plt.subplots(figsize=(14, 4))
ax.bar(df["date"], df["volume"] / 1e8, width=2, color="#2ca02c", alpha=0.7)
ax.set_title("沪深300指数日成交量", fontsize=14)
ax.set_xlabel("日期")
ax.set_ylabel("成交量 (亿)")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(True, alpha=0.3)
plt.tight_layout()
path2 = os.path.join(OUTPUT_DIR, "02_volume_trend.png")
fig.savefig(path2)
plt.close(fig)
print(f"[图2] 成交量走势图 -> {path2}")

# ==================== 图3: 日收益率分布 ====================
df["daily_return"] = df["close"].pct_change() * 100  # 百分比

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 日收益率时序
axes[0].plot(df["date"], df["daily_return"], color="#ff7f0e", linewidth=0.4, alpha=0.8)
axes[0].axhline(y=0, color="black", linewidth=0.5)
axes[0].set_title("日收益率时序图")
axes[0].set_xlabel("日期")
axes[0].set_ylabel("日收益率 (%)")
axes[0].set_ylim(-12, 12)
axes[0].grid(True, alpha=0.3)

# 日收益率直方图
axes[1].hist(df["daily_return"].dropna(), bins=100, color="#ff7f0e", alpha=0.7, edgecolor="white")
axes[1].axvline(x=0, color="black", linewidth=0.8)
axes[1].set_title("日收益率分布直方图")
axes[1].set_xlabel("日收益率 (%)")
axes[1].set_ylabel("频次")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
path3 = os.path.join(OUTPUT_DIR, "03_daily_return.png")
fig.savefig(path3)
plt.close(fig)
print(f"[图3] 日收益率分布 -> {path3}")

# ==================== 图4: 移动平均线 ====================
df["MA5"] = df["close"].rolling(window=5).mean()
df["MA20"] = df["close"].rolling(window=20).mean()
df["MA60"] = df["close"].rolling(window=60).mean()

# 取样本中最近3年数据展示
recent = df[df["date"] >= df["date"].max() - pd.DateOffset(years=3)].copy()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(recent["date"], recent["close"], label="收盘价", linewidth=1, color="#1f77b4")
ax.plot(recent["date"], recent["MA5"], label="MA5", linewidth=0.8, color="#ff7f0e", alpha=0.8)
ax.plot(recent["date"], recent["MA20"], label="MA20", linewidth=0.8, color="#2ca02c", alpha=0.8)
ax.plot(recent["date"], recent["MA60"], label="MA60", linewidth=0.8, color="#d62728", alpha=0.8)
ax.set_title("沪深300指数收盘价与移动平均线 (近3年)", fontsize=14)
ax.set_xlabel("日期")
ax.set_ylabel("价格 (点)")
ax.legend(loc="best")
ax.grid(True, alpha=0.3)
plt.tight_layout()
path4 = os.path.join(OUTPUT_DIR, "04_moving_averages.png")
fig.savefig(path4)
plt.close(fig)
print(f"[图4] 移动平均线 -> {path4}")

# ==================== 图5: 特征相关性热力图 ====================
corr_cols = ["open", "high", "low", "close", "volume"]
corr_matrix = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr_matrix.values, cmap="RdYlBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols)))
ax.set_yticks(range(len(corr_cols)))
col_labels = ["开盘价", "最高价", "最低价", "收盘价", "成交量"]
ax.set_xticklabels(col_labels, rotation=45, ha="right")
ax.set_yticklabels(col_labels)
# 在每个格子中显示数值
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, f"{corr_matrix.values[i, j]:.3f}",
                ha="center", va="center", fontsize=10,
                color="white" if abs(corr_matrix.values[i, j]) > 0.7 else "black")
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("特征相关性热力图", fontsize=14)
plt.tight_layout()
path5 = os.path.join(OUTPUT_DIR, "05_correlation_heatmap.png")
fig.savefig(path5)
plt.close(fig)
print(f"[图5] 特征相关性热力图 -> {path5}")

# ==================== 图6: 年度收益率统计 ====================
df["year"] = df["date"].dt.year
yearly = df.groupby("year")["close"].agg(["first", "last"])
yearly["annual_return"] = (yearly["last"] - yearly["first"]) / yearly["first"] * 100

fig, ax = plt.subplots(figsize=(14, 5))
colors = ["#2ca02c" if r >= 0 else "#d62728" for r in yearly["annual_return"]]
ax.bar(yearly.index, yearly["annual_return"], color=colors, edgecolor="white")
ax.axhline(y=0, color="black", linewidth=0.8)
ax.set_title("沪深300指数年度收益率", fontsize=14)
ax.set_xlabel("年份")
ax.set_ylabel("年度收益率 (%)")
ax.set_xticks(yearly.index)
ax.set_xticklabels(yearly.index, rotation=45)
# 在柱状图上显示数值
for idx, val in zip(yearly.index, yearly["annual_return"]):
    ax.text(idx, val + (1.5 if val >= 0 else -3.5), f"{val:.1f}%",
            ha="center", fontsize=7)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
path6 = os.path.join(OUTPUT_DIR, "06_annual_return.png")
fig.savefig(path6)
plt.close(fig)
print(f"[图6] 年度收益率统计 -> {path6}")

# ==================== 图7: 波动率分析 (20日滚动标准差) ====================
df["volatility_20d"] = df["daily_return"].rolling(window=20).std()

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].plot(df["date"], df["close"], color="#1f77b4", linewidth=0.8)
axes[0].set_title("收盘价走势")
axes[0].set_ylabel("收盘价 (点)")
axes[0].grid(True, alpha=0.3)

axes[1].fill_between(df["date"], df["volatility_20d"], color="#d62728", alpha=0.5)
axes[1].plot(df["date"], df["volatility_20d"], color="#d62728", linewidth=0.5)
axes[1].set_title("20日滚动波动率 (日收益率标准差)")
axes[1].set_xlabel("日期")
axes[1].set_ylabel("波动率 (%)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
path7 = os.path.join(OUTPUT_DIR, "07_volatility.png")
fig.savefig(path7)
plt.close(fig)
print(f"[图7] 波动率分析 -> {path7}")

# ==================== 输出统计摘要 ====================
print(f"\n{'='*50}")
print("数据分析摘要")
print(f"{'='*50}")
print(f"总交易日数: {len(df)}")
print(f"时间跨度: {df['date'].min().strftime('%Y-%m-%d')} ~ {df['date'].max().strftime('%Y-%m-%d')}")
print(f"收盘价范围: {df['close'].min():.2f} ~ {df['close'].max():.2f}")
print(f"日均成交量: {df['volume'].mean()/1e8:.2f} 亿")
print(f"日收益率均值: {df['daily_return'].mean():.4f}%")
print(f"日收益率标准差: {df['daily_return'].std():.4f}%")
print(f"最大单日涨幅: {df['daily_return'].max():.2f}%")
print(f"最大单日跌幅: {df['daily_return'].min():.2f}%")
print(f"\n所有图表已保存至: {OUTPUT_DIR}")
