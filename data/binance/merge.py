import os
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 修正文件名配置
DATASET_1_NAME = "BTCUSDT_1h_20240101_20250730"
DATASET_1_PATH = os.path.join(CURRENT_DIR, f"{DATASET_1_NAME}.parquet")

DATASET_2_NAME = "BTCUSDT_1h_20250730_20250804" 
DATASET_2_PATH = os.path.join(CURRENT_DIR, f"{DATASET_2_NAME}.parquet")

OUTPUT_NAME = "BTCUSDT_1h_20240101_20250804"
OUTPUT_PATH = os.path.join(CURRENT_DIR, f"{OUTPUT_NAME}.parquet")

print("正在加载数据集...")
df_1 = pd.read_parquet(DATASET_1_PATH)
df_2 = pd.read_parquet(DATASET_2_PATH)

print(f"数据集1: {len(df_1):,} 行，时间范围: {df_1['open_time'].min()} 到 {df_1['open_time'].max()}")
print(f"数据集2: {len(df_2):,} 行，时间范围: {df_2['open_time'].min()} 到 {df_2['open_time'].max()}")

# 合并数据
print("正在合并数据...")
df = pd.concat([df_1, df_2])

print(f"合并前总行数: {len(df):,}")

# 去除重复行（基于所有列）
print("正在去除重复数据...")
df = df.drop_duplicates()

print(f"去重后行数: {len(df):,}")

# 按时间排序
print("正在按时间排序...")
df = df.sort_values('open_time').reset_index(drop=True)

# 验证时间连续性
print("验证最终数据...")
print(f"最终数据集: {len(df):,} 行")
print(f"时间范围: {df['open_time'].min()} 到 {df['open_time'].max()}")

# 检查是否还有重复
duplicates = df.duplicated().sum()
print(f"剩余重复行数: {duplicates}")

# 保存合并后的数据
print(f"正在保存到 {OUTPUT_PATH}...")
df.to_parquet(OUTPUT_PATH)

print("合并完成！")
print(df.head())