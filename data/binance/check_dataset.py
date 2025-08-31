import os
import pandas as pd

DATASET_NAME = "ETHUSDT_1h_20240101_20250810"
DATASET_PATH = f"{DATASET_NAME}.parquet"

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(CURRENT_DIR, DATASET_PATH)

OUTPUT_PATH = os.path.join(CURRENT_DIR, f"{DATASET_NAME}.csv")

# 打印parquet数据集前10行，1000行到1010行
df_1 = pd.read_parquet(DATASET_PATH).head()

# 打印1000行到1010行
df_2 = pd.read_parquet(DATASET_PATH).iloc[1000:1010]
df = pd.concat([df_1, df_2])

df.to_csv(OUTPUT_PATH, index=False)

print(f"预览CSV已保存到 {OUTPUT_PATH}。")


