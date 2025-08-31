import os

CUR_DIR = os.path.dirname(os.path.abspath(__file__))

TOKEN = "AAVE"
CHECK_FILE = os.path.join(CUR_DIR, f"{TOKEN}.parquet")
import pandas as pd

def check_parquet_file(file_path, token):
    """
    读取Parquet文件，提取指定行保存为CSV，并统计总行数。
    """
    if not os.path.exists(file_path):
        print(f"错误: 文件 '{file_path}' 不存在。")
        return

    try:
        print(f"正在读取文件: {file_path}")
        df = pd.read_parquet(file_path)
        
        total_rows = len(df)
        print(f"'{token}.parquet' 文件中共有 {total_rows} 条数据。")

        # 确保数据足够多以提取所需行
        if total_rows == 0:
            print("文件为空，无法提取数据。")
            return
        
        # 提取前10行
        head_10 = df.head(10)
        
        # 提取第1000-1010行
        slice_1000_1010 = pd.DataFrame() # 初始化为空DataFrame
        if total_rows > 1000:
            # iloc的范围是 [start, end)
            slice_1000_1010 = df.iloc[1000:1011]
        else:
            print("数据不足1011行，无法提取第1000-1010行。")

        # 合并数据
        if not slice_1000_1010.empty:
            sampled_df = pd.concat([head_10, slice_1000_1010])
        else:
            sampled_df = head_10
            
        output_csv_path = os.path.join(CUR_DIR, f"{token}_check.csv")
        
        # 保存到CSV
        sampled_df.to_csv(output_csv_path, index=False)
        print(f"已将样本数据保存到: {output_csv_path}")

    except Exception as e:
        print(f"处理文件时发生错误: {e}")

if __name__ == "__main__":
    check_parquet_file(CHECK_FILE, TOKEN)


