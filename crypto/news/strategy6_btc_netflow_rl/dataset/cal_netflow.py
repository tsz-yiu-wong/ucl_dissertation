
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(CURRENT_DIR, "..", "..", "..", "..")

# --- 输入文件路径 ---
# Bitcoin ETF net flow数据
# 数据格式：Date,IBIT,FBTC,BITB,ARKB,BTCO,EZBC,BRRR,HODL,BTCW,GBTC,BTC,Total
# SAMPLE: 2024-01-11,111.7,227.0,237.9,65.3,17.4,50.1,29.4,10.6,1.0,-95.1,-,655.3
BITCOIN_ETF_NET_FLOW_DATA_PATH = os.path.join(PROJECT_DIR, "data", "other", "bitcoin_etf_flow_normalized.csv")

# --- 输出文件路径 ---
OUTPUT_CSV_PATH = os.path.join(CURRENT_DIR, "BTC_ETF_netflow_data.csv")


def _calculate_slope(y_values):
    """
    辅助函数：使用线性回归计算时间序列的斜率。
    """
    x_values = np.arange(len(y_values))
    # 使用 np.polyfit 进行1次多项式拟合（即线性拟合），返回斜率和截距
    slope, _ = np.polyfit(x_values, y_values, 1)
    return slope


def analyze_net_flow():
    """
    分析比特币ETF资金净流入的速度（Velocity）和加速度（Acceleration）。

    计算逻辑说明:
    1.  数据清理:
        - 读取数据，并将'-'和0视为空值。
        - 移除任何在'Date'或'Total'列中包含无效值（如文本、空值）的行。

    2.  速度 (Velocity) 计算:
        - net_flow_1d_vel: 1天的速度，直接使用当天的净流入值 'Total'。这是最原始的单日速度。
        - net_flow_3d_vel & net_flow_7d_vel: 3天和7天的速度，采用更稳健的线性回归斜率法。
          对于每个时间点，取其过去N天（3天或7天）的净流入数据，
          对这些数据点进行线性回归拟合，得到的直线斜率即为当日的速度。
          这个斜率代表了这N天内资金流动的最佳线性趋势。

    3.  加速度 (Acceleration) 计算:
        - 加速度被定义为速度的变化率，即 Velocity(t) - Velocity(t-1)。
        - net_flow_1d_acc, net_flow_3d_acc, net_flow_7d_acc 分别是对应时间窗口速度的每日变化量。
          它反映了趋势变化的“二阶导数”，正值表示趋势在加速，负值表示在减速。
    """
    try:
        # 1. 读取数据，并将'-'视为空值，方便后续处理
        df = pd.read_csv(BITCOIN_ETF_NET_FLOW_DATA_PATH, na_values=['-'])
    except FileNotFoundError as e:
        print(f"错误：找不到数据文件: {e}")
        return

    # --- 数据清理 ---
    # a. 清理 'Date' 列
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])
    df['Date'] = df['Date'].dt.strftime('%Y%m%d').astype(int)
    
    # b. 清理 'Total' 列，将0也视为空值并移除
    df['Total'] = pd.to_numeric(df['Total'], errors='coerce')
    df.loc[df['Total'] == 0, 'Total'] = np.nan
    df = df.dropna(subset=['Total'])

    # 按日期排序并重置索引，确保diff()和rolling()计算正确
    df = df.sort_values(by='Date').reset_index(drop=True)
    
    # 将整数日期转换为datetime对象，方便绘图
    df['datetime'] = pd.to_datetime(df['Date'], format='%Y%m%d')

    # --- 计算速度和加速度 ---
    # 1d
    df['net_flow_1d_vel'] = df['Total']
    df['net_flow_1d_acc'] = df['net_flow_1d_vel'].diff()

    # 3d 和 7d
    for window in [3, 7]:
        vel_col = f'net_flow_{window}d_vel'
        acc_col = f'net_flow_{window}d_acc'
        # 使用rolling().apply()计算每个窗口的斜率作为速度
        # raw=True 表示传递numpy数组给函数，速度更快
        df[vel_col] = df['Total'].rolling(window=window).apply(
            _calculate_slope, raw=True
        )
        df[acc_col] = df[vel_col].diff()

    # --- 保存结果到CSV ---
    # 创建一个 YYYY-MM-DD 格式的日期列用于输出
    df['date_for_output'] = df['datetime'].dt.strftime('%Y-%m-%d')
    output_cols = ['date_for_output', 
                   'net_flow_1d_vel', 'net_flow_1d_acc',
                   'net_flow_3d_vel', 'net_flow_3d_acc',
                   'net_flow_7d_vel', 'net_flow_7d_acc']
    df_to_save = df[output_cols].rename(columns={'date_for_output': 'date'})
    df_to_save.to_csv(OUTPUT_CSV_PATH, index=False, float_format='%.2f')
    print(f"净流入分析已保存到: {OUTPUT_CSV_PATH}")

   

if __name__ == "__main__":
    analyze_net_flow()

