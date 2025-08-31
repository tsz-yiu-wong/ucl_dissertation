#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
策略通用函数模块
包含数据加载、策略模拟、性能分析等函数
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

from config import (
    BTC_ETF_DATA_PATH, BTC_PRICE_DATA_PATH, INITIAL_CAPITAL
)

# 设置中文字体，优先使用黑体，然后是 Arial Unicode MS
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False

def load_and_prepare_data(start_date, end_date, lookback_window=0):
    """
    加载并准备在指定日期范围内的数据
    新增：lookback_window, 用于加载回测开始日期之前的预热数据
    """
    print(f"正在加载从 {start_date} 到 {end_date} 的数据 (包含 {lookback_window} 天的预热数据)...")
    
    # 加载净流量数据
    netflow_df = pd.read_csv(BTC_ETF_DATA_PATH)
    netflow_df['date'] = pd.to_datetime(netflow_df['date'])
    
    # 加载价格数据
    price_df = pd.read_parquet(BTC_PRICE_DATA_PATH)
    price_df['open_time'] = pd.to_datetime(price_df['open_time'])
    
    # 修正：计算包含预热期的实际开始日期
    data_start_date = pd.to_datetime(start_date) - pd.Timedelta(days=lookback_window)
    end_date = pd.to_datetime(end_date)
    
    # 使用新的时间范围过滤数据
    netflow_df = netflow_df[(netflow_df['date'] >= data_start_date) & (netflow_df['date'] < end_date)].copy()
    price_df = price_df[(price_df['open_time'] >= data_start_date) & (price_df['open_time'] < end_date)].copy()
    
    if len(netflow_df) == 0 or len(price_df) == 0:
        raise ValueError(f"在 {data_start_date} 到 {end_date} 范围内没有足够的数据")
        
    print(f"数据加载完成: 净流量 {len(netflow_df)} 天, 价格 {len(price_df)} 小时")
    
    # 合并数据
    daily_price = price_df.groupby(price_df['open_time'].dt.date).agg({
        'close': 'last', 'high': 'max', 'low': 'min', 'open': 'first'
    }).reset_index()
    daily_price.columns = ['date', 'close', 'high', 'low', 'open']
    daily_price['date'] = pd.to_datetime(daily_price['date'])
    
    merged_df = pd.merge(netflow_df, daily_price, on='date', how='right')
    merged_df = merged_df.sort_values('date').reset_index(drop=True)
    
    # 前向填充周末和节假日的净流量数据
    merged_df['net_flow_1d_vel'] = merged_df['net_flow_1d_vel'].ffill()
    merged_df['net_flow_1d_acc'] = merged_df['net_flow_1d_acc'].ffill()
    merged_df.fillna(0, inplace=True)
    
    return merged_df

def run_strategy_simulation(data, params, initial_capital=INITIAL_CAPITAL):
    """
    运行策略回测
    """
    capital = initial_capital
    position = 0.0
    entry_price = 0.0
    entry_date = None
    
    portfolio_values = [initial_capital]
    trades = []
    
    # 解包参数
    vel_buy_threshold = params['vel_buy_threshold']
    vel_sell_threshold = params['vel_sell_threshold']
    acc_buy_threshold = params['acc_buy_threshold']
    acc_sell_threshold = params['acc_sell_threshold']
    stop_loss_pct = params['stop_loss_pct']
    take_profit_pct = params['take_profit_pct']
    position_size = params['position_size']
    min_hold_days = params.get('min_hold_days', 1)
    trend_filter = params.get('trend_filter', False)

    for i in range(1, len(data)):
        current_data = data.iloc[i]
        prev_data = data.iloc[i-1]
        current_price = current_data['close']
        net_flow_vel = prev_data['net_flow_1d_vel']
        net_flow_acc = prev_data['net_flow_1d_acc']
        
        # 趋势过滤逻辑
        trend_aligned = True
        if trend_filter and i >= 10:
            short_trend = (current_price - data.iloc[i-5]['close']) / data.iloc[i-5]['close']
            long_trend = (current_price - data.iloc[i-10]['close']) / data.iloc[i-10]['close']
            trend_aligned = short_trend > 0 and long_trend > 0

        # 交易逻辑
        if position == 0:
            if net_flow_vel > vel_buy_threshold and net_flow_acc > acc_buy_threshold and trend_aligned:
                position = position_size
                entry_price = current_price
                entry_date = current_data['date']
                trades.append({'date': current_data['date'], 'action': 'BUY', 'price': current_price, 'size': position, 'profit': 0, 'days_held': 0})
        else:
            price_change = (current_price - entry_price) / entry_price
            days_held = (current_data['date'] - entry_date).days
            can_sell = days_held >= min_hold_days

            if can_sell:
                sell_condition = False
                action_type = ''
                if price_change <= -stop_loss_pct:
                    sell_condition = True
                    action_type = 'STOP_LOSS'
                elif price_change >= take_profit_pct:
                    sell_condition = True
                    action_type = 'TAKE_PROFIT'
                elif net_flow_vel < vel_sell_threshold or net_flow_acc < acc_sell_threshold:
                    sell_condition = True
                    action_type = 'SELL'
                
                if sell_condition:
                    profit = capital * position * price_change
                    capital += profit
                    trades.append({'date': current_data['date'], 'action': action_type, 'price': current_price, 'size': -position, 'profit': profit, 'days_held': days_held})
                    position = 0.0
                    entry_price = 0.0

        # 更新投资组合价值
        if position > 0:
            portfolio_value = capital * (1 + position * ((current_price / entry_price) - 1))
        else:
            portfolio_value = capital
        portfolio_values.append(portfolio_value)

    return trades, portfolio_values

def analyze_performance(portfolio_values, trades, initial_capital=INITIAL_CAPITAL):
    """
    分析策略表现
    """
    final_value = portfolio_values[-1]
    total_return = (final_value - initial_capital) / initial_capital
    
    days = len(portfolio_values)
    if days > 1:
        annualized_return = (final_value / initial_capital) ** (365 / days) - 1
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(365) if np.std(returns) > 0 else 0
        
        portfolio_values_arr = np.array(portfolio_values)
        peak = np.maximum.accumulate(portfolio_values_arr)
        drawdown = (peak - portfolio_values_arr) / peak
        max_drawdown = np.max(drawdown)
    else:
        annualized_return = 0
        sharpe_ratio = 0
        max_drawdown = 0

    sell_trades = [t for t in trades if t['action'] in ['SELL', 'STOP_LOSS', 'TAKE_PROFIT']]
    win_rate = len([t for t in sell_trades if t['profit'] > 0]) / len(sell_trades) if sell_trades else 0
    
    # 修改: 计算平均每笔交易收益率
    if sell_trades:
        # 计算总收益和总交易次数
        total_profit = sum(t['profit'] for t in sell_trades)
        # 使用初始资本计算平均收益率
        avg_trade_profit = (total_profit / initial_capital) / len(sell_trades)
    else:
        avg_trade_profit = 0
        
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'avg_trade_profit': avg_trade_profit,
        'num_trades': len(trades),
        'final_value': final_value
    }

def plot_backtest_results(portfolio_values, trades, data, title, filename):
    """
    绘制回测结果图表，分别保存三个独立的图表
    """
    # 确保数据长度匹配
    num_days_simulated = len(portfolio_values) - 1
    if num_days_simulated <= 0:
        print("Warning: Insufficient simulation days to generate plots.")
        return
        
    plot_data = data.iloc[-num_days_simulated:].copy()
    plot_data['date'] = pd.to_datetime(plot_data['date'])
    plot_data['portfolio_value'] = portfolio_values[1:]
    
    # 获取文件名（不含扩展名）和扩展名
    filename_base = os.path.splitext(filename)[0]
    filename_ext = os.path.splitext(filename)[1]

    # --- 图 1: BTC 价格和交易点 ---
    plt.figure(figsize=(16, 6))
    plt.plot(plot_data['date'], plot_data['close'], label='BTC Price', color='orange', alpha=0.7)
    
    min_date, max_date = plot_data['date'].min(), plot_data['date'].max()
    
    buy_trades = [t for t in trades if 
                  (t.get('units_direction') == 'BUY' or t.get('action') == 'BUY') and 
                  min_date <= pd.to_datetime(t['date']) <= max_date]
    if buy_trades:
        buy_dates = [pd.to_datetime(t['date']) for t in buy_trades]
        buy_prices = [t['price'] for t in buy_trades]
        plt.scatter(buy_dates, buy_prices, marker='^', color='green', s=100, label='Buy')
    
    sell_trades = [t for t in trades if 
                   (t.get('units_direction') == 'SELL' or t.get('action') == 'SELL') and 
                   min_date <= pd.to_datetime(t['date']) <= max_date]
    if sell_trades:
        sell_dates = [pd.to_datetime(t['date']) for t in sell_trades]
        sell_prices = [t['price'] for t in sell_trades]
        plt.scatter(sell_dates, sell_prices, marker='v', color='red', s=100, label='Sell')
    
    plt.title('BTC Price and Trades', fontsize=16)
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{filename_base}_price{filename_ext}")
    plt.close()
    
    # --- 图 2: 投资组合表现 ---
    plt.figure(figsize=(16, 6))
    plt.plot(plot_data['date'], plot_data['portfolio_value'], label='Portfolio Value', color='blue')
    plt.title('Strategy Performance', fontsize=16)
    plt.ylabel('Portfolio Value ($)')
    plt.grid(True)
    plt.savefig(f"{filename_base}_portfolio{filename_ext}")
    plt.close()

    # --- 图 3: 策略月度收益率 ---
    plt.figure(figsize=(16, 6))
    # 复制数据以避免SettingWithCopyWarning
    monthly_data = plot_data.copy()
    monthly_data.set_index('date', inplace=True)
    
    # 获取每个月的最后一个交易日的投资组合价值
    monthly_last_values = monthly_data['portfolio_value'].resample('M').last()

    # 获取每个月的期初价值 (即上个月的期末价值)
    monthly_start_values = monthly_last_values.shift(1)
    
    # 第一个月的期初价值是初始资本
    initial_capital = portfolio_values[0]
    monthly_start_values.iloc[0] = initial_capital
    
    # 计算月度收益率
    monthly_strategy_returns = (monthly_last_values / monthly_start_values) - 1
    monthly_strategy_returns = monthly_strategy_returns.fillna(0)
    
    monthly_returns_df = pd.DataFrame({
        'Strategy Returns': monthly_strategy_returns
    })
    
    plt.plot(monthly_returns_df.index, monthly_returns_df['Strategy Returns'], marker='o', label='Strategy Monthly Returns', color='green')
    plt.title('Strategy Monthly Returns', fontsize=16)
    plt.ylabel('Monthly Return Rate')
    plt.xlabel('Month')

    # 设置X轴的日期格式
    plt.gca().xaxis.set_major_locator(mdates.MonthLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.legend()
    # 在折线图上显示数值
    for i, row in monthly_returns_df.iterrows():
        plt.text(i, row['Strategy Returns'], f"{row['Strategy Returns']:.2%}", ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(f"{filename_base}_monthly_returns{filename_ext}")
    plt.close()

def save_results(results, trades, params, directory, prefix, test_start_date=None, test_end_date=None):
    """
    保存结果到文件
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        
    # 保存性能报告
    report_path = os.path.join(directory, f'{prefix}_performance_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"--- {prefix.replace('_', ' ').title()} Performance Report ---\n")
        if test_start_date and test_end_date:
            f.write(f"Test Period: {test_start_date} to {test_end_date}\n")
        f.write(f"Parameters: {json.dumps(params, indent=2)}\n\n")
        for key, value in results.items():
            if isinstance(value, float):
                f.write(f"{key.replace('_', ' ').title()}: {value:.2%}\n" if 'return' in key or 'drawdown' in key or 'win_rate' in key or 'profit' in key else f"{key.replace('_', ' ').title()}: {value:.3f}\n")
            else:
                f.write(f"{key.replace('_', ' ').title()}: {value}\n")
    
    # 保存交易记录
    trades_df = pd.DataFrame(trades)
    trades_path = os.path.join(directory, f'{prefix}_trade_records.csv')
    trades_df.to_csv(trades_path, index=False, encoding='utf-8-sig')

    print(f"结果已保存到目录: {directory}") 