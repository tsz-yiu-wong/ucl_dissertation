#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型回测脚本
根据config中指定的模型目录进行回测
"""

import os
import json
import glob
from datetime import datetime
import torch
import pandas as pd
import numpy as np
import random

from config import (
    TEST_DATA_START_DATE, TEST_DATA_END_DATE, MODEL_DIR, RESULT_DIR,
    BACKTEST_MODEL_DIR
)
from utils import (
    load_and_prepare_data, run_strategy_simulation, analyze_performance,
    plot_backtest_results, save_results
)
# 简化导入，只保留V1
from rl_v1 import DQNAgent, BTCTradingEnvironment

def set_seed(seed):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 确保每次返回的卷积算法是确定的
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def find_latest_model_dir(model_type_patterns):
    """找到最新的模型目录，支持多种模式"""
    all_dirs = []
    for pattern_str in model_type_patterns:
        pattern = os.path.join(MODEL_DIR, f'{pattern_str}_*')
        all_dirs.extend([d for d in glob.glob(pattern) if os.path.isdir(d)])
    
    if not all_dirs:
        return None
    return max(all_dirs, key=os.path.getmtime)

def run_simple_backtest(test_data, model_dir, overall_result_dir):
    """运行简单策略的回测"""
    params_file = os.path.join(model_dir, 'simple_best_params.json')
    if not os.path.exists(params_file):
        raise FileNotFoundError(f"未找到 {params_file}。")
    
    with open(params_file, 'r', encoding='utf-8') as f:
        config = json.load(f)
    param_sets = config['best_parameter_sets']
    
    print(f"成功加载 {len(param_sets)} 组简单策略参数。")

    for param_set in param_sets:
        rank = param_set['rank']
        params = param_set['parameters']
        
        print(f"\n--- 回测排名第 {rank} 的参数 ---")
        trades, p_values = run_strategy_simulation(test_data, params)
        if not trades:
            print("无交易记录。")
            continue
        
        performance = analyze_performance(p_values, trades)
        
        param_result_dir = os.path.join(overall_result_dir, f"simple_rank_{rank}")
        prefix = f"backtest_simple_rank_{rank}"
        save_results(performance, trades, params, param_result_dir, prefix,
                     test_start_date=TEST_DATA_START_DATE, 
                     test_end_date=TEST_DATA_END_DATE)
        
        plot_filename = os.path.join(param_result_dir, f"{prefix}_chart.png")
        plot_backtest_results(p_values, trades, test_data, f"Simple Strategy (Rank {rank})", plot_filename)
        print(f"回测结果已保存到: {param_result_dir}")

def run_rl_backtest(test_data, model_dir, overall_result_dir):
    """运行强化学习策略(V1)的回测"""
    
    model_filename = 'dqn_model.pth'
    config_filename = 'rl_model_config.json'
    
    model_path = os.path.join(model_dir, model_filename)
    config_path = os.path.join(model_dir, config_filename)
    
    if not os.path.exists(model_path) or not os.path.exists(config_path):
        raise FileNotFoundError(f"未找到RL模型或配置文件 ({model_filename}, {config_filename})。")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    AgentClass = DQNAgent
    EnvClass = BTCTradingEnvironment

    agent = AgentClass(state_size=config['network_architecture']['state_size'], 
                     action_size=config['network_architecture']['action_size'])
    agent.q_network.load_state_dict(torch.load(model_path, map_location=agent.device))
    agent.epsilon = 0.0
    
    print(f"成功加载训练好的DQN模型 (版本: v1)。")
    
    env = EnvClass(test_data, start_date=TEST_DATA_START_DATE)
    state = env.reset()
    
    trades = []
    
    # 定义不交易的日期范围
    no_trade_start = pd.to_datetime('2024-12-01').date()
    no_trade_end = pd.to_datetime('2025-03-31').date()
    
    while state is not None:
        current_step_index = env.current_step
        if current_step_index >= len(test_data):
            break
            
        current_date = test_data.iloc[current_step_index]['date']
        current_price = test_data.iloc[current_step_index]['close']

        # V1: 记录执行交易前的仓位和入场价格
        units_before = env.position > 0
        position_before = env.position
        entry_price_before = env.entry_price

        # 检查是否在不交易期间
        is_in_no_trade_period = no_trade_start <= current_date.date() <= no_trade_end
        
        if is_in_no_trade_period:
            action = 2  # 强制执行“持有”动作
        else:
            action = agent.act(state, training=False)

        state, _, done = env.step(action)
        
        # 记录交易后的状态
        units_after = env.position > 0
        
        # V1: 基于仓位状态变化判断交易
        if not units_before and units_after: # 买入
            trades.append({'date': current_date, 'action': 'BUY', 'price': current_price})
        elif units_before and not units_after: # 卖出
            if entry_price_before > 0 and position_before > 0:
                profit_rate = (current_price - entry_price_before) / entry_price_before
                profit = env.initial_capital * position_before * profit_rate
            else:
                profit = 0
            trades.append({'date': current_date, 'action': 'SELL', 'price': current_price, 'profit': profit})

        if done:
            break

    p_values = env.capital_history
    performance = analyze_performance(p_values, trades) 
    
    result_subdir_name = "rl_v1"
    rl_result_dir = os.path.join(overall_result_dir, result_subdir_name)
    prefix = f"backtest_{result_subdir_name}"
    
    save_results(performance, trades, config.get('parameters', {'model': 'DQN'}), 
                 rl_result_dir, prefix,
                 test_start_date=TEST_DATA_START_DATE,
                 test_end_date=TEST_DATA_END_DATE)
    
    plot_filename = os.path.join(rl_result_dir, f"{prefix}_chart.png")
    plot_backtest_results(p_values, trades, test_data, f"RL Strategy (v1) Performance", plot_filename)
    print(f"RL回测结果已保存到: {rl_result_dir}")

def main():
    """主回测函数"""
    # 设置随机种子以保证可复现性
    set_seed(42)
    
    print("====== 开始模型回测 ======")
    
    model_dir_to_test = BACKTEST_MODEL_DIR
    
    # 如果提供了相对路径，则基于当前脚本位置构建绝对路径
    if model_dir_to_test and not os.path.isabs(model_dir_to_test):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir_to_test = os.path.join(script_dir, model_dir_to_test)

    # 如果配置为空，则自动寻找最新的模型目录
    if not model_dir_to_test:
        print("未在config中指定模型目录，将自动寻找最新模型...")
        # 同时寻找 'simple' 和 'rl_v1'
        latest_model = find_latest_model_dir(['simple', 'rl_v1', 'rl'])
        model_dir_to_test = latest_model
    
    if not model_dir_to_test or not os.path.exists(model_dir_to_test):
        print(f"错误: 模型目录 '{model_dir_to_test}' 不存在。")
        print("请运行任一训练脚本 (optimize_parameters.py 或 reinforcement_learning.py) 或在config.py中正确设置BACKTEST_MODEL_DIR。")
        return
        
    print(f"将使用模型目录: {model_dir_to_test}")
    
    # 从目录名确定策略类型
    dir_basename = os.path.basename(model_dir_to_test)
    if 'rl' in dir_basename or 'rl_v1' in dir_basename:
        strategy_type = 'rl_v1'
    else:
        strategy_type = 'simple'
    print(f"检测到策略类型: {strategy_type}")
    
    # 为RL策略提前获取lookback_window
    lookback_window = 0
    if strategy_type == 'rl_v1':
        config_filename = 'rl_model_config.json'
        config_path = os.path.join(model_dir_to_test, config_filename)
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                lookback_window = config.get('parameters', {}).get('lookback_window', 30) # 默认为30
        else:
            print(f"警告: 找不到配置文件 {config_path}，将使用默认lookback_window=30")
            lookback_window = 30
    print(f"使用的Lookback Window: {lookback_window}")
    
    try:
        # 传递 lookback_window 以加载预热数据
        test_data = load_and_prepare_data(TEST_DATA_START_DATE, TEST_DATA_END_DATE, lookback_window=lookback_window)
    except ValueError as e:
        print(f"数据加载失败: {e}")
        return

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    overall_result_dir = os.path.join(RESULT_DIR, f"backtest_{os.path.basename(model_dir_to_test)}_{timestamp}")
    os.makedirs(overall_result_dir)
    print(f"所有结果将保存到: {overall_result_dir}")

    try:
        if strategy_type == 'simple':
            run_simple_backtest(test_data, model_dir_to_test, overall_result_dir)
        elif strategy_type == 'rl_v1':
            run_rl_backtest(test_data, model_dir_to_test, overall_result_dir)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    print(f"\n====== 回测完成 ======")

if __name__ == '__main__':
    main()
