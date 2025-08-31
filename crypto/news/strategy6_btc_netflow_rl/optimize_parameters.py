#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简单策略的参数优化脚本 (独立运行)
"""
import os
import json
import itertools
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

from config import (
    RANDOM_SEED, OPTIMIZATION_SAMPLES, MAX_WORKERS, MODEL_DIR,
    TRAIN_DATA_START_DATE, TRAIN_DATA_END_DATE, TOP_N_PARAMS_TO_TEST
)
from utils import run_strategy_simulation, analyze_performance, load_and_prepare_data

def _test_single_param_set(args):
    """
    测试单个参数组合 (用于并行处理)
    """
    train_data, params = args
    try:
        trades, portfolio_values = run_strategy_simulation(train_data, params)
        performance = analyze_performance(portfolio_values, trades)
        return {'params': params, 'performance': performance}
    except Exception:
        # 在实际运行中，可以根据需要记录错误
        # print(f"参数 {params} 测试出错: {e}")
        return None

def run_optimization(train_data):
    """
    在训练数据上运行参数优化
    """
    print(f"开始优化，将测试 {OPTIMIZATION_SAMPLES} 个参数组合...")

    # 定义参数搜索空间
    param_grid = {
        'vel_buy_threshold': [50, 75, 100, 125, 150, 200],
        'vel_sell_threshold': [-75, -50, -25, 0],
        'acc_buy_threshold': [25, 50, 75, 100],
        'acc_sell_threshold': [-50, -30, -10, 0],
        'stop_loss_pct': [0.03, 0.05, 0.07, 0.10],
        'take_profit_pct': [0.08, 0.10, 0.12, 0.15],
        'position_size': [0.6, 0.8, 1.0],
        'min_hold_days': [1, 2, 3],
        'trend_filter': [False, True]
    }

    # 生成所有参数组合
    all_combinations = list(itertools.product(*param_grid.values()))
    keys = list(param_grid.keys())
    
    # 随机采样以控制计算量
    np.random.seed(RANDOM_SEED)
    num_to_sample = min(OPTIMIZATION_SAMPLES, len(all_combinations))
    sampled_indices = np.random.choice(len(all_combinations), num_to_sample, replace=False)
    
    tasks = []
    for idx in sampled_indices:
        params = dict(zip(keys, all_combinations[idx]))
        tasks.append((train_data, params))

    # 使用并行处理运行回测
    all_results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 使用 list(...) 来确保所有任务都完成
        results = list(executor.map(_test_single_param_set, tasks))
    
    # 过滤掉执行出错的结果
    valid_results = [res for res in results if res is not None]
    
    print(f"优化完成，共获得 {len(valid_results)} 个有效结果。")
    
    # 根据年化收益率对结果进行排序
    valid_results.sort(key=lambda x: x['performance']['annualized_return'], reverse=True)
    
    return valid_results

def save_best_params(best_results, model_dir):
    """保存最佳参数到指定的模型目录"""
    data_to_save = {
        'strategy_type': 'simple',
        'optimization_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train_period_start': TRAIN_DATA_START_DATE,
        'train_period_end': TRAIN_DATA_END_DATE,
        'top_n_params': TOP_N_PARAMS_TO_TEST,
        'best_parameter_sets': []
    }
    for i, result in enumerate(best_results[:TOP_N_PARAMS_TO_TEST]):
        param_set = {'rank': i + 1, 'parameters': result['params'], 'performance': result['performance']}
        data_to_save['best_parameter_sets'].append(param_set)
    
    file_path = os.path.join(model_dir, 'simple_best_params.json')
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data_to_save, f, indent=4)
    print(f"Top {TOP_N_PARAMS_TO_TEST} 参数已保存到: {file_path}")

def main():
    """主函数，独立运行此脚本时执行"""
    print("====== 开始简单策略参数优化 ======")
    
    try:
        train_data = load_and_prepare_data(TRAIN_DATA_START_DATE, TRAIN_DATA_END_DATE)
    except ValueError as e:
        print(f"数据加载失败: {e}")
        return

    optimization_results = run_optimization(train_data)
    
    if not optimization_results:
        print("优化失败，没有找到有效的参数组合。")
        return

    print("\n------ Top 10 优化结果 ------")
    for i, result in enumerate(optimization_results[:10]):
        perf = result['performance']
        print(f"排名 {i+1}: 年化收益率 {perf['annualized_return']:.2%}, 夏普比率 {perf['sharpe_ratio']:.3f}")
    
    # 创建带时间戳的模型目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    specific_model_dir = os.path.join(MODEL_DIR, f"simple_{timestamp}")
    os.makedirs(specific_model_dir, exist_ok=True)
    
    save_best_params(optimization_results, specific_model_dir)
    print(f"\n模型已保存到: {specific_model_dir}")
    print("====== 优化完成 ======")

if __name__ == '__main__':
    main()
