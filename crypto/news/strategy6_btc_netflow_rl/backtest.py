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
# 动态导入, 兼容V1和V2
from rl_v1 import DQNAgent as DQNAgent_v1, BTCTradingEnvironment as BTCTradingEnvironment_v1
from rl_v2 import DQNAgent as DQNAgent_v2, BTCTradingEnvironment as BTCTradingEnvironment_v2
try:
    from rl_v3 import DQNAgent as DQNAgent_v3, BTCTradingEnvironment as BTCTradingEnvironment_v3
except ImportError:
    DQNAgent_v3, BTCTradingEnvironment_v3 = None, None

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

def analyze_performance_v2(portfolio_values, trades, initial_capital=10000):
    """
    V2专用性能分析函数，处理更详细的交易记录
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

    # V2特有分析：按动作类型分类
    action_stats = {}
    buy_trades_all = [t for t in trades if 'units_direction' in t and t['units_direction'] == 'BUY']
    sell_trades_all = [t for t in trades if 'units_direction' in t and t['units_direction'] == 'SELL']
    no_trade_actions = [t for t in trades if t['action'].endswith('_NO_TRADE')]
    
    # --- 重新计算已实现盈亏 (Realized PnL) ---
    realized_profits = []
    temp_buys = buy_trades_all.copy()
    
    for sell in sell_trades_all:
        sell_units = sell['units']
        sell_price = sell['price']
        
        # 寻找匹配的买入
        profit_for_this_sell = 0
        units_to_match = sell_units
        
        # 使用FIFO (先进先出) 原则匹配
        remaining_buys = []
        for buy in temp_buys:
            if units_to_match <= 0:
                remaining_buys.append(buy)
                continue

            buy_units = buy['units']
            buy_price = buy['price']
            
            matched_units = min(units_to_match, buy_units)
            profit_for_this_sell += (sell_price - buy_price) * matched_units
            
            # 更新剩余需要匹配的单位
            units_to_match -= matched_units
            
            # 如果当前买单还有剩余，放回待匹配列表
            if buy_units > matched_units:
                remaining_buy = buy.copy()
                remaining_buy['units'] = buy_units - matched_units
                remaining_buys.append(remaining_buy)

        realized_profits.append(profit_for_this_sell)
        temp_buys = remaining_buys

    # --- 基于重新计算的利润来更新指标 ---
    win_rate = len([p for p in realized_profits if p > 0]) / len(realized_profits) if realized_profits else 0
    avg_trade_profit = np.mean(realized_profits) if realized_profits else 0
    max_profit = max(realized_profits) if realized_profits else 0
    min_profit = min(realized_profits) if realized_profits else 0

    # 统计各种动作
    for trade in trades:
        action = trade['action']
        if action not in action_stats:
            action_stats[action] = 0
        action_stats[action] += 1
    
    # 交易频率分析
    total_actions = len(trades)
    successful_trades = len(buy_trades_all) + len(sell_trades_all)
    no_trade_count = len(no_trade_actions)
    trade_execution_rate = successful_trades / total_actions if total_actions > 0 else 0
    
    # 仓位变化分析
    if trades:
        final_position_pct = trades[-1].get('actual_position', 0) if 'actual_position' in trades[-1] else 0
    else:
        final_position_pct = 0
        
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'avg_trade_profit': avg_trade_profit,
        'max_profit': max_profit,
        'min_profit': min_profit,
        'num_trades': len(trades),
        'successful_trades': successful_trades,
        'no_trade_actions': no_trade_count,
        'trade_execution_rate': trade_execution_rate,
        'final_value': final_value,
        'final_position_pct': final_position_pct,
        'action_breakdown': action_stats,
        'num_buy_trades': len(buy_trades_all),
        'num_sell_trades': len(sell_trades_all)
    }

def save_results_v2(results, trades, params, directory, prefix, model_dir=None, test_start_date=None, test_end_date=None):
    """
    V2专用结果保存函数，处理更详细的交易记录和性能指标
    """
    import json
    import pandas as pd
    
    if not os.path.exists(directory):
        os.makedirs(directory)
        
    # 保存增强的性能报告
    report_path = os.path.join(directory, f'{prefix}_performance_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"--- {prefix.replace('_', ' ').title()} Performance Report (V2) ---\n")
        if model_dir:
            f.write(f"Model Directory: {model_dir}\n")
        if test_start_date and test_end_date:
            f.write(f"Test Period: {test_start_date} to {test_end_date}\n")
        f.write(f"Parameters: {json.dumps(params, indent=2)}\n\n")
        
        # 基础性能指标
        f.write("=== BASIC PERFORMANCE METRICS ===\n")
        basic_metrics = ['total_return', 'annualized_return', 'sharpe_ratio', 'max_drawdown', 
                        'win_rate', 'final_value', 'final_position_pct']
        for key in basic_metrics:
            if key in results:
                value = results[key]
                if isinstance(value, float):
                    if 'return' in key or 'drawdown' in key or 'win_rate' in key or 'pct' in key:
                        f.write(f"{key.replace('_', ' ').title()}: {value:.2%}\n")
                    else:
                        f.write(f"{key.replace('_', ' ').title()}: {value:.2f}\n")
                else:
                    f.write(f"{key.replace('_', ' ').title()}: {value}\n")
        
        # 交易统计
        f.write(f"\n=== TRADING STATISTICS ===\n")
        trading_metrics = ['num_trades', 'successful_trades', 'no_trade_actions', 'trade_execution_rate',
                          'num_buy_trades', 'num_sell_trades', 'avg_trade_profit', 'max_profit', 'min_profit']
        for key in trading_metrics:
            if key in results:
                value = results[key]
                if isinstance(value, float):
                    if 'rate' in key:
                        f.write(f"{key.replace('_', ' ').title()}: {value:.2%}\n")
                    elif 'profit' in key:
                        f.write(f"{key.replace('_', ' ').title()}: {value:.4f}\n")
                    else:
                        f.write(f"{key.replace('_', ' ').title()}: {value:.2f}\n")
                else:
                    f.write(f"{key.replace('_', ' ').title()}: {value}\n")
        
        # 动作分解
        f.write(f"\n=== ACTION BREAKDOWN ===\n")
        if 'action_breakdown' in results:
            for action, count in sorted(results['action_breakdown'].items()):
                f.write(f"{action}: {count} times\n")
    
    # 保存详细的交易记录
    trades_df = pd.DataFrame(trades)
    trades_path = os.path.join(directory, f'{prefix}_trade_records.csv')
    trades_df.to_csv(trades_path, index=False, encoding='utf-8-sig')
    
    # 保存动作统计摘要
    if 'action_breakdown' in results:
        action_summary_path = os.path.join(directory, f'{prefix}_action_summary.json')
        with open(action_summary_path, 'w', encoding='utf-8') as f:
            json.dump(results['action_breakdown'], f, indent=2)

    print(f"V2结果已保存到目录: {directory}")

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

def run_rl_backtest(test_data, model_dir, overall_result_dir, strategy_type='rl_v1'):
    """运行强化学习策略的回测，兼容v1和v2"""
    
    is_v2 = (strategy_type == 'rl_v2')
    is_v3 = (strategy_type == 'rl_v3')
    
    if is_v3:
        model_filename = 'dqn_model_v3.pth'
        config_filename = 'rl_model_config_v3.json'
    elif is_v2:
        model_filename = 'dqn_model_v2.pth'
        config_filename = 'rl_model_config_v2.json'
    else:
        model_filename = 'dqn_model.pth'
        config_filename = 'rl_model_config.json'
    
    model_path = os.path.join(model_dir, model_filename)
    config_path = os.path.join(model_dir, config_filename)
    
    if not os.path.exists(model_path) or not os.path.exists(config_path):
        raise FileNotFoundError(f"未找到RL模型或配置文件 ({model_filename}, {config_filename})。")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 根据版本选择Agent和环境
    if is_v3:
        AgentClass = DQNAgent_v3
        EnvClass = BTCTradingEnvironment_v3
        if not AgentClass:
            raise ImportError("无法加载V3模块，请确保 rl_v3.py 存在。")
    elif is_v2:
        AgentClass = DQNAgent_v2
        EnvClass = BTCTradingEnvironment_v2
    else:
        AgentClass = DQNAgent_v1
        EnvClass = BTCTradingEnvironment_v1

    agent = AgentClass(state_size=config['network_architecture']['state_size'], 
                     action_size=config['network_architecture']['action_size'])
    agent.q_network.load_state_dict(torch.load(model_path, map_location=agent.device))
    agent.epsilon = 0.0
    
    print(f"成功加载训练好的DQN模型 (版本: {'v3' if is_v3 else ('v2' if is_v2 else 'v1')})。")
    
    # 修正：传递 test_data 的原始开始日期，让环境知道从哪天开始回测
    env = EnvClass(test_data, start_date=TEST_DATA_START_DATE)
    state = env.reset()
    
    trades = []
    
    while state is not None:
        current_step_index = env.current_step
        if current_step_index >= len(test_data):
            break
            
        current_date = test_data.iloc[current_step_index]['date']
        current_price = test_data.iloc[current_step_index]['close']

        # 记录交易前的状态
        cash_before, units_before = (env.cash, env.btc_units) if (is_v2 or is_v3) else (env.capital, env.position > 0)
        
        # V1特殊处理：记录执行交易前的仓位和入场价格
        if not (is_v2 or is_v3):
            position_before = env.position
            entry_price_before = env.entry_price

        action = agent.act(state, training=False)
        state, _, done = env.step(action)
        
        # 记录交易后的状态
        cash_after, units_after = (env.cash, env.btc_units) if (is_v2 or is_v3) else (env.capital, env.position > 0)
        
        # V2/V3: 详细记录目标净头寸动作和交易信息
        if is_v2 or is_v3:
            # 获取目标净头寸
            if is_v3:
                action_delta = env.ACTION_MAP.get(action, 0.0)
                action_name = f"DELTA_{action_delta:+.2f}"
            else: # is_v2
                target_position = env.ACTION_MAP.get(action, 0.0)
            
            units_changed = units_after - units_before
            cash_changed = cash_after - cash_before
            
            current_position_pct = (units_after * current_price) / env.portfolio_value if env.portfolio_value > 0 else 0
            
            # 创建动作名称 for V2
            if is_v2:
                if target_position == -1.0:
                    action_name = "TARGET_SHORT_100%"
                elif target_position == -0.5:
                    action_name = "TARGET_SHORT_50%"
                elif target_position == 0.0:
                    action_name = "TARGET_NEUTRAL"
                elif target_position == 0.5:
                    action_name = "TARGET_LONG_50%"
                elif target_position == 1.0:
                    action_name = "TARGET_LONG_100%"
                else:
                    action_name = f"TARGET_{target_position:.1f}"
            
            # 记录交易（如果有实际的仓位变化）
            if abs(units_changed) > 1e-7:
                if units_changed > 0:
                    trade_type = "BUY"
                else:
                    trade_type = "SELL"
                
                profit = 0
                if units_changed < 0 and env.avg_entry_price > 0:  # 卖出交易
                    profit = (current_price - env.avg_entry_price) * abs(units_changed)
                
                trade_record = {
                    'date': current_date,
                    'action': f"{action_name}_{trade_type}",
                    'actual_position': current_position_pct,
                    'price': current_price,
                    'units': abs(units_changed),
                    'units_direction': 'BUY' if units_changed > 0 else 'SELL',
                    'cash_change': cash_changed,
                    'profit': profit,
                    'portfolio_value': env.portfolio_value
                }
                if is_v3:
                    trade_record['action_delta'] = action_delta
                else: # v2
                    trade_record['target_position'] = target_position
                trades.append(trade_record)

            # 记录无交易的动作决策（用于分析策略行为）
            elif not is_v3 and action != 2:  # v2 specific no-trade logging
                trades.append({
                    'date': current_date,
                    'action': f"{action_name}_NO_TRADE",
                    'target_position': target_position,
                    'actual_position': current_position_pct,
                    'price': current_price,
                    'reason': 'Insufficient funds or minimal trade size',
                    'portfolio_value': env.portfolio_value
                })
            elif is_v3 and action_delta == 0.0: # v3 specific no-trade logging
                 trades.append({
                    'date': current_date,
                    'action': f"{action_name}_NO_TRADE",
                    'action_delta': action_delta,
                    'actual_position': current_position_pct,
                    'price': current_price,
                    'portfolio_value': env.portfolio_value
                })

        # V1: 基于仓位状态变化判断交易
        else:
            if not units_before and units_after: # 买入
                trades.append({'date': current_date, 'action': 'BUY', 'price': current_price})
            elif units_before and not units_after: # 卖出
                # 修正: 使用交易前记录的entry_price和position计算正确的利润
                if entry_price_before > 0 and position_before > 0:
                    # 计算基于初始资本的利润金额
                    profit_rate = (current_price - entry_price_before) / entry_price_before
                    profit = env.initial_capital * position_before * profit_rate
                else:
                    profit = 0
                trades.append({'date': current_date, 'action': 'SELL', 'price': current_price, 'profit': profit})

        if done:
            break

    # 兼容v1,v2,v3的p_values和分析
    p_values = env.portfolio_value_history if (is_v2 or is_v3) else env.capital_history
    if is_v2 or is_v3:
        performance = analyze_performance_v2(p_values, trades)
    else:
        performance = analyze_performance(p_values, trades) 
    
    if is_v3:
        result_subdir_name = "rl_v3"
    elif is_v2:
        result_subdir_name = "rl_v2"
    else:
        result_subdir_name = "rl_v1"

    rl_result_dir = os.path.join(overall_result_dir, result_subdir_name)
    prefix = f"backtest_{result_subdir_name}"
    
    if is_v2 or is_v3:
        save_results_v2(performance, trades, config.get('parameters', {'model': 'DQN'}), 
                        rl_result_dir, prefix,
                        model_dir=model_dir,
                        test_start_date=TEST_DATA_START_DATE,
                        test_end_date=TEST_DATA_END_DATE)
    else:
        save_results(performance, trades, config.get('parameters', {'model': 'DQN'}), 
                     rl_result_dir, prefix,
                     test_start_date=TEST_DATA_START_DATE,
                     test_end_date=TEST_DATA_END_DATE)
    
    plot_filename = os.path.join(rl_result_dir, f"{prefix}_chart.png")
    plot_backtest_results(p_values, trades, test_data, f"RL Strategy ({strategy_type}) Performance", plot_filename)
    print(f"RL回测结果已保存到: {rl_result_dir}")

def main():
    """主回测函数"""
    # 设置随机种子以保证可复现性
    set_seed(42)
    
    print("====== 开始模型回测 ======")
    
    model_dir_to_test = BACKTEST_MODEL_DIR
    
    # 修正路径问题：如果提供了相对路径，则基于当前脚本位置构建绝对路径
    if model_dir_to_test and not os.path.isabs(model_dir_to_test):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir_to_test = os.path.join(script_dir, model_dir_to_test)

    # 如果配置为空，则自动寻找最新的模型目录
    if not model_dir_to_test:
        print("未在config中指定模型目录，将自动寻找最新模型...")
        # 同时寻找 'simple', 'rl', 'rl_v2'
        latest_model = find_latest_model_dir(['simple', 'rl_v1', 'rl_v2', 'rl_v3'])
        model_dir_to_test = latest_model
    
    if not model_dir_to_test or not os.path.exists(model_dir_to_test):
        print(f"错误: 模型目录 '{model_dir_to_test}' 不存在。")
        print("请运行任一训练脚本 (optimize_parameters.py 或 reinforcement_learning.py/reinforcement_learning_v2.py) 或在config.py中正确设置BACKTEST_MODEL_DIR。")
        return
        
    print(f"将使用模型目录: {model_dir_to_test}")
    
    # 从目录名或配置文件中确定策略类型
    dir_basename = os.path.basename(model_dir_to_test)
    if 'rl_v3' in dir_basename:
        strategy_type = 'rl_v3'
    elif 'rl_v2' in dir_basename:
        strategy_type = 'rl_v2'
    elif 'rl' in dir_basename or 'rl_v1' in dir_basename:
        strategy_type = 'rl_v1'
    else:
        strategy_type = 'simple'
    print(f"检测到策略类型: {strategy_type}")
    
    # 新增：为RL策略提前获取lookback_window
    lookback_window = 0
    if strategy_type in ['rl_v1', 'rl_v2', 'rl_v3']:
        if 'rl_v3' in strategy_type:
            config_filename = 'rl_model_config_v3.json'
        elif 'rl_v2' in strategy_type:
            config_filename = 'rl_model_config_v2.json'
        else:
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
        # 修正：传递 lookback_window 以加载预热数据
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
        elif strategy_type in ['rl_v1', 'rl_v2', 'rl_v3']:
            run_rl_backtest(test_data, model_dir_to_test, overall_result_dir, strategy_type)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    print(f"\n====== 回测完成 ======")

if __name__ == '__main__':
    main()
