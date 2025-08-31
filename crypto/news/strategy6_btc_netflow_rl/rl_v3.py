#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
强化学习(RL)模型模块 V3 - 增量调整版
"""

import os
import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import json
from datetime import datetime
from utils import load_and_prepare_data
from config import TRAIN_DATA_START_DATE, TRAIN_DATA_END_DATE, MODEL_DIR

class BTCTradingEnvironment:
    """基于BTC ETF净流量的强化学习交易环境V3 - 增量调整版"""
    
    # 7个动作：增量调整仓位
    ACTION_MAP = {
        0: -0.5,   # 减少 50%
        1: -0.25,  # 减少 25%
        2: -0.1,   # 减少 10%
        3: 0.0,    # 保持不变
        4: 0.1,    # 增加 10%
        5: 0.25,   # 增加 25%
        6: 0.5     # 增加 50%
    }

    def __init__(self, data, initial_capital=10000, lookback_window=30):
        self.data = data
        self.initial_capital = initial_capital
        self.lookback_window = lookback_window
        
        # RL环境的交易参数
        self.transaction_cost = 0.001  # 0.1% 交易费用
        self.stop_loss_pct = 0.05      # 5% 止损
        self.take_profit_pct = 0.10    # 10% 止盈
        
        self.reset()
        
    def reset(self):
        """重置环境状态"""
        self.current_step = self.lookback_window
        self.portfolio_value = self.initial_capital
        self.cash = self.initial_capital
        self.btc_units = 0.0
        self.avg_entry_price = 0.0
        self.portfolio_value_history = [self.initial_capital] * self.lookback_window
        self.peak_portfolio_value = self.initial_capital
        self.trade_count = 0  # 交易次数统计
        self.last_action = 3  # 上次动作, 初始为不变
        return self._get_state()
    
    def _get_state(self):
        """获取当前环境的状态"""
        if self.current_step >= len(self.data):
            return None

        # 提取历史数据
        frame = self.data.iloc[self.current_step - self.lookback_window : self.current_step]
        
        # 价格特征
        current_price = frame.iloc[-1]['close']
        price_history = frame['close'].values
        price_returns = np.diff(price_history) / price_history[:-1]
        
        # 净流量特征
        net_flow_vel = frame.iloc[-1]['net_flow_1d_vel']
        net_flow_acc = frame.iloc[-1]['net_flow_1d_acc']

        # 更新当前投资组合价值
        self.portfolio_value = self.cash + self.btc_units * current_price
        position_pct = (self.btc_units * current_price) / self.portfolio_value if self.portfolio_value > 0 else 0
        
        # 构建扩展状态向量
        state = np.array([
            position_pct,  # 当前仓位百分比
            (current_price - self.avg_entry_price) / self.avg_entry_price if self.btc_units > 0 else 0, # 未实现收益率
            np.std(price_returns) if len(price_returns) > 1 else 0,  # 波动率
            (current_price - np.mean(price_history)) / (np.std(price_history) if np.std(price_history) > 0 else 1), # 价格偏离度
            np.tanh(net_flow_vel / 1000.0), # 归一化净流量速度
            np.tanh(net_flow_acc / 1000.0), # 归一化净流量加速度
            self.cash / self.portfolio_value if self.portfolio_value > 0 else 1.0, # 现金比例
            self.last_action / 6.0  # 上次动作（归一化到0-1 for 7 actions）
        ], dtype=np.float32)
        
        return state
    
    def step(self, action):
        """在环境中执行一个动作"""
        current_price = self.data.iloc[self.current_step]['close']
        
        # 执行交易并获取奖励组件
        trade_reward, position_change = self._execute_trade(action, current_price)
        
        # 更新投资组合价值
        self.portfolio_value = self.cash + self.btc_units * current_price
        self.portfolio_value_history.append(self.portfolio_value)
        self.peak_portfolio_value = max(self.peak_portfolio_value, self.portfolio_value)
        
        # 计算综合奖励
        reward = self._calculate_comprehensive_reward(trade_reward, action, position_change)
        
        # 更新状态
        self.last_action = action
        self.current_step += 1
        done = (self.current_step >= len(self.data)) or (self.portfolio_value <= self.initial_capital * 0.5)
        next_state = self._get_state()
        
        return next_state, reward, done
        
    def _execute_trade(self, action, current_price):
        """执行具体交易动作 - 增量调整模式"""
        delta = self.ACTION_MAP[action]
        realized_pnl = 0.0

        # 检查止损止盈（仅在有多头持仓时）
        if self.btc_units > 0:
            price_change = (current_price - self.avg_entry_price) / self.avg_entry_price
            if self.avg_entry_price > 0 and (price_change <= -self.stop_loss_pct or price_change >= self.take_profit_pct):
                proceeds = self.btc_units * current_price * (1 - self.transaction_cost)
                self.cash += proceeds
                realized_pnl = (current_price - self.avg_entry_price) * self.btc_units / self.initial_capital
                self.btc_units = 0
                self.avg_entry_price = 0
                self.trade_count += 1
                return realized_pnl, 0.0

        # 计算当前投资组合价值和仓位
        current_portfolio_value = self.cash + self.btc_units * current_price
        current_btc_value = self.btc_units * current_price
        current_position = current_btc_value / current_portfolio_value if current_portfolio_value > 0 else 0

        # 计算目标仓位（增量调整并进行边界检查）
        target_position = np.clip(current_position + delta, 0, 1)

        # 计算目标BTC价值
        target_btc_value = current_portfolio_value * target_position
        trade_value = target_btc_value - current_btc_value
        
        # 如果交易量太小，则不执行
        if abs(trade_value) < 10:  # 最小交易金额
            return 0.0, 0.0
        
        position_change = 0.0
        
        if trade_value > 0:  # 需要买入
            btc_to_buy = trade_value / (current_price * (1 + self.transaction_cost))
            cost = btc_to_buy * current_price * (1 + self.transaction_cost)
            
            if self.cash >= cost:
                self.cash -= cost
                old_units = self.btc_units
                self.btc_units += btc_to_buy
                position_change = btc_to_buy
                
                # 更新平均成本
                if old_units > 0:
                    self.avg_entry_price = (self.avg_entry_price * old_units + current_price * btc_to_buy) / self.btc_units
                else:
                    self.avg_entry_price = current_price
                
                self.trade_count += 1
                # 买入成本
                realized_pnl = -cost * self.transaction_cost / self.initial_capital
                
        elif trade_value < 0:  # 需要卖出
            btc_to_sell = min(abs(trade_value) / current_price, self.btc_units)
            
            if btc_to_sell > 1e-6:
                proceeds = btc_to_sell * current_price * (1 - self.transaction_cost)
                self.cash += proceeds
                realized_pnl = (current_price - self.avg_entry_price) * btc_to_sell / self.initial_capital if self.avg_entry_price > 0 else 0
                self.btc_units -= btc_to_sell
                position_change = -btc_to_sell
                self.trade_count += 1
                
                # 如果全部卖出，重置平均价格
                if self.btc_units < 1e-6:
                    self.btc_units = 0.0
                    self.avg_entry_price = 0.0
                    
        return realized_pnl, position_change

    def _calculate_comprehensive_reward(self, trade_reward, action, position_change):
        """计算综合奖励(简化版)"""
        reward = trade_reward
        
        # 1. 风险调整奖励
        sharpe_reward = self._calculate_sharpe_reward()
        drawdown_penalty = self._calculate_drawdown_penalty()
        
        # 2. 交易频率惩罚
        frequency_penalty = self._calculate_frequency_penalty(action)
        
        total_reward = (
            reward +                    # 基础交易收益
            sharpe_reward * 0.01 +      # 夏普比率奖励
            - drawdown_penalty * 0.02 - # 回撤惩罚
            frequency_penalty * 0.001   # 频率惩罚
        )
        
        return total_reward

    def _calculate_sharpe_reward(self):
        """计算夏普比率奖励"""
        if len(self.portfolio_value_history) > 20:
            recent_returns = np.diff(self.portfolio_value_history[-20:]) / self.portfolio_value_history[-20:-1]
            if np.std(recent_returns) > 1e-8:
                sharpe_ratio = np.mean(recent_returns) / np.std(recent_returns)
                return np.tanh(sharpe_ratio)  # 使用tanh限制范围
        return 0

    def _calculate_drawdown_penalty(self):
        """计算回撤惩罚"""
        drawdown = (self.peak_portfolio_value - self.portfolio_value) / self.peak_portfolio_value
        return drawdown ** 2  # 平方惩罚，对大回撤更严厉

    def _calculate_frequency_penalty(self, action):
        """交易频率惩罚"""
        if action == 3:  # 不变仓位动作（action=3对应0.0增量）
            return 0
        return self.trade_count / 100.0  # 随着交易次数增加，惩罚增大

class DQNNetwork(nn.Module):
    """深度Q网络 - 增量调整版"""
    def __init__(self, input_size, output_size=7, hidden_size=128):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        return self.fc4(x)

class DQNAgent:
    """DQN智能体 - 增量调整版"""
    def __init__(self, state_size, action_size=7, batch_size=64, gamma=0.99, lr=1e-4):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=10000)
        self.batch_size = batch_size
        self.gamma = gamma
        
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.q_network = DQNNetwork(state_size, action_size).to(self.device)
        self.target_network = DQNNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.AdamW(self.q_network.parameters(), lr=lr, weight_decay=1e-5)
        self.update_target_network()
        
    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())
        
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        
    def act(self, state, training=True):
        if training and random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state)
        return q_values.max(1)[1].item()
        
    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        
        non_final_next_states = torch.FloatTensor([s for s in next_states if s is not None]).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions)
        
        next_q_values = torch.zeros(self.batch_size, 1, device=self.device)
        non_final_mask = torch.tensor([s is not None for s in next_states], device=self.device)
        
        if any(non_final_mask):
             next_q_values[non_final_mask] = self.target_network(non_final_next_states).max(1)[0].unsqueeze(1).detach()
        
        dones_mask = torch.BoolTensor(dones).unsqueeze(1).to(self.device)
        target_q_values = rewards + (self.gamma * next_q_values * ~dones_mask)
        
        loss = F.smooth_l1_loss(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return loss.item()

def train_rl_agent(train_data, num_episodes=100):
    env = BTCTradingEnvironment(train_data)
    initial_state = env.reset()
    if initial_state is None:
        raise ValueError("无法从环境中获取初始状态。")
    agent = DQNAgent(
        state_size=initial_state.shape[0], 
        action_size=len(env.ACTION_MAP),
        lr=5e-5  # 学习率从 1e-4 降低
    )
    
    episode_rewards = []
    print(f"开始使用 {agent.device} 进行训练...")
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        while True:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            if next_state is not None:
                agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break
        loss = agent.replay()
        episode_rewards.append(total_reward)
        if episode % 10 == 0:
            agent.update_target_network()
            avg_reward = np.mean(episode_rewards[-10:])
            final_capital = env.portfolio_value
            trade_count = env.trade_count
            print(f"Episode {episode}/{num_episodes}, Reward: {total_reward:.3f}, Avg: {avg_reward:.3f}, Portfolio: ${final_capital:,.0f}, Trades: {trade_count}, ε: {agent.epsilon:.3f}")
    return agent, env

def save_rl_model(agent, env, model_dir):
    """保存训练好的RL模型和配置"""
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    model_path = os.path.join(model_dir, 'dqn_model_v3.pth')
    torch.save(agent.q_network.state_dict(), model_path)
    config_path = os.path.join(model_dir, 'rl_model_config_v3.json')
    config = {
        'strategy_type': 'rl_v3',
        'training_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train_period_start': TRAIN_DATA_START_DATE,
        'train_period_end': TRAIN_DATA_END_DATE,
        'parameters': {
            'initial_capital': env.initial_capital,
            'lookback_window': env.lookback_window,
            'transaction_cost': env.transaction_cost,
            'stop_loss_pct': env.stop_loss_pct,
            'take_profit_pct': env.take_profit_pct,
            'gamma': agent.gamma,
            'learning_rate': agent.optimizer.param_groups[0]['lr'],
            'batch_size': agent.batch_size,
            'epsilon_decay': agent.epsilon_decay,
            'action_map': {str(k): v for k, v in env.ACTION_MAP.items()}
        },
        'network_architecture': {
            'state_size': agent.state_size,
            'action_size': agent.action_size,
            'hidden_size': agent.q_network.fc1.out_features
        }
    }
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4)
    print(f"RL 模型(v3-增量调整版)已保存到: {model_path}")
    print(f"RL 模型(v3-增量调整版)配置已保存到: {config_path}")

def main():
    """主函数，独立运行此脚本时执行"""
    print("====== 开始强化学习模型(v3-增量调整版)训练 ======")
    try:
        train_data = load_and_prepare_data(TRAIN_DATA_START_DATE, TRAIN_DATA_END_DATE)
    except ValueError as e:
        print(f"数据加载失败: {e}")
        return
    
    trained_agent, trained_env = train_rl_agent(train_data, num_episodes=500)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    specific_model_dir = os.path.join(MODEL_DIR, f"rl_v3_{timestamp}")
    save_rl_model(trained_agent, trained_env, specific_model_dir)
    print(f"\n模型已保存到: {specific_model_dir}")
    print("====== RL(v3-增量调整版)训练完成 ======")

if __name__ == '__main__':
    main() 