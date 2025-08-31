#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
强化学习(RL)模型模块
包含交易环境、DQN网络、DQN智能体以及训练循环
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
import torch
from utils import load_and_prepare_data
from config import TRAIN_DATA_START_DATE, TRAIN_DATA_END_DATE, MODEL_DIR
import pandas as pd

class BTCTradingEnvironment:
    """基于BTC ETF净流量的强化学习交易环境"""
    
    def __init__(self, data, initial_capital=10000, lookback_window=30, start_date=None):
        self.data = data.reset_index(drop=True)
        self.initial_capital = initial_capital
        self.lookback_window = lookback_window
        
        # 修正：仅在提供了 start_date 时才设置它，否则为 None
        self.start_date = pd.to_datetime(start_date) if start_date else None
        
        # RL环境的交易参数，可作为超参数调整
        self.transaction_cost = 0.001  # 0.1% 交易费用
        self.stop_loss_pct = 0.05      # 5% 止损
        self.take_profit_pct = 0.10    # 10% 止盈
        
        self.reset()
        
    def reset(self):
        """重置环境状态"""
        # 修正：根据是否存在 start_date 来决定起始点
        if self.start_date:
            # 回测模式：找到 start_date 在数据中的索引位置
            start_indices = self.data.index[self.data['date'] >= self.start_date]
            if not start_indices.any():
                raise ValueError(f"指定的开始日期 {self.start_date} 在数据中不存在。")
            
            self.start_step = start_indices[0]
            
            # 确保开始点之前有足够的 lookback 数据
            if self.start_step < self.lookback_window:
                raise ValueError(f"数据不足以满足 lookback_window={self.lookback_window}。需要更多早于 {self.start_date} 的数据。")
                
            self.current_step = self.start_step
        else:
            # 训练模式：从 lookback_window 之后开始
            self.current_step = self.lookback_window
            
        self.capital = self.initial_capital
        self.position = 0.0  # 当前持仓比例 (0到1)
        self.entry_price = 0.0
        self.peak_capital = self.initial_capital
        self.capital_history = [self.initial_capital]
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
        
        # 构建状态向量
        state = np.array([
            self.position,  # 当前仓位
            (current_price - self.entry_price) / self.entry_price if self.position > 0 else 0, # 未实现收益
            np.std(price_returns) if len(price_returns) > 1 else 0,  # 波动率
            (current_price - np.mean(price_history)) / (np.std(price_history) if np.std(price_history) > 0 else 1), # 价格与均线的偏离
            np.tanh(net_flow_vel / 1000.0), # 归一化净流量速度
            np.tanh(net_flow_acc / 1000.0)  # 归一化净流量加速度
        ], dtype=np.float32)
        
        return state
    
    def step(self, action):
        """
        在环境中执行一个动作
        action: 0 (持有), 1 (买入/加仓), 2 (卖出/平仓)
        """
        current_price = self.data.iloc[self.current_step]['close']
        
        # 执行交易并计算当期收益
        reward = self._execute_trade(action, current_price)
        
        # 更新每日投资组合价值
        portfolio_value = self.capital * (1 + self.position * ((current_price / self.entry_price) - 1)) if self.position > 0 else self.capital
        self.capital_history.append(portfolio_value)
        self.peak_capital = max(self.peak_capital, portfolio_value)
        
        # 奖励塑形: 包含夏普比率和回撤惩罚
        sharpe_reward = self._calculate_sharpe_reward()
        drawdown_penalty = self._calculate_drawdown_penalty()
        reward += sharpe_reward - drawdown_penalty
        
        # 进入下一步
        self.current_step += 1
        done = (self.current_step >= len(self.data)) or (portfolio_value <= self.initial_capital * 0.5)
        next_state = self._get_state()
        
        return next_state, reward, done
        
    def _execute_trade(self, action, current_price):
        """执行具体交易动作并计算核心收益"""
        base_reward = 0
        
        # 检查止损止盈
        if self.position > 0:
            price_change = (current_price - self.entry_price) / self.entry_price
            if price_change <= -self.stop_loss_pct or price_change >= self.take_profit_pct:
                profit = self.position * price_change
                self.capital *= (1 + profit) * (1 - self.transaction_cost)
                self.position = 0
                self.entry_price = 0
                return profit - self.transaction_cost # 返回已实现的回报

        # 根据action执行交易
        if action == 1 and self.position == 0:  # 买入
            self.position = 1.0
            self.entry_price = current_price
            self.capital *= (1 - self.transaction_cost)
            base_reward = -self.transaction_cost
        elif action == 2 and self.position > 0:  # 卖出
            profit = self.position * (current_price - self.entry_price) / self.entry_price
            self.capital *= (1 + profit) * (1 - self.transaction_cost)
            self.position = 0
            self.entry_price = 0
            base_reward = profit - self.transaction_cost
            
        return base_reward

    def _calculate_sharpe_reward(self):
        """基于最近收益表现计算夏普比率奖励"""
        if len(self.capital_history) > 20:
            recent_returns = np.diff(self.capital_history[-20:]) / self.capital_history[-20:-1]
            if np.std(recent_returns) > 0:
                sharpe_ratio = np.mean(recent_returns) / np.std(recent_returns)
                return sharpe_ratio * 0.01 # 缩放奖励
        return 0

    def _calculate_drawdown_penalty(self):
        """计算回撤惩罚"""
        drawdown = (self.peak_capital - self.capital_history[-1]) / self.peak_capital
        return drawdown * 0.01 # 缩放惩罚

class DQNNetwork(nn.Module):
    """深度Q网络"""
    def __init__(self, input_size, output_size=3, hidden_size=64):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    """DQN智能体"""
    def __init__(self, state_size, action_size=3, batch_size=64, gamma=0.99, lr=1e-4):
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
        self.optimizer = optim.AdamW(self.q_network.parameters(), lr=lr)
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
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return loss.item()

def train_rl_agent(train_data, num_episodes=100):
    env = BTCTradingEnvironment(train_data)
    # 确保在初始化agent之前获取state_size
    initial_state = env.reset()
    if initial_state is None:
        raise ValueError("无法从环境中获取初始状态。")
    agent = DQNAgent(state_size=initial_state.shape[0])
    
    episode_rewards = []
    print(f"开始使用 {agent.device} 进行训练...")
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        while True:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            if done:
                break
        loss = agent.replay()
        episode_rewards.append(total_reward)
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            final_capital = env.capital_history[-1]
            print(f"Episode {episode}/{num_episodes}, Reward: {total_reward:.2f}, Avg Reward: {avg_reward:.2f}, Capital: ${final_capital:,.2f}, Epsilon: {agent.epsilon:.3f}, Loss: {loss:.4f}")
    return agent, env

def save_rl_model(agent, env, model_dir):
    """保存训练好的RL模型和配置"""
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    model_path = os.path.join(model_dir, 'dqn_model.pth')
    torch.save(agent.q_network.state_dict(), model_path)
    config_path = os.path.join(model_dir, 'rl_model_config.json')
    config = {
        'strategy_type': 'rl_v1',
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
            'epsilon_decay': agent.epsilon_decay
        },
        'network_architecture': {
            'state_size': agent.state_size,
            'action_size': agent.action_size,
            'hidden_size': agent.q_network.fc1.out_features
        }
    }
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4)
    print(f"RL 模型已保存到: {model_path}")
    print(f"RL 模型配置已保存到: {config_path}")

def main():
    """主函数，独立运行此脚本时执行"""
    print("====== 开始强化学习模型训练 ======")
    try:
        train_data = load_and_prepare_data(TRAIN_DATA_START_DATE, TRAIN_DATA_END_DATE)
    except ValueError as e:
        print(f"数据加载失败: {e}")
        return
    
    trained_agent, trained_env = train_rl_agent(train_data, num_episodes=300)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    specific_model_dir = os.path.join(MODEL_DIR, f"rl_v1_{timestamp}")
    save_rl_model(trained_agent, trained_env, specific_model_dir)
    print(f"\n模型已保存到: {specific_model_dir}")
    print("====== RL训练完成 ======")

if __name__ == '__main__':
    main()
