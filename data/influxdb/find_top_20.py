from influxdb_client_3 import InfluxDBClient3
import pandas as pd
from datetime import datetime
from collections import Counter

client = InfluxDBClient3(
    host="https://eu-central-1-1.aws.cloud2.influxdata.com",
    token="e52Yttou2JqT5l72hJKdoTqvHtzJLNA4dMUDq_pCDNuegkqOgz5EeERbmDxQGcqMqj9BMz8hIJ9MQ-BFyIVTBQ==",
    database="token_price"
)

def get_top20_persistent_tokens():
    """
    查询market_cap_dominance一直处于前20的token_symbol
    时间范围: 2025-06-01 00:00:00 到 2025-07-16 23:59:59 (UTC)
    使用小时级采样来减少数据量
    """
    
    # 使用GROUP BY time(1h)进行小时级聚合，取每小时的最后一个值
    query = """
    SELECT LAST(market_cap_dominance) as market_cap_dominance, token_symbol
    FROM token_metrics
    WHERE source = 'cmc'
    AND time >= '2025-06-01T00:00:00Z'
    AND time <= '2025-07-16T23:59:59Z'
    GROUP BY time(1h), token_symbol
    ORDER BY time ASC
    """
    
    print("正在执行查询（使用小时级聚合）...")
    try:
        table = client.query(query=query, language="influxql")
        
        # 转换为DataFrame
        df = table.to_pandas()
        
        if df.empty:
            print("未找到符合条件的数据")
            return []
        
        # 过滤market_cap_dominance为空的记录
        df = df.dropna(subset=['market_cap_dominance'])
        
        if df.empty:
            print("过滤空值后未找到符合条件的数据")
            return []
        
        print(f"查询到 {len(df)} 条数据记录")
        
        # 按时间分组，为每个时间点找出前20的token
        print("正在处理数据，寻找每个时间点的前20 token...")
        
        # 按时间分组
        time_groups = df.groupby('time')
        
        # 存储每个时间点的前20 token
        top20_by_time = {}
        total_time_points = len(time_groups)
        
        for i, (timestamp, group) in enumerate(time_groups):
            if i % 100 == 0:  # 每100个时间点打印一次进度
                print(f"处理进度: {i}/{total_time_points}")
            
            # 按market_cap_dominance降序排列，取前20
            top20 = group.nlargest(20, 'market_cap_dominance')['token_symbol'].tolist()
            top20_by_time[timestamp] = set(top20)
        
        print("正在分析始终保持前20的token...")
        
        # 找出在所有时间点都保持前20的token
        if not top20_by_time:
            print("未找到时间点数据")
            return []
        
        # 获取第一个时间点的前20作为候选
        first_timestamp = min(top20_by_time.keys())
        persistent_tokens = top20_by_time[first_timestamp].copy()
        
        # 对每个后续时间点，取交集
        for timestamp, top20_set in top20_by_time.items():
            persistent_tokens = persistent_tokens.intersection(top20_set)
            if not persistent_tokens:
                break
        
        # 统计每个token出现在前20的次数（用于验证）
        all_appearances = []
        for top20_set in top20_by_time.values():
            all_appearances.extend(list(top20_set))
        
        token_counts = Counter(all_appearances)
        total_time_points = len(top20_by_time)
        
        print(f"\n=== 分析结果 ===")
        print(f"总时间点数: {total_time_points}")
        print(f"始终保持前20的token数量: {len(persistent_tokens)}")
        
        if persistent_tokens:
            print(f"始终保持前20的token: {sorted(list(persistent_tokens))}")
        else:
            print("没有token在整个时间段内始终保持前20")
            
            # 显示最稳定的前10个token
            print("\n最稳定的前10个token（按出现次数排序）:")
            for token, count in token_counts.most_common(10):
                percentage = (count / total_time_points) * 100
                print(f"  {token}: {count}/{total_time_points} 次 ({percentage:.1f}%)")
        
        return list(persistent_tokens)
    
    except Exception as e:
        print(f"查询出错: {e}")
        return []

def get_top20_persistent_tokens_daily():
    """
    使用日级聚合的备选方案，进一步减少数据量
    """
    
    query = """
    SELECT LAST(market_cap_dominance) as market_cap_dominance, token_symbol
    FROM token_metrics
    WHERE source = 'cmc'
    AND time >= '2025-06-01T00:00:00Z'
    AND time <= '2025-07-16T23:59:59Z'
    GROUP BY time(1d), token_symbol
    ORDER BY time ASC
    """
    
    print("正在执行查询（使用日级聚合）...")
    try:
        table = client.query(query=query, language="influxql")
        df = table.to_pandas()
        
        if df.empty:
            print("未找到符合条件的数据")
            return []
        
        df = df.dropna(subset=['market_cap_dominance'])
        
        if df.empty:
            print("过滤空值后未找到符合条件的数据")
            return []
        
        print(f"查询到 {len(df)} 条数据记录")
        
        # 类似的处理逻辑
        time_groups = df.groupby('time')
        top20_by_time = {}
        
        for timestamp, group in time_groups:
            top20 = group.nlargest(20, 'market_cap_dominance')['token_symbol'].tolist()
            top20_by_time[timestamp] = set(top20)
        
        if not top20_by_time:
            return []
        
        first_timestamp = min(top20_by_time.keys())
        persistent_tokens = top20_by_time[first_timestamp].copy()
        
        for timestamp, top20_set in top20_by_time.items():
            persistent_tokens = persistent_tokens.intersection(top20_set)
        
        all_appearances = []
        for top20_set in top20_by_time.values():
            all_appearances.extend(list(top20_set))
        
        token_counts = Counter(all_appearances)
        total_time_points = len(top20_by_time)
        
        print(f"\n=== 日级分析结果 ===")
        print(f"总时间点数: {total_time_points}")
        print(f"始终保持前20的token数量: {len(persistent_tokens)}")
        
        if persistent_tokens:
            print(f"始终保持前20的token: {sorted(list(persistent_tokens))}")
        else:
            print("没有token在整个时间段内始终保持前20")
            print("\n最稳定的前15个token（按出现次数排序）:")
            for token, count in token_counts.most_common(15):
                percentage = (count / total_time_points) * 100
                print(f"  {token}: {count}/{total_time_points} 天 ({percentage:.1f}%)")
        
        return list(persistent_tokens)
    
    except Exception as e:
        print(f"查询出错: {e}")
        return []

def get_detailed_analysis():
    """
    获取详细的分析报告，包括各token的稳定性统计
    """
    
    query = """
    SELECT time, token_symbol, market_cap_dominance
    FROM token_metrics
    WHERE source = 'cmc'
    AND time >= '2025-06-01T00:00:00Z'
    AND time <= '2025-07-16T23:59:59Z'
    ORDER BY time ASC, market_cap_dominance DESC
    """
    
    print("正在执行详细分析查询...")
    table = client.query(query=query, language="influxql")
    df = table.to_pandas()
    
    if df.empty:
        print("未找到数据")
        return pd.DataFrame()
    
    # 过滤market_cap_dominance为空的记录
    df = df.dropna(subset=['market_cap_dominance'])
    
    if df.empty:
        print("过滤空值后未找到数据")
        return pd.DataFrame()
    
    # 计算每个token在前20中的出现次数和稳定性
    time_groups = df.groupby('time')
    
    token_stats = {}
    total_time_points = len(time_groups)
    
    for timestamp, group in time_groups:
        top20 = group.nlargest(20, 'market_cap_dominance')
        
        for idx, row in top20.iterrows():
            token = row['token_symbol']
            rank = idx + 1
            
            if token not in token_stats:
                token_stats[token] = {
                    'appearances': 0,
                    'avg_dominance': 0,
                    'max_dominance': 0,
                    'min_dominance': float('inf'),
                    'dominance_values': []
                }
            
            token_stats[token]['appearances'] += 1
            token_stats[token]['dominance_values'].append(row['market_cap_dominance'])
            token_stats[token]['max_dominance'] = max(token_stats[token]['max_dominance'], 
                                                    row['market_cap_dominance'])
            token_stats[token]['min_dominance'] = min(token_stats[token]['min_dominance'], 
                                                    row['market_cap_dominance'])
    
    # 计算平均值和稳定性指标
    for token in token_stats:
        dominance_values = token_stats[token]['dominance_values']
        token_stats[token]['avg_dominance'] = sum(dominance_values) / len(dominance_values)
        token_stats[token]['stability_percent'] = (token_stats[token]['appearances'] / total_time_points) * 100
        
        # 清理临时数据
        del token_stats[token]['dominance_values']
    
    # 转换为DataFrame用于分析
    stats_df = pd.DataFrame.from_dict(token_stats, orient='index')
    stats_df.index.name = 'token_symbol'
    stats_df = stats_df.sort_values('stability_percent', ascending=False)
    
    print(f"\n=== 详细稳定性分析 ===")
    print(f"分析时间点总数: {total_time_points}")
    print("\n前20最稳定的token:")
    print(stats_df.head(20).round(2))
    
    return stats_df

if __name__ == "__main__":
    print("=== 开始分析market_cap_dominance前20持续token ===")
    
    # 首先尝试小时级聚合
    print("\n步骤1: 尝试小时级聚合查询...")
    persistent_tokens = get_top20_persistent_tokens()
    
    # 如果小时级失败，尝试日级聚合
    if not persistent_tokens:
        print("\n步骤2: 小时级查询未找到结果，尝试日级聚合...")
        persistent_tokens = get_top20_persistent_tokens_daily()
    
    # 如果仍然没有结果，提供建议
    if not persistent_tokens:
        print("\n=== 总结 ===")
        print("在指定时间段内，没有token能够始终保持market_cap_dominance前20的位置。")
        print("这可能是由于:")
        print("1. 加密货币市场波动性很大")
        print("2. 市值主导地位经常发生变化")
        print("3. 新token的进入和退出")
        print("\n建议:")
        print("- 可以放宽条件，比如查看保持前20超过90%时间的token")
        print("- 或者缩短时间范围进行分析")
        print("- 或者查看前10、前5等更稳定的排名")
    else:
        print(f"\n=== 最终结果 ===")
        print(f"找到 {len(persistent_tokens)} 个始终保持前20的token:")
        for token in sorted(persistent_tokens):
            print(f"  - {token}")