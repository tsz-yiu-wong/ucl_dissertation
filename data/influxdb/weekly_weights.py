from influxdb_client_3 import InfluxDBClient3
import pandas as pd
from datetime import datetime, timedelta
import csv

client = InfluxDBClient3(
    host="https://eu-central-1-1.aws.cloud2.influxdata.com",
    token="e52Yttou2JqT5l72hJKdoTqvHtzJLNA4dMUDq_pCDNuegkqOgz5EeERbmDxQGcqMqj9BMz8hIJ9MQ-BFyIVTBQ==",
    database="token_price"
)

# 定义要查询的代币符号
symbols = ['BTC', 'ETH', 'XRP', 'BNB', 'SOL', 'DOGE', 'TRX', 'ADA', 'HYPE', 'XLM', 'SUI', 'LINK', 'BCH', 'AVAX', 'SHIB', 'LEO']

def generate_weekly_weights():
    # 开始日期和周数设置
    first_week_start = datetime(2025, 6, 1)
    total_weeks = 8
    
    all_results = []
    
    for week_num in range(total_weeks):
        # 计算当前周的开始日期
        current_week_start = first_week_start + timedelta(weeks=week_num)
        
        # 计算数据查询的时间范围（前一周的7天）
        data_end = current_week_start - timedelta(days=1)  # 前一天的23:59:59
        data_start = data_end - timedelta(days=6)  # 往前推6天得到7天范围
        
        # 设置具体的时间
        data_start = data_start.replace(hour=0, minute=0, second=0, microsecond=0)
        data_end = data_end.replace(hour=23, minute=59, second=59, microsecond=0)
        
        print(f"\n📅 处理第 {week_num + 1} 周")
        print(f"   周开始日期: {current_week_start.strftime('%Y-%m-%d')}")
        print(f"   数据时间范围: {data_start.strftime('%Y-%m-%d %H:%M:%S')} 到 {data_end.strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 60)
        
        week_results = []
        
        for symbol in symbols:
            # 构建InfluxQL查询语句
            query = f"""
            SELECT MEAN(market_cap_dominance) as avg_weight
            FROM token_metrics
            WHERE source = 'cmc' 
            AND token_symbol = '{symbol}'
            AND time >= '{data_start.strftime("%Y-%m-%d %H:%M:%S")}'
            AND time <= '{data_end.strftime("%Y-%m-%d %H:%M:%S")}'
            """
            
            try:
                # 执行查询
                table = client.query(query=query, language="influxql")
                
                # 处理查询结果
                if table and len(table) > 0:
                    # 将结果转换为DataFrame
                    df = table.to_pandas()
                    if not df.empty and 'avg_weight' in df.columns:
                        avg_weight = df['avg_weight'].iloc[0]
                        if pd.notna(avg_weight):
                            result_row = {
                                'week_start': current_week_start.strftime('%Y-%m-%d'),
                                'symbol': symbol,
                                'past_7d_average_weight': round(float(avg_weight), 6)
                            }
                            week_results.append(result_row)
                            all_results.append(result_row)
                            print(f"✓ {symbol}: {avg_weight:.6f}")
                        else:
                            print(f"⚠ {symbol}: 无数据")
                            result_row = {
                                'week_start': current_week_start.strftime('%Y-%m-%d'),
                                'symbol': symbol,
                                'past_7d_average_weight': 0.0
                            }
                            week_results.append(result_row)
                            all_results.append(result_row)
                    else:
                        print(f"⚠ {symbol}: 查询结果为空")
                        result_row = {
                            'week_start': current_week_start.strftime('%Y-%m-%d'),
                            'symbol': symbol,
                            'past_7d_average_weight': 0.0
                        }
                        week_results.append(result_row)
                        all_results.append(result_row)
                else:
                    print(f"⚠ {symbol}: 无查询结果")
                    result_row = {
                        'week_start': current_week_start.strftime('%Y-%m-%d'),
                        'symbol': symbol,
                        'past_7d_average_weight': 0.0
                    }
                    week_results.append(result_row)
                    all_results.append(result_row)
                    
            except Exception as e:
                print(f"❌ {symbol}: 查询出错 - {str(e)}")
                result_row = {
                    'week_start': current_week_start.strftime('%Y-%m-%d'),
                    'symbol': symbol,
                    'past_7d_average_weight': 0.0
                }
                week_results.append(result_row)
                all_results.append(result_row)
        
        print(f"   本周完成 {len(week_results)} 个代币")
    
    # 生成CSV文件
    output_file = 'weekly_weights.csv'
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['week_start', 'symbol', 'past_7d_average_weight']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        # 写入表头
        writer.writeheader()
        
        # 写入数据
        for row in all_results:
            writer.writerow(row)
    
    print(f"\n📊 数据已保存到 {output_file}")
    print(f"📅 时间范围: {first_week_start.strftime('%Y-%m-%d')} 到 {(first_week_start + timedelta(weeks=total_weeks-1)).strftime('%Y-%m-%d')} (共{total_weeks}周)")
    print(f"💼 总共处理了 {len(all_results)} 条记录 ({total_weeks} 周 × {len(symbols)} 个代币)")
    
    return all_results

def calculate_and_add_capped_weights(csv_file_path, cap=50):
    """
    读取CSV文件，对权重应用上限值，按周进行归一化，
    并将结果作为新列添加到同一CSV文件中。

    :param csv_file_path: 输入和输出的CSV文件路径。
    :param cap: 权重的上限值，默认为35。
    """
    try:
        # 读取CSV到pandas DataFrame
        df = pd.read_csv(csv_file_path)

        # 确保权重列是数字类型
        df['past_7d_average_weight'] = pd.to_numeric(df['past_7d_average_weight'], errors='coerce').fillna(0)

        # 应用上限值，权重 > cap 的值会被设置为 cap
        df['capped_weight'] = df['past_7d_average_weight'].clip(upper=cap)

        # 按周对加权后的权重进行归一化
        # 使用 transform 在每个分组内广播计算结果
        df['capped_and_normalized_weight'] = df['capped_weight'] / df.groupby('week_start')['capped_weight'].transform('sum')

        # 对结果进行四舍五入以提高可读性
        df['capped_and_normalized_weight'] = df['capped_and_normalized_weight'].round(6)

        # 删除中间辅助列
        df.drop(columns=['capped_weight'], inplace=True)

        # 将更新后的DataFrame保存回CSV文件，覆盖原文件
        df.to_csv(csv_file_path, index=False)
        
        print(f"\n✅ 成功添加 'capped_and_normalized_weight' 列到 {csv_file_path} (cap={cap})")

    except FileNotFoundError:
        print(f"❌ 错误: 文件 {csv_file_path} 未找到。")
    except Exception as e:
        print(f"❌ 处理 {csv_file_path} 时出错: {e}")


if __name__ == "__main__":
    output_csv = 'weekly_weights.csv'
    print("🚀 开始每周权重生成和处理流程...")
    print("="*60)
    
    # 步骤 1: 从 InfluxDB 生成原始权重数据
    generate_weekly_weights()
    
    # 步骤 2: 计算加权和归一化后的权重并添加到CSV中
    calculate_and_add_capped_weights(output_csv) # 使用默认 cap=35
    
    print("="*60)
    print("✅ 整体流程完成!")