import tushare as ts

pro = ts.pro_api()


"""
获取快讯新闻数据, 单次最大1500条新闻
新浪财经=sina, 华尔街见闻=wallstreetcn, 同花顺=10jqka, 
东方财富=eastmoney, 云财经=yuncaijing, 凤凰新闻=fenghuang, 
金融界=jinrongjie, 财联社=cls, 第一财经=yicai
"""
news_df = pro.news(src='wallstreetcn', start_date='2025-07-02 00:00:00', end_date='2025-07-03 00:00:00', fields='datetime, title, content, channels')
news_df.to_csv('api_test_news.csv', index=False, encoding='utf-8')


"""
获取长篇通讯信息, 单次最大400行记录
src = 新华网、凤凰财经、同花顺、新浪财经、华尔街见闻、中证网、财新网、第一财经、财联社
"""
major_news_df = pro.major_news(src='凤凰财经', start_date='2025-07-02 00:00:00', end_date='2025-07-03 00:00:00', fields='src, pub_time, title, content')
major_news_df.to_csv('api_test_major_news.csv', index=False, encoding='utf-8')

"""
获取新闻联播文字稿数据
"""
cctv_news_df = pro.cctv_news(date='20250701')
cctv_news_df.to_csv('api_test_cctv_news.csv', index=False, encoding='utf-8')

"""
获取上交所e互动董秘问答文本数据, 单次最大3000条数
ts_code 股票代码
trade_date 交易日期（格式YYYYMMDD，下同）
start_date 开始日期
end_date 结束日期
pub_date 发布开始日期(格式：2025-06-03 16:43:03)
pub_date 发布结束日期(格式：2025-06-03 18:43:23)
"""
irm_qa_sh_df = pro.irm_qa_sh(ann_date='20250212')
irm_qa_sh_df.to_csv('api_test_irm_qa_sh.csv', index=False, encoding='utf-8')

"""
获取深证互动易的问答文本, 单次最大3000条记录
"""
irm_qa_sz_df = pro.irm_qa_sz(trade_date='20250702')
irm_qa_sz_df.to_csv('api_test_irm_qa_sz.csv', index=False, encoding='utf-8')