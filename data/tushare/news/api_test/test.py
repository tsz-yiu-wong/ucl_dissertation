import tushare as ts

pro = ts.pro_api()
'''
LONG_NEWS_SOURCE = ['新浪财经', '华尔街见闻','同花顺', '凤凰财经',  '财联社', '第一财经', '新华网', '中证网', '财新网']

for source in LONG_NEWS_SOURCE:
    major_news_df = pro.major_news(src=source, start_date='2025-07-01 10:00:00', end_date='2025-07-03 10:00:00', fields='src, pub_time, title, content')
    major_news_df.to_csv(f'test_{source}.csv', index=False, encoding='utf-8')
'''


major_news_df = pro.major_news(start_date='2025-07-03 8:00:00', end_date='2025-07-03 11:00:00', fields='src, pub_time, title, content')
major_news_df.to_csv('test_major_news.csv', index=False, encoding='utf-8')