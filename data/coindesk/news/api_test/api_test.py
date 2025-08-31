import requests, json

API_KEY = "6738586c077e9953b53f3b42225c886c741f860d599e9af589ed3c7edc52a88e"

# 获取新闻来源
sources_url = "https://data-api.coindesk.com/news/v1/source/list?lang=EN&source_type=RSS&status=ACTIVE"
parameters = {
    "api_key": API_KEY
}
sources_response = requests.get(sources_url, params=parameters)
with open("sources.json", "w") as f:
    json.dump(sources_response.json(), f, indent=4)

# 获取新闻分类
categories_url = "https://data-api.coindesk.com/news/v1/category/list?status=ACTIVE"
parameters = {
    "api_key": API_KEY
}
categories_response = requests.get(categories_url, params=parameters)
with open("categories.json", "w") as f:
    json.dump(categories_response.json(), f, indent=4)