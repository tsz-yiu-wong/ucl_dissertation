import requests
import json

url = "https://coins.llama.fi/chart/ethereum:0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2?start=1746061200&period=1h"

response = requests.get(url)

data = response.json()

# save to json
with open('data.json', 'w') as f:
    json.dump(data, f, indent=4)