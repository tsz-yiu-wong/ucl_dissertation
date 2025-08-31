import json
import time
import base64
from urllib.parse import quote_plus
from hashlib import md5
import hmac
from collections import OrderedDict

# 依赖库
import requests
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad

import json


# ====================== 配置信息（请根据实际情况修改）=======================

API_URL = "https://service.cryptoracle.network/openapi/v1/endpoint"

# 平台提供的 API Key
# API_KEY = "test"
API_KEY = "CrescentFintechLimited"

# 签名密钥（HMAC-MD5 使用）
# SIG_SECRET = "1234567890abcdef"
SIG_SECRET = "dewdj349asxsw2a2"

# 数据 密钥和 IV
# DATA_SECRET = "1234567890abcdef"  # 必须为 16 字节长度
DATA_SECRET = "dewdj349asxsw2a2"

# DATA_SECRET_IV = "1234567890abcdef"          # 必须为 16 字节长度
DATA_SECRET_IV = "dewdj349asxsw2a2"

# 当前时间戳（毫秒）
TIMESTAMP = str(int(time.time() * 1000))


# ====================== 工具函数 ======================

def build_sign(params: dict, sig_secret: str) -> str:
    """使用 HMAC-MD5 构建签名并返回十六进制字符串"""
    sorted_params = OrderedDict(sorted(params.items()))
    # 拼接所有值
    # query_string = ''.join(str(v) for k, v in sorted_params.items())
    # 拼接 key=value 格式字符串
    query_string = '&'.join(f"{k}={v}" for k, v in sorted_params.items())

    signature = hmac.new(sig_secret.encode(), query_string.encode(), md5).digest()

    # 将字节转换为 16 进制字符串
    return ''.join(f"{byte:02x}" for byte in signature)

def aes_encrypt(data: str, key: str, iv: str) -> str:
    """AES/CBC/PKCS7 加密"""
    cipher = AES.new(key.encode(), AES.MODE_CBC, iv.encode())
    padded_data = pad(data.encode(), AES.block_size)
    encrypted = cipher.encrypt(padded_data)
    return base64.b64encode(encrypted).decode()


def aes_decrypt(ciphertext: str, key: str, iv: str) -> str:
    """AES/CBC/PKCS7 解密"""
    cipher = AES.new(key.encode(), AES.MODE_CBC, iv.encode())
    decrypted = cipher.decrypt(base64.b64decode(ciphertext))
    return unpad(decrypted, AES.block_size).decode()


# ====================== 主流程 ======================
# XPR, BNB, SOL, TRX, DOGE, ADA, SUI, BCH, LINK, AVAX, XLM, SHIB, TON, LTC, HBAR, DOT, UNI, PEPE, AAVE, TAO, APT, NEAR, ICP, ETC, ONDO, POL, VET, RENER
# 1. 构造原始业务数据  timeType 15m 1h 4h 1d
data = {
        "endpoints": [
            "CO-A-01-01",
            "CO-A-01-02",
            "CO-A-01-03",
            "CO-A-01-04",
            "CO-A-01-05",
            "CO-A-02-01",
            "CO-A-02-02",
            "CO-A-02-03",
            "CO-A-02-04",
            "CO-A-02-05"
        ],
        "startTime": "2024-01-01 00:00:00",
        "endTime": "2025-09-01 00:00:00",
        "timeType": "1h",
        "token": [
                "XPR", 
        ]
}
raw_data = json.dumps(data, separators=(',', ':'), ensure_ascii=False)

# 2. AES 加密 data 字段
encrypted_data = aes_encrypt(raw_data, DATA_SECRET, DATA_SECRET_IV)

# 3. 构建待签名内容并生成签名
sign_data = {
    "apiKey": API_KEY,
    "data": encrypted_data,
    "timestamp": TIMESTAMP
}
signature = build_sign(sign_data, SIG_SECRET)

# 4. 构建请求体
request_body = {
    "apiKey": API_KEY,
    "data": encrypted_data,
    "timestamp": TIMESTAMP,
    "sign": signature
}

headers = {
    "Content-Type": "application/json"
}

# 5. 发起请求
response = requests.post(API_URL, json=request_body, headers=headers)
print("Status Code:", response.status_code)
# print("Response Body:", response.text)

# 6. 解析响应（假设返回是 AES 加密的）
if response.status_code == 200:
    res_json = response.json()
    if res_json.get("code") == 200 and "data" in res_json:
        encrypted_result = res_json["data"]
        try:
            decrypted_result = aes_decrypt(encrypted_result, DATA_SECRET, DATA_SECRET_IV)
            # print("Decrypted Data:\n", json.dumps(json.loads(decrypted_result), indent=2, ensure_ascii=False))
            with open(f"data/cryptoracle/data.json", "w") as f:
                f.write(json.dumps(json.loads(decrypted_result), indent=2, ensure_ascii=False))
        except Exception as e:
            print("AES 解密失败，请检查密钥或 IV 是否正确")
            print("Error:", e)
    else:
        print("接口返回错误:", res_json.get("message"))
else:
    print("请求失败，请检查网络或 URL 是否正确")
