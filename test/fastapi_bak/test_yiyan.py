import requests
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="一言接口服务")

# 允许前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/hitokoto")
def get_hitokoto():
    # 一言官方地址
    url = "https://v1.hitokoto.cn/"
    # 请求参数：encode=json,c随机
    params = {
        "c": "c",
        "encode": "json"
    }
    response= requests.get(url, params=params, timeout=10)
    data = response.json()
    # 只返回hitokoto
    return {
        "hitokoto":data["hitokoto"],
        "from_who":data["from_who"],
    }

if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8000)