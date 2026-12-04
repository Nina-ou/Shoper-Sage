"""
开发框架，接口
接收请求，将结果反馈给前端

协程--fastapi支持协程，并且事件循环不需要我们做，由服务器uvicorn维护
简单的fastapi入门案例
参数传递的形式
   请求参数
   路径参数
   请求体参数
向客户端响应的类型
"""
import uvicorn
from fastapi import FastAPI

# 创建fastapi应用实例
app = FastAPI()

@app.get("/login")
def login(username: str, password: str, age: int):

    return {"username": username, "password": password, "age": age}


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)