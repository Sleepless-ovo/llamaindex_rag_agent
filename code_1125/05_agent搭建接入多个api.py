"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/25 15:19
@Desc    : 
@Version : 1.0
"""

from llama_index.core.agent.workflow import ReActAgent
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.tools import FunctionTool
import os
from dotenv import load_dotenv
load_dotenv(override=True)
import requests

llm = OpenAILike(
    model=os.getenv("LLM_MODEL"),
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)

# ReactAgent  思考--行动--观察
# FunctionAgent  函数调用agent
# function calling  函数调用

def query_weather(city: str) -> str:
    """
    查询天气
    :param city: 城市名称
    :return: 天气信息
    """
    url = "https://api.seniverse.com/v3/weather/daily.json"

    try:
        # 发起请求
        response = requests.post(
            url=url,
            params={
                "key": os.getenv("ZHIXIN_WEATHER_API_KEY"),
                "location": city,
                "language": "zh-Hans",
                "unit": "c"
            },
            timeout=5  # 建议加上超时时间，防止网络卡死
        )

        # 第一层防御：判断 HTTP 状态码
        if response.status_code == 200:
            # 解析数据
            data = response.json()  # 这里优化了一下，不需要每次都调 response.json()

            weather_day = data["results"][0]["daily"][0]["text_day"]
            weather_night = data["results"][0]["daily"][0]["text_night"]
            tem_high = data["results"][0]["daily"][0]["high"]
            tem_low = data["results"][0]["daily"][0]["low"]
            wind_direction = data["results"][0]["daily"][0]["wind_direction"]
            wind_scale = data["results"][0]["daily"][0]["wind_scale"]
            humidity = data["results"][0]["daily"][0]["humidity"]

            return f"{city}的天气情况如下：白天:{weather_day}, 夜晚:{weather_night}, 最高气温:{tem_high}°C,最低气温:{tem_low}°C, {wind_direction}风{wind_scale}级, 湿度:{humidity}%"

        else:
            # 接口通了，但返回了错误（如 401 密钥错误，404 城市不存在）
            return f"抱歉，暂时无法查询到{city}的天气（错误码：{response.status_code}）"

    except Exception as e:
        # 第二层防御：处理网络断开、解析失败等一切未知异常
        return f"查询天气失败，系统开小差了。错误信息：{e}"

# result = query_weather("杭州")
# print(result)

def query_phone_number(number:str) -> str:
    """
    查询电话的归属地
    :param number: 电话号码
    :return: 电话号码的归属地
    """
    url = "https://route.showapi.com/6-1"

    try:
        response = requests.post(
            url=url,
            params={
                "appKey": os.getenv("SHOWAPI_NUMBERQUERY_API_KEY"),
                "num": number
            },
            timeout=5
        )
        # 第一层防御：判断 HTTP 状态码
        if response.status_code == 200:
            # 解析数据
            data = response.json()  # 这里优化了一下，不需要每次都调 response.json()
            prov = data["showapi_res_body"]["prov"]
            city = data["showapi_res_body"]["city"]
            return f"{number}的归属地是：{prov}{city}"
        else:
            return f"抱歉，暂时无法查询到{number}的归属地（错误码：{response.status_code}）"
    except Exception as e:
        # 第二层防御：处理网络断开、解析失败等一切未知异常
        return f"查询电话归属地失败，系统开小差了。错误信息：{e}"

# result = query_phone_number("17609521322")
# print(result)

# 1)创建工具
query_phone_number_tool = FunctionTool.from_defaults(query_phone_number)
query_weather_tool = FunctionTool.from_defaults(query_weather)

# 2)创建agent
agent = ReActAgent(
    llm=llm,
    tools=[query_weather_tool, query_phone_number_tool],
    system_prompt=
    """
    你是一个多功能智能查询助手，根据用户的需求，调用不同的函数来查询信息。
    当用户有查询天气的需求时，你需要调用query_weather_tool函数，并使用幽默的双关语返回天气信息, 可以适当加入表情符号~
    当用户有查询电话归属地的需求时，你需要调用query_phone_number_tool函数，并使用专业亲切的语句返回电话归属地信息~
    """,
    verbose=True  #开启详细输出
)

#异步执行
async def main():
    while True:
        input_text = input("请输入你的问题：")
        if input_text == "退出":
            break
        result = await agent.run(input_text)
        print(result.response.content)


if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
