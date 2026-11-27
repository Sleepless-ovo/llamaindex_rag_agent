"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/25 10:39
@Desc    : 
@Version : 1.0
"""

from llama_index.core.agent.workflow import ReActAgent, FunctionAgent
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.tools import FunctionTool
import os
from dotenv import load_dotenv
load_dotenv(override=True)

llm = OpenAILike(
    model=os.getenv("LLM_MODEL"),
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)

# ReactAgent  思考--行动--观察
# FunctionAgent  函数调用agent
# function calling  函数调用

def say_hello(name:str) -> str:
    """
    欢迎用户
    :param name: 用户名
    :return: 欢迎信息
    """
    return f"欢迎{name}使用智慧系统"

def calculate(expression:str) -> float:
    """
    计算表达式
    :param expression: 数学表达式
    :return: 计算结果
    """
    return eval(expression)

def query_weather(city:str)->str:
    """
    查询天气
    :param city: 城市名称
    :return: 天气信息
    """
    return f"{city}的天气是很好，气温25摄氏度~"

# 1)创建工具
say_hello_tool = FunctionTool.from_defaults(say_hello)
calculate_tool = FunctionTool.from_defaults(calculate)
query_weather_tool = FunctionTool.from_defaults(query_weather)

# 2)创建agent
agent = ReActAgent(
    llm=llm,
    tools=[say_hello_tool,calculate_tool,query_weather_tool],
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






