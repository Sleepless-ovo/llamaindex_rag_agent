"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 10:31
@Desc    : 
@Version : 1.0
"""

from llama_index.llms.deepseek import DeepSeek
import os
from dotenv import load_dotenv
load_dotenv(override=True)

llm = DeepSeek(model="deepseek-flash", api_key=os.getenv("DEEPSEEK_API_KEY"))

# result=llm.complete("你好")
# print(result)

while True:
    input_text = input("请输入你的问题：")
    if input_text.strip() in ["退出", "exit", "q"]:
        print("再见！")
        break
    result = llm.complete(input_text)
    print(result)
