"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 11:05
@Desc    : 
@Version : 1.0
"""

from llama_index.llms.openai_like import OpenAILike
import os
from dotenv import load_dotenv
load_dotenv(override=True)


llm=OpenAILike(
    model="sensenova-6.8-flash",
    api_key=os.getenv("SenseNova_API_KEY"),
    api_base=os.getenv("SenseNova_BASE_URL"),
    is_chat_model=True
)

result=llm.complete("你好，你是谁")
print(result)
