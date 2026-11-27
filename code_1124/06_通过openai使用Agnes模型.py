"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 11:42
@Desc    : 
@Version : 1.0
"""

from llama_index.llms.openai_like import OpenAILike
import os
from dotenv import load_dotenv
load_dotenv(override=True)


llm=OpenAILike(
    model="agnes-3.0-flash",
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)

result=llm.complete("你好，你是谁")
print(result)
