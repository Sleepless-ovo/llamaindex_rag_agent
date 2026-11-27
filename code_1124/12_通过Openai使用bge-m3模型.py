"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 15:21
@Desc    : 
@Version : 1.0
"""

from llama_index.embeddings.openai_like import OpenAILikeEmbedding
import os
from dotenv import load_dotenv
load_dotenv(override=True)

embedding_model=OpenAILikeEmbedding(
    model_name="BAAI/bge-m3",  # bge-m3
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL")
)

input_text=input("请输入文本内容：")
result=embedding_model.get_text_embedding(input_text)  #将文本变成向量
print("向量的维度为：",len(result))
print(result)
