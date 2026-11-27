"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 14:41
@Desc    : 
@Version : 1.0
"""

from llama_index.embeddings.dashscope import DashScopeEmbedding
import os
from dotenv import load_dotenv
load_dotenv(override=True)

embedding_model=DashScopeEmbedding(
    model="text-embedding-v3",  #千问向量模型
    api_key=os.getenv("QWEN_API_KEY"),
    embed_batch_size=10 # 限制每次请求10条，防止报错
)

input_text=input("请输入文本内容：")

result=embedding_model.get_text_embedding(input_text)  #将文本变成向量
print("向量的维度为：", len(result))
print(result)
