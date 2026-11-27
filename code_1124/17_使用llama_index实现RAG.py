"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 17:10
@Desc    : 
@Version : 1.0
"""

import os
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex, Settings
from dotenv import load_dotenv
load_dotenv(override=True)

# 1.通过向量库获取索引(index)
Settings.embed_model = OpenAILikeEmbedding(
    model_name="BAAI/bge-m3",  # 智源向量模型:bge-m3
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL")
    # embed_batch_size=10  # 每次请求10个向量(qwen模型需要设置)
)
Settings.llm = OpenAILike(
    model="agnes-3.0-flash",
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)

# 连接向量数据库
client = chromadb.PersistentClient(path="./vector_store/embedding_db002")
# 获取集合
collection = client.get_collection('test002')
# 获取存储向量
vector_store = ChromaVectorStore(collection)
# 获取索引
index = VectorStoreIndex.from_vector_store(vector_store)

print(index)

# 2.检索
# retriever_engine=index.as_retriever(similarity_top_k=5)  #将索引转换为检索引擎
# result=retriever_engine.retrieve("奖励机制有哪些？")
# print("总共检索到",len(result),"条结果")
#
# # print(result)
# for item in result:
#     print(item.text,item.score)  # 检索结果和相似度分值
#     print("="*50)

# 3.生成结果
query_engine=index.as_query_engine(similarity_top_k=5)  #将索引转换为查询引擎(检索、增强、生成)
result=query_engine.query("奖励机制有哪些？")  #直接回答问题
print(result)

chat_engine=index.as_chat_engine(similarity_top_k=5)
result=chat_engine.chat("奖励机制有哪些？")
print(result)












