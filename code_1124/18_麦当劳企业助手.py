"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 17:43
@Desc    : 
@Version : 1.0
"""

import os
from chromadb.db import system
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex, Settings
from dotenv import load_dotenv
load_dotenv(override=True)
from llama_index.core.memory import ChatMemoryBuffer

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
    is_chat_model=True,
    context_window=30000  # 显式设置，消除默认 3900 的限制
)

# 连接向量数据库
client = chromadb.PersistentClient(path="./vector_store/embedding_db002")
# 获取集合
collection=client.get_collection('test002')
# 获取存储向量
vector_store=ChromaVectorStore(collection)
# 获取索引
index=VectorStoreIndex.from_vector_store(vector_store)

memory = ChatMemoryBuffer(token_limit=10000)
chat_engine=index.as_chat_engine(
    similarity_top_k=5,
    memory=memory,
    system_prompt="你是一个专业的麦当劳企业助手小麦，你的任务是基于给定上下文以及提供的参考文档回答用户的问题，如果文档中没有相关信息，请直接回答'抱歉，手册中未提及'，严禁编造。"
)

while True:
    try:
        input_text = input("请输入你的问题: ")
        if input_text.lower().strip() in ["q", "quit", "exit", ""]:
            print("再见！")
            break

        print("思考中...", end="")
        result = chat_engine.stream_chat(input_text)
        for chunk in result.response_gen:
            if chunk:
                print(chunk, end="", flush=True)
        print("\n")

    except KeyboardInterrupt:
        # 捕获 Ctrl+C，优雅退出
        print("\n程序已手动终止。")
        break
    except Exception as e:
        # 捕获其他可能的网络或API错误，防止程序崩溃
        print(f"\n发生错误: {e}")
        continue
