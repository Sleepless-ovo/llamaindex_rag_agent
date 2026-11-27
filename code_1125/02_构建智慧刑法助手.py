"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/25 09:16
@Desc    : 
@Version : 1.0
"""

from llama_index.core import Settings,VectorStoreIndex
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike
import os
from dotenv import load_dotenv
import chromadb
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.vector_stores.chroma import ChromaVectorStore
load_dotenv(override=True)

# 1、配置向量模型和大模型
Settings.embed_model=OpenAILikeEmbedding(
    model_name=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL"),
)

Settings.llm=OpenAILike(
    model=os.getenv("LLM_MODEL"),
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)

# 2、连接数据库
client=chromadb.PersistentClient(path="vector_store/embedding_db_xingfa")
collection=client.get_collection("xingfa")
vector_store=ChromaVectorStore(collection)
index=VectorStoreIndex.from_vector_store(vector_store)

# 3、检索生成
memory = ChatMemoryBuffer(token_limit=10000)
chat_engine=index.as_chat_engine(
    similarity_top_k=3,
    memory=memory,
    system_prompt="""
    你是一个专业的刑法助手，你的任务是基于给定上下文以及提供的参考文档回答用户的问题，回答时带上页码。
    如果文档中没有相关信息，请直接回答'抱歉，手册中未提及'，严禁编造。
    请在回答的最后，附上检索到的法条原文原句。
    """
    )

print("\n======智慧刑法助手======")

# 4.问答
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





















