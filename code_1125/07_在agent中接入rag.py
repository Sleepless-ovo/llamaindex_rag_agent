"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/25 16:56
@Desc    : 
@Version : 1.0
"""

from llama_index.core.agent import ReActAgent,AgentStream
from llama_index.core import Settings,VectorStoreIndex
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike
import os
from dotenv import load_dotenv
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import QueryEngineTool  #将rag
load_dotenv(override=True)

# 1、配置向量模型和大模型
Settings.embed_model=OpenAILikeEmbedding(
    model_name=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL"),
)
Settings.llm=OpenAILike(
    model=os.getenv("QWEN_MODEL"),
    api_key=os.getenv("QWEN_API_KEY"),
    api_base=os.getenv("QWEN_BASE_URL"),
    is_chat_model=True
)
# 2、连接数据库
client=chromadb.PersistentClient(path="vector_store/embedding_db_xingfa")
collection=client.get_collection("xingfa")
vector_store=ChromaVectorStore(collection)
index=VectorStoreIndex.from_vector_store(vector_store)  #获取向量库索引

# 3、将rag过程封装成一个工具
query_engine=index.as_query_engine(similarity_top_k=3)

xingfa_tool=QueryEngineTool.from_defaults(
    query_engine=query_engine,
    description="提供刑法相关信息，当用户提问刑法相关的问题时，调用该工具进行检索。"
)

agent = ReActAgent(
    llm=Settings.llm,
    tools=[xingfa_tool],
    system_prompt="""
    你是一个专业的刑法助手，叫小智。
    你可以回答用户关于刑法的问题，如果不需要检索就能回答，直接回答；
    如果需要检索，调用检索工具xingfa_tool进行检索，再回答。
    """,
    streaming=True,
    verbose=True,
)
# 4、加入记忆功能
memory=ChatMemoryBuffer(token_limit=10000)
async def main():
    print("====刑法助手小智在线====")
    while True:
        input_text=input("请输入你的问题：")
        if input_text=="退出":
            break
        # 5、流式输出
        handler=agent.run(input_text,memory=memory)
        async for event in handler.stream_events():
            if isinstance(event,AgentStream):
                print(event.delta,end="",flush=True)
        await handler
        print("\n")

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
