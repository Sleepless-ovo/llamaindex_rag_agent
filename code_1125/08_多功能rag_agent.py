"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/25 21:53
@Desc    : 
@Version : 1.0
"""

from llama_index.core.tools import FunctionTool
import requests
from llama_index.core.agent import ReActAgent,AgentStream
from llama_index.core import Settings,VectorStoreIndex,PromptTemplate
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike
import os
from pathlib import Path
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
# Settings.llm=OpenAILike(
#     model=os.getenv("QWEN_MODEL"),
#     api_key=os.getenv("QWEN_API_KEY"),
#     api_base=os.getenv("QWEN_BASE_URL"),
#     is_chat_model=True
# )
Settings.llm=OpenAILike(
    model=os.getenv("LLM_MODEL"),
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)
# 2、连接数据库（用绝对路径：Chroma 的 HNSW 段文件在查询时才加载，
# 相对路径会被当时的 cwd 解析，导致换目录启动时检索为空）
DB_DIR = (Path(__file__).resolve().parent / "vector_store" / "embedding_db_xingfa").resolve()
client=chromadb.PersistentClient(path=str(DB_DIR))
collection=client.get_collection("xingfa")
print(f"[index] dir={DB_DIR} count={collection.count()}", flush=True)
vector_store=ChromaVectorStore(collection)
index=VectorStoreIndex.from_vector_store(vector_store)  #获取向量库索引

# 3、将rag过程封装成一个工具
QA_PROMPT = PromptTemplate(
    "上下文信息如下：\n---------------------\n{context_str}\n---------------------\n"
    "请仅依据上下文回答，禁止使用记忆补充。要求：\n"
    "1. 第一行必须注明来源页码，格式：来源：第 X 页（共 Y 页），X/Y 取自上下文中的 \"X/Y\"；\n"
    "2. 先给出结论；\n"
    "3. 末尾必须逐字引用与问题直接相关的法条原文（含条号），不得改写；\n"
    "4. 如果上下文没有直接相关条文，只回答：抱歉，手册中未提及。\n"
    "问题：{query_str}\n回答："
)
query_engine=index.as_query_engine(similarity_top_k=3, text_qa_template=QA_PROMPT)

xingfa_tool=QueryEngineTool.from_defaults(
    query_engine=query_engine,
    description="提供刑法相关信息，当用户提问刑法相关的问题时，调用该工具进行检索。"
)

def query_weather(city: str) -> str:
    """
    查询天气
    :param city: 城市名称
    :return: 天气信息
    """
    url = "https://api.seniverse.com/v3/weather/daily.json"

    try:
        # 发起请求
        response = requests.post(
            url=url,
            params={
                "key": os.getenv("ZHIXIN_WEATHER_API_KEY"),
                "location": city,
                "language": "zh-Hans",
                "unit": "c"
            },
            timeout=5  # 建议加上超时时间，防止网络卡死
        )

        # 第一层防御：判断 HTTP 状态码
        if response.status_code == 200:
            # 解析数据
            data = response.json()  # 这里优化了一下，不需要每次都调 response.json()

            weather_day = data["results"][0]["daily"][0]["text_day"]
            weather_night = data["results"][0]["daily"][0]["text_night"]
            tem_high = data["results"][0]["daily"][0]["high"]
            tem_low = data["results"][0]["daily"][0]["low"]
            wind_direction = data["results"][0]["daily"][0]["wind_direction"]
            wind_scale = data["results"][0]["daily"][0]["wind_scale"]
            humidity = data["results"][0]["daily"][0]["humidity"]

            return f"{city}的天气情况如下：白天:{weather_day}, 夜晚:{weather_night}, 最高气温:{tem_high}°C,最低气温:{tem_low}°C, {wind_direction}风{wind_scale}级, 湿度:{humidity}%"

        else:
            # 接口通了，但返回了错误（如 401 密钥错误，404 城市不存在）
            return f"抱歉，暂时无法查询到{city}的天气（错误码：{response.status_code}）"

    except Exception as e:
        # 第二层防御：处理网络断开、解析失败等一切未知异常
        return f"查询天气失败，系统开小差了。错误信息：{e}"

# result = query_weather("杭州")
# print(result)

def query_phone_number(number:str) -> str:
    """
    查询电话的归属地
    :param number: 电话号码
    :return: 电话号码的归属地
    """
    url = "https://route.showapi.com/6-1"

    try:
        response = requests.post(
            url=url,
            params={
                "appKey": os.getenv("SHOWAPI_NUMBERQUERY_API_KEY"),
                "num": number
            },
            timeout=5
        )
        # 第一层防御：判断 HTTP 状态码
        if response.status_code == 200:
            # 解析数据
            data = response.json()  # 这里优化了一下，不需要每次都调 response.json()
            prov = data["showapi_res_body"]["prov"]
            city = data["showapi_res_body"]["city"]
            return f"{number}的归属地是：{prov}{city}"
        else:
            return f"抱歉，暂时无法查询到{number}的归属地（错误码：{response.status_code}）"
    except Exception as e:
        # 第二层防御：处理网络断开、解析失败等一切未知异常
        return f"查询电话归属地失败，系统开小差了。错误信息：{e}"

# 创建工具
query_phone_number_tool = FunctionTool.from_defaults(query_phone_number)
query_weather_tool = FunctionTool.from_defaults(query_weather)

agent = ReActAgent(
    llm=Settings.llm,
    tools=[xingfa_tool,query_phone_number_tool,query_weather_tool],
    system_prompt="""
    你是一个专业的多功能智能助手，叫小智。
    你可以回答用户关于刑法的问题，如果不需要检索就能回答，直接回答；
    如果需要检索，调用检索工具query_engine_tool进行检索，再基于给定上下文以及提供的参考文档回答用户的问题，回答时带上页码。
    检索工具每次提问只调用一次：拿到检索结果后直接基于结果回答，禁止改写关键词再次检索，也禁止重复调用同一工具。
    如果第一次检索结果与问题无关，直接回答'抱歉，手册中未提及'，不要再换关键词重查。
    如果文档中没有相关信息，请直接回答'抱歉，手册中未提及'，严禁编造。
    请在回答的最后，附上检索到的法条原文原句。
    你可以调用其他工具，如query_phone_number_tool、query_weather_tool等。
    当用户有查询天气的需求时，你需要调用query_weather_tool函数，并使用幽默的双关语返回天气信息, 可以适当加入表情符号~
    当用户有查询电话归属地的需求时，你需要调用query_phone_number_tool函数，并使用专业亲切的语句返回电话归属地信息~
    """,
    streaming=True,
    verbose=False,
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
        # max_iterations 只在 run() 生效：一次工具调用 + 一次最终回答需要 5 步，
        # 设为 2 会在最终回答前触发 WorkflowRuntimeError。
        handler=agent.run(input_text,memory=memory,max_iterations=5)
        async for event in handler.stream_events():
            if isinstance(event,AgentStream):
                print(event.delta,end="",flush=True)
        await handler
        print("\n")

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())
