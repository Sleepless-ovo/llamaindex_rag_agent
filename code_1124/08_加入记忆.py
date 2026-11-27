"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 14:04
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
from llama_index.core.llms import ChatMessage
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.memory import ChatMemoryBuffer

load_dotenv(override=True)

llm = OpenAILike(
    model="agnes-3.0-flash",
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)

memory = ChatMemoryBuffer.from_defaults(token_limit=10000)
# 添加系统提示词
memory.put(ChatMessage(role="system", content="你是一个专业的问答助手,叫小明。"))

while True:
    input_text = input("请输入你的问题 (输入 'exit' 退出): ")

    # 1. 先判断退出机制（避免把 exit 存入记忆）
    if input_text.lower() in ['exit', 'quit', '']:
        print("退出程序。")
        break

    # 2. 将用户的提问存入记忆
    memory.put(ChatMessage(role="user", content=input_text))

    # 调试用（可注释）：查看当前记忆里有什么
    # print("\n[当前记忆]:", memory.get(), "\n")

    try:
        # 3.发起流式请求
        result = llm.stream_chat(
            memory.get()
        )  # memory.get() 返回的是一个包含历史对话的列表

        # 4.收集AI的回答
        answer_text = ""
        for chunk in result:
            if chunk.delta:
                print(chunk.delta, end="", flush=True)
                answer_text += chunk.delta

        print("\n")  # 每次回答完换行

        # 5.将AI的回答存入记忆(移到 try 块内，except 外)
        memory.put(ChatMessage(role="assistant", content=answer_text))

    except Exception as e:
        print(f"\n[请求出错]: {e}\n")
