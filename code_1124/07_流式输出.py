"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 11:30
@Desc    : 
@Version : 1.0
"""

import os
from dotenv import load_dotenv
from llama_index.core.llms import ChatMessage
from llama_index.llms.openai_like import OpenAILike

load_dotenv(override=True)

llm=OpenAILike(
    model="sensenova-6.8-flash",
    api_key=os.getenv("SenseNova_API_KEY"),
    api_base=os.getenv("SenseNova_BASE_URL"),
    is_chat_model=True
)
while True:
    input_text = input("请输入你的问题 (输入 'exit' 退出): ")

    # 2. 增加退出机制
    if input_text.lower() in ['exit', 'quit', '']:
        print("退出程序。")
        break

    # 3. 增加异常处理
    try:
        result = llm.stream_chat(
            messages=[
                ChatMessage(role="user", content=input_text)
            ]
        )

        for chunk in result:
            # 4. 简化判断逻辑，同时过滤 None 和 ""
            if chunk.delta:
                print(chunk.delta, end="", flush=True)
            # end="" 防止自动换行；flush=True 强制清空输出缓冲区，让字立刻显现出来，而不是等一整行生成完才一起显示。

        print("\n")  # 每次回答完换行，保持终端整洁

    except Exception as e:
        print(f"\n[请求出错]: {e}\n")
