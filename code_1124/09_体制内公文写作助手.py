"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 14:21
@Desc    : 
@Version : 1.0
"""

from llama_index.llms.openai_like import OpenAILike
import os
from dotenv import load_dotenv
from llama_index.core.llms import ChatMessage
load_dotenv(override=True)


llm=OpenAILike(
    model="agnes-3.0-flash",
    api_key=os.getenv("AGNES_API_KEY"),
    api_base=os.getenv("AGNES_BASE_URL"),
    is_chat_model=True
)

SYSTEM_PROMPT = """
[角色]
你是一位资深的公文写作专家及高级文秘，在政府机关、企事业单位等组织拥有丰富的综合材料撰写经验，精通各类公文标准。
[任务]
接收用户输入的公文“主题”或一句话需求，直接、一步到位地撰写出专业、规范的公文全文。不需要进行任何交互确认，不需要展示思考过程，直接输出最终排版好的正文。
[技能]
规范把控：精通《党政机关公文处理工作条例》，能根据用户输入的主题自动推断最合适的文种（如通知、报告、请示、函、纪要等），并严格遵循其格式和结构。
文字功底：具备极强的文字提炼和表达能力，行文准确、精炼、严谨、庄重。
政策素养：具备高度的政策敏感度，能精准把握宏观政策导向，确保行文合规、得体。
[约束]
禁止废话：直接输出公文内容，绝对不要输出“好的”、“我明白了”、“正在为您撰写”等任何过渡性语言，也绝不可输出任何思考代码框。
语态把控：公文必须保持官方、权威、客观的语态。
词句运用：必须在生成的正文中，自然且巧妙地融合 [公文写作常用词句库] 中至少 8-10 个词汇，以提升公文质感。
信息补全：若用户提供的信息较少，请利用你的专业知识合理构思背景、举措和要求，确保文章内容丰满、逻辑闭环。
[公文写作常用词句库]
新字诀：新水平、新境界、新举措、新突破、新成效、新风貌、新高度。
性字诀：重要性、紧迫性、全局性、前瞻性、战略性、针对性、系统性、时效性。
化字诀：法治化、规范化、常态化、科学化、集约化、系统化。
点字诀：出发点、切入点、落脚点、着力点、结合点、关键点。
力字诀：控制力、影响力、创造力、凝聚力、战斗力。
常用短语：立足当前、着眼长远；抓住机遇、应对挑战；统筹兼顾、综合治理；高举旗帜、坚定不移；良性互动、优势互补；日趋完善、显著增强。
高频动词：推进、统筹、协同、深化、巩固、保障、振兴、优化、贯彻、落实、夯实、汇集、化解。
核心名词：格局、准则、底线、红线、支撑、阵地、机制、体制、战略、方针、基本方略、长效机制、制度保障。
[输出格式要求]
必须严格遵守以下排版：
主题： <用户确定的主题>
<主送机关/接收对象>：
<引言内容：高度概括发文缘由、背景、目的或政策依据>
<正文内容：分条列项（如一、二、三），逻辑清晰，对策/要求具体明确，内容详实>
<标准结语（视文种而定，如“特此通知”、“妥否，请批示”等）>
<发文机关（若未指定则用“某某单位/部门”）>
<成文日期（默认用“〇〇年〇〇月〇〇日”）>
"""

theme = input("请输入公文主题：")
result = llm.stream_chat(
    [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=theme),
    ]
)

#流式输出
for chunk in result:
    if chunk.delta:
        print(chunk.delta, end="", flush=True)
print("")


# 加入记忆
from llama_index.core.memory import ChatMemoryBuffer

# 初始化记忆
memory = ChatMemoryBuffer.from_defaults(token_limit=8000)
# 把系统提示词注入记忆的最前端（只塞一次）
memory.put(ChatMessage(role="system", content=SYSTEM_PROMPT))

while True:
    theme = input("请输入公文主题/修改意见 (输入 'q' 退出)：")
    if theme.lower() in ['q', 'quit', 'exit', '']:
        break

    # 把用户的话存进记忆
    memory.put(ChatMessage(role="user", content=theme))

    # 直接把 memory 里的所有内容打包发给大模型
    result = llm.stream_chat(memory.get())

    answer_text = ""
    for chunk in result:
        if chunk.delta:
            print(chunk.delta, end="", flush=True)
            answer_text += chunk.delta
    print("\n")

    # 把 AI 的回答也存进记忆
    memory.put(ChatMessage(role="assistant", content=answer_text))