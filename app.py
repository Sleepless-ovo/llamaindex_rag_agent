"""小智助手：刑法检索 / 天气查询 / 号码归属地的 Streamlit 聊天界面。

Agent 逻辑直接复用 code_1125/08_多功能rag_agent.py，此处只负责界面渲染与会话记忆。

运行（需在已装好 llama-index 全套依赖的环境里）：
    C:\\Users\\19911\\miniconda3\\envs\\llamaindex_env\\python.exe -m streamlit run app.py
"""

import asyncio
import importlib.util
import json
import os
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from llama_index.core.agent.workflow.workflow_events import ToolCall, ToolCallResult
from llama_index.core.memory import ChatMemoryBuffer

BASE_DIR = Path(__file__).resolve().parent
AGENT_DIR = BASE_DIR / "code_1125"
AGENT_SCRIPT = AGENT_DIR / "08_多功能rag_agent.py"

st.set_page_config(
    page_title="小智助手",
    page_icon=":material/gavel:",
    layout="centered",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
:root{
  --bg:#171310;
  --bg-deep:#120f0d;
  --surface:rgba(255,244,232,.035);
  --surface-2:rgba(255,244,232,.06);
  --line:rgba(244,232,218,.10);
  --line-strong:rgba(244,232,218,.18);
  --ink:#f4ede4;
  --ink-2:#d6c8b8;
  --muted:#9c8b7b;
  --accent:#e8964f;
  --accent-2:#f6bd86;
  --accent-soft:rgba(232,150,79,.13);
  --serif:"Instrument Serif","Playfair Display","Songti SC","Noto Serif SC","SimSun",serif;
  --sans:"Inter","Noto Sans SC","PingFang SC","Microsoft YaHei",sans-serif;
}

html, body, .stApp{font-family:var(--sans);}
.stApp{
  color:var(--ink);
  background:
    radial-gradient(640px 380px at 50% -8%, rgba(246,170,90,.20) 0%, rgba(246,170,90,0) 64%),
    radial-gradient(1200px 720px at 50% -30%, rgba(232,150,79,.10) 0%, rgba(232,150,79,0) 62%),
    radial-gradient(700px 460px at 90% 8%, rgba(120,58,28,.10) 0%, rgba(120,58,28,0) 66%),
    linear-gradient(180deg,#14100d 0%, #0d0a08 100%);
  background-attachment:fixed;
}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer{visibility:hidden;}
[data-testid="stToolbar"], [data-testid="stStatusWidget"], [data-testid="stDecoration"],
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"], .stDeployButton{
  display:none!important;
}
.block-container{max-width:820px;padding-top:2rem;padding-bottom:6rem;}

/* ---------- 页头 ---------- */
.xz-head{
  display:flex;align-items:center;justify-content:center;gap:16px;
  padding-bottom:8px;margin-bottom:10px;border-bottom:none;
}
.xz-seal{
  width:48px;height:48px;flex:0 0 48px;display:flex;align-items:center;justify-content:center;
  border-radius:50%;color:#22160e;
  background:radial-gradient(circle at 32% 28%, var(--accent-2) 0%, var(--accent) 46%, #b4602c 100%);
  font-family:var(--serif);font-size:22px;line-height:1;
  box-shadow:0 0 0 1px rgba(255,214,170,.35), 0 10px 30px rgba(232,150,79,.35);
}
.xz-head h1{
  margin:0;font-family:var(--serif);font-size:34px;font-weight:400;
  letter-spacing:.02em;color:var(--ink);
}
.xz-head p{margin:4px 0 0;font-size:11.5px;letter-spacing:.24em;color:var(--muted);}

/* ---------- 空状态 ---------- */
.xz-empty{
  margin:28px auto 12px;max-width:600px;padding:0;border:none;background:none;
  text-align:center;
}
.xz-empty::before{
  content:"";display:block;width:78px;height:78px;margin:0 auto 20px;border-radius:50%;
  background:radial-gradient(circle at 34% 30%, #ffd7a8 0%, var(--accent) 42%, rgba(160,74,32,.15) 72%, transparent 74%);
  box-shadow:0 26px 70px rgba(232,150,79,.28);
  filter:blur(.2px);
}
.xz-empty h2{
  margin:0 0 8px;font-family:var(--serif);font-size:34px;font-weight:400;
  letter-spacing:.01em;color:var(--ink);
}
.xz-empty p{margin:0 0 26px;font-size:13.5px;letter-spacing:.02em;color:var(--muted);}
.xz-empty ul{
  margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:10px;
  text-align:left;
}
.xz-empty li{
  padding:14px 18px;border:1px solid var(--line);border-radius:14px;
  background:linear-gradient(180deg, rgba(255,244,232,.05) 0%, rgba(255,244,232,.02) 100%);
  color:var(--ink-2);font-size:14px;line-height:1.5;
  transition:border-color .2s ease, background .2s ease, transform .2s ease;
}
.xz-empty li:hover{
  border-color:rgba(232,150,79,.42);
  background:linear-gradient(180deg, rgba(232,150,79,.10) 0%, rgba(232,150,79,.03) 100%);
  transform:translateY(-1px);
}

/* ---------- 对话气泡 ---------- */
[data-testid="stChatMessage"]{
  background:linear-gradient(180deg, rgba(255,244,232,.055) 0%, rgba(255,244,232,.025) 100%);
  border:1px solid var(--line);
  border-radius:18px;
  padding:16px 18px;
  margin-bottom:12px;
  box-shadow:0 18px 40px rgba(0,0,0,.22);
  backdrop-filter:blur(6px);
  animation:xz-rise .28s ease-out both;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  background:linear-gradient(180deg, rgba(232,150,79,.16) 0%, rgba(232,150,79,.06) 100%);
  border-color:rgba(232,150,79,.28);
}
@keyframes xz-rise{
  from{opacity:0;transform:translateY(8px);}
  to{opacity:1;transform:none;}
}
[data-testid="stChatMessageAvatarAssistant"]{
  background:radial-gradient(circle at 32% 28%, var(--accent-2) 0%, var(--accent) 52%, #a9572a 100%)!important;
  color:#24160c!important;border:none!important;border-radius:50%!important;
  box-shadow:0 6px 18px rgba(232,150,79,.35);
}
[data-testid="stChatMessageAvatarUser"]{
  background:rgba(255,244,232,.10)!important;color:var(--ink)!important;
  border:1px solid var(--line-strong)!important;border-radius:50%!important;
}
[data-testid="stChatMessageContent"]{
  color:var(--ink);font-size:15px;line-height:1.82;
}
[data-testid="stChatMessageContent"] p{font-size:15px;line-height:1.82;}
[data-testid="stChatMessageContent"] strong{color:#fff4e7;}
[data-testid="stChatMessageContent"] code{
  background:rgba(232,150,79,.14);color:var(--accent-2);border-radius:5px;padding:1px 5px;
}
[data-testid="stChatMessageContent"] a{color:var(--accent-2);}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{
  color:var(--muted)!important;font-size:11.5px;letter-spacing:.06em;
}

/* ---------- 输入框 ---------- */
[data-testid="stBottom"] > div{
  background:linear-gradient(180deg, rgba(13,10,8,0) 0%, rgba(13,10,8,.90) 28%, #0d0a08 55%);
  padding-top:20px;
  backdrop-filter:blur(4px);
}
[data-testid="stChatInput"]{
  background:linear-gradient(180deg, rgba(255,244,232,.07) 0%, rgba(255,244,232,.035) 100%);
  border:1px solid var(--line-strong);
  border-radius:999px;
  box-shadow:0 18px 50px rgba(0,0,0,.40), 0 0 0 1px rgba(232,150,79,.06) inset;
  padding:6px 8px 6px 18px;
}
[data-testid="stChatInput"]:focus-within{
  border-color:rgba(232,150,79,.55);
  box-shadow:0 18px 50px rgba(0,0,0,.45), 0 0 0 3px rgba(232,150,79,.12);
}
[data-testid="stChatInput"] textarea{
  background:transparent!important;color:var(--ink)!important;font-size:15px;
}
[data-testid="stChatInput"] div,
[data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="base-input"]{
  background:transparent!important;
}
[data-testid="stChatInput"] textarea::placeholder{color:var(--muted)!important;}
[data-testid="stChatInput"] button{
  background:radial-gradient(circle at 32% 28%, var(--accent-2) 0%, var(--accent) 55%, #b4602c 100%);
  color:#24160c;border-radius:50%;width:38px;height:38px;
  box-shadow:0 6px 18px rgba(232,150,79,.35);
}
[data-testid="stChatInput"] button:hover{filter:brightness(1.06);}

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"]{
  background:
    radial-gradient(420px 260px at 50% -6%, rgba(232,150,79,.16) 0%, rgba(232,150,79,0) 70%),
    linear-gradient(180deg,#1b1612 0%, #14110e 100%);
  border-right:1px solid var(--line);
}
[data-testid="stSidebar"] *{color:var(--ink-2);}
.xz-side{display:flex;align-items:center;gap:12px;margin:6px 0 26px;}
.xz-side .xz-seal{width:38px;height:38px;flex:0 0 38px;font-size:17px;}
.xz-side strong{display:block;font-family:var(--serif);font-size:18px;font-weight:400;letter-spacing:.03em;color:var(--ink);}
.xz-side small{font-size:9.5px;letter-spacing:.22em;color:var(--muted);}
.xz-label{
  margin:0 0 10px;font-size:10px;letter-spacing:.24em;color:#b9a897;text-transform:uppercase;
}
.xz-caps{margin:0 0 24px;padding:0;list-style:none;font-size:13px;color:var(--ink-2);}
.xz-caps li{display:flex;align-items:center;gap:9px;padding:8px 0;border-bottom:1px solid var(--line);}
.xz-caps li:last-child{border-bottom:none;}
.xz-caps i{width:5px;height:5px;border-radius:50%;background:var(--accent);box-shadow:0 0 8px rgba(232,150,79,.8);}
.xz-note{margin-top:12px;font-size:11px;line-height:1.7;color:#a9988a;}
[data-testid="stSidebar"] .stButton>button{
  width:100%;border-radius:999px;padding:.55rem .9rem;font-size:13px;
  border:1px solid rgba(232,150,79,.38);background:rgba(232,150,79,.06);color:var(--accent-2);
  transition:all .18s ease;
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:var(--accent);color:#24160c;border-color:var(--accent);
  box-shadow:0 8px 24px rgba(232,150,79,.28);
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] label{color:var(--muted);font-size:11px;}
[data-testid="stSidebar"] div[data-baseweb="select"] > div{
  background:rgba(255,244,232,.05);border:1px solid var(--line);border-radius:12px;
  color:var(--ink);min-height:40px;
}
[data-testid="stExpander"]{
  border:1px solid var(--line)!important;
  border-radius:14px!important;
  background:rgba(255,244,232,.03)!important;
  overflow:hidden;
}
[data-testid="stExpander"] details{border:none!important;background:transparent!important;}
[data-testid="stExpander"] summary{
  background:#211a14!important;
  color:var(--ink)!important;font-size:12.5px;
  border-radius:0!important;
}
[data-testid="stExpander"] summary:hover{background:#2a2119!important;}
[data-testid="stExpander"] summary *,
[data-testid="stExpander"] summary p{color:var(--ink)!important;}
[data-testid="stExpander"] [data-testid="stExpanderDetails"]{
  background:transparent!important;border-top:1px solid var(--line)!important;
}
[data-testid="stExpander"] pre{background:rgba(0,0,0,.32);border-radius:10px;}
[data-testid="stSidebar"] [data-testid="stExpander"]{
  border:1px solid var(--line);border-radius:12px;background:rgba(255,244,232,.03);
  margin-bottom:8px;
}
[data-testid="stSidebar"] [data-testid="stExpander"],
[data-testid="stSidebar"] [data-testid="stExpander"] details{
  background:#1a1511!important;border-color:var(--line)!important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderHeader"]{
  background:#211a14!important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary *,
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderHeader"] *{
  color:var(--ink)!important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{
  color:var(--muted)!important;font-size:11px;
}

/* ---------- 其他 ---------- */
[data-testid="stSpinner"], [data-testid="stCacheSpinner"]{
  background:rgba(255,244,232,.04)!important;
  border:1px solid var(--line)!important;
  border-radius:12px!important;
  padding:10px 14px!important;
  color:var(--ink-2)!important;
}
[data-testid="stSpinner"] > div, [data-testid="stCacheSpinner"] > div{
  border:none!important;background:transparent!important;
}
[data-testid="stSpinner"] p, [data-testid="stCacheSpinner"] p{color:var(--muted)!important;}
[data-testid="stSpinner"] svg, [data-testid="stCacheSpinner"] svg{color:var(--accent)!important;}
[data-testid="stAlert"]{
  background:rgba(232,150,79,.08);border:1px solid rgba(232,150,79,.22);
  border-radius:14px;color:var(--ink-2);
}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:transparent;}
::-webkit-scrollbar-thumb{background:rgba(244,232,218,.14);border-radius:8px;}
::-webkit-scrollbar-thumb:hover{background:rgba(244,232,218,.24);}
</style>
"""

HEADER = """
<div class="xz-head" translate="no">
  <div class="xz-seal">小</div>
  <div>
    <h1>小智助手</h1>
    <p>刑法检索 · 天气查询 · 号码归属地</p>
  </div>
</div>
"""

EMPTY_STATE = """
<div class="xz-empty" translate="no">
  <h2>今天想问点什么？</h2>
  <p>小智会先判断要不要查资料，再给出带出处的回答。</p>
  <ul>
    <li>盗窃罪的量刑标准是什么？</li>
    <li>杭州今天天气怎么样？</li>
    <li>13800138000 的归属地是哪里？</li>
  </ul>
</div>
"""

# Streamlit 自带的 index.html 不在仓库里，无法直接改 <html>；
# 这里用一个 0 高度的组件 iframe（同源、allow-same-origin）给父页面打标记，
# 阻止浏览器翻译插件把文本节点包成 <font>，从而避免 React removeChild 崩溃。
NOTRANSLATE_JS = """
<script>
(function () {
  var d = window.parent.document;
  d.documentElement.setAttribute('translate', 'no');
  d.documentElement.classList.add('notranslate');
  if (d.body) { d.body.classList.add('notranslate'); }
  var root = d.getElementById('root');
  if (root) { root.classList.add('notranslate'); }
  if (!d.querySelector('meta[name="google"][content="notranslate"]')) {
    var m = d.createElement('meta');
    m.setAttribute('name', 'google');
    m.setAttribute('content', 'notranslate');
    d.head.appendChild(m);
  }
})();
</script>
"""


@st.cache_resource(show_spinner="正在加载刑法向量库与助手…")
def load_agent(script_mtime: float):
    """导入 code_1125 的 agent 模块，模块级初始化只执行一次。

    script_mtime 只用于让缓存随 agent 脚本改动失效。
    """
    if not AGENT_SCRIPT.is_file():
        raise FileNotFoundError(f"未找到 agent 脚本：{AGENT_SCRIPT}")

    # 原脚本用相对路径 vector_store/... 打开 Chroma，导入期间切到脚本所在目录
    previous_cwd = os.getcwd()
    os.chdir(AGENT_DIR)
    try:
        spec = importlib.util.spec_from_file_location("xiaozhi_agent", AGENT_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.chdir(previous_cwd)
    return module


def new_memory() -> ChatMemoryBuffer:
    return ChatMemoryBuffer(token_limit=10000)


async def run_agent(agent, memory: ChatMemoryBuffer, prompt: str):
    """跑完一轮 agent，返回终态答案、耗时与工具调用明细。

    AgentStream.delta 里混着 ReAct 的 Thought / Action / Action Input，
    直接渲染就会把思考日志写进气泡；终态答案在 handler 的结果里，
    其 content 已剔除 ThinkingBlock，只保留最终回答。
    """
    started = time.time()
    handler = agent.run(prompt, memory=memory, max_iterations=5)
    pending = {}
    stats = []
    async for event in handler.stream_events():
        if isinstance(event, ToolCall):
            pending[event.tool_id] = (
                event.tool_name,
                getattr(event, "tool_kwargs", {}) or {},
                time.time(),
            )
        elif isinstance(event, ToolCallResult):
            name, args, call_started = pending.pop(
                event.tool_id, (event.tool_name, {}, time.time())
            )
            stats.append(
                {
                    "tool": name,
                    "args": args,
                    "seconds": time.time() - call_started,
                    "error": bool(getattr(event.tool_output, "is_error", False)),
                }
            )
    try:
        result = await handler
        answer = (result.response.content or "").strip()
        error = ""
    except Exception as exc:
        answer = ""
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.time() - started
    print(f"[timing] {elapsed:.2f}s | {prompt[:40]}", flush=True)
    return answer, elapsed, stats, error


def typewriter(text: str, step: int = 2, delay: float = 0.015):
    """把终态答案按小块回放，保留流式观感。"""
    for start in range(0, len(text), step):
        yield text[start : start + step]
        time.sleep(delay)


st.markdown(CSS, unsafe_allow_html=True)
components.html(NOTRANSLATE_JS, height=0)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory" not in st.session_state:
    st.session_state.memory = new_memory()
if "tool_history" not in st.session_state:
    st.session_state.tool_history = []

with st.sidebar:
    st.markdown(
        """
        <div class="xz-side" translate="no">
          <div class="xz-seal">小</div>
          <div>
            <strong>小智助手</strong>
            <small>MULTI-TOOL AGENT</small>
          </div>
        </div>
        <p class="xz-label">可调用能力</p>
        <ul class="xz-caps">
          <li><i></i>刑法条文检索</li>
          <li><i></i>城市天气查询</li>
          <li><i></i>手机号归属地</li>
        </ul>
        """,
        unsafe_allow_html=True,
    )
    if st.button("清空聊天记录", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory = new_memory()
        st.session_state.tool_history = []
        st.rerun()
    st.markdown(
        '<p class="xz-note">对话记忆只保存在当前浏览器会话中，清空后无法恢复。</p>',
        unsafe_allow_html=True,
    )

st.markdown(HEADER, unsafe_allow_html=True)

try:
    agent_module = load_agent(AGENT_SCRIPT.stat().st_mtime)
    agent = agent_module.agent
except Exception as exc:  # 初始化失败时给出可读提示，而不是整页 traceback
    st.error(f"助手初始化失败：{exc}")
    st.stop()

if not st.session_state.messages:
    st.markdown(EMPTY_STATE, unsafe_allow_html=True)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("输入问题，小智来查…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer = ""
        elapsed = 0.0
        tool_stats = []
        error = ""
        try:
            with st.spinner("小智正在思考…"):
                answer, elapsed, tool_stats, error = asyncio.run(
                    run_agent(agent, st.session_state.memory, prompt)
                )
            st.session_state.tool_history.append(
                {
                    "prompt": prompt,
                    "elapsed": elapsed,
                    "tools": tool_stats,
                    "error": error,
                }
            )
            st.session_state["tool_round"] = (
                f"{len(st.session_state.tool_history)}. {prompt[:16]}"
            )
            # 逐字回放终态答案；页面已打上 translate="no"，
            # 避免翻译插件改写 DOM 触发 React removeChild。
            if error:
                st.error(f"回答失败：{error}")
            elif answer:
                st.write_stream(typewriter(answer))
                st.caption(f"用时 {elapsed:.1f} 秒")
            else:
                st.warning("这次没有拿到回答，请再试一次。")
            if any(t["tool"] == "query_engine_tool" for t in tool_stats):
                with st.expander("检索诊断（本轮）"):
                    try:
                        st.caption(f"索引：{agent_module.DB_DIR}")
                        st.caption(f"chunk 数：{agent_module.collection.count()}")
                        nodes = agent_module.index.as_retriever(
                            similarity_top_k=3
                        ).retrieve(prompt)
                        st.caption(f"召回 {len(nodes)} 条")
                        for node in nodes:
                            score = getattr(node, "score", None)
                            score_text = (
                                f"{score:.3f}"
                                if isinstance(score, (int, float))
                                else "n/a"
                            )
                            st.write(
                                f"第 {node.metadata.get('source')} 页 · score {score_text}"
                            )
                    except Exception as exc:
                        st.error(f"检索诊断失败：{exc}")
        except Exception as exc:
            st.error(f"回答失败：{exc}")

    if answer:
        st.session_state.messages.append({"role": "assistant", "content": answer})

with st.sidebar:
    st.markdown('<p class="xz-label">工具使用监控</p>', unsafe_allow_html=True)
    history = st.session_state.get("tool_history", [])
    if not history:
        st.markdown('<p class="xz-note">还没有调用记录。</p>', unsafe_allow_html=True)
    else:
        labels = [f"{i + 1}. {item['prompt'][:16]}" for i, item in enumerate(history)]
        if st.session_state.get("tool_round") not in labels:
            st.session_state["tool_round"] = labels[-1]
        choice = st.selectbox(
            "查看轮次", labels, key="tool_round", label_visibility="collapsed"
        )
        item = history[labels.index(choice)]
        note = f"总耗时 {item['elapsed']:.1f}s"
        if item.get("error"):
            note += " · 失败"
        st.caption(note)
        if item.get("error"):
            st.caption(item["error"][:120])
        if item["tools"]:
            for idx, tool in enumerate(item["tools"]):
                with st.expander(f"{idx + 1}. {tool['tool']} · {tool['seconds']:.2f}s"):
                    st.code(
                        json.dumps(tool.get("args", {}), ensure_ascii=False, default=str),
                        language="json",
                    )
        else:
            st.caption("本轮没有调用工具")
