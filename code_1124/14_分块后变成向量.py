"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 16:02
@Desc    : 
@Version : 1.0
"""

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PyMuPDFReader
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from llama_index.core import Settings

embedding_model=OpenAILikeEmbedding(
    model_name="BAAI/bge-m3",  # bge-m3
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL")
)

# 1、加载文章
reader = PyMuPDFReader()
documents=reader.load_data('data/670914785-麦当劳工作手册DOC.pdf')
# print(documents)

# 2、进行切块
Settings.chunk_size=512
Settings.chunk_overlap=50
# Splitter 句子切分器
node_parser=SentenceSplitter(
    chunk_size=Settings.chunk_size,
    chunk_overlap=Settings.chunk_overlap,
)

nodes = node_parser.get_nodes_from_documents(documents)  #将文档分块
# print(nodes)
print("原始文档数量：",len(documents))
print("切分后的分块数量：",len(nodes))

for node in nodes[:3]:
    # print(node.get_text())
    result=embedding_model.get_text_embedding(node.get_text())  #将文本变成向量
    print("向量的维度为：",len(result))
    print(result)
    print("----------------")
