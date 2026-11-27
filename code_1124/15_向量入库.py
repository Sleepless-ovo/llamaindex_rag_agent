"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 16:15
@Desc    : 
@Version : 1.0
"""
import chromadb  # 非关系型数据库(没有表的概念)，而是集合的概念

# 创建数据库
client = chromadb.PersistentClient(path="./vector_store/embedding_db001")
# 创建集合
collection = client.get_or_create_collection('test001')

# 将向量入库
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PyMuPDFReader
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from llama_index.core import Settings

Settings.embedding_model=OpenAILikeEmbedding(
    model_name="BAAI/bge-m3",  # bge-m3
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL")
)

#1、加载文章
reader=PyMuPDFReader()
documents=reader.load_data('data/670914785-麦当劳工作手册DOC.pdf')
# print(documents)

#2、进行切块
Settings.chunk_size=512
Settings.chunk_overlap=50
#Splitter 句子切分器
node_parser=SentenceSplitter(
    chunk_size=Settings.chunk_size,
    chunk_overlap=Settings.chunk_overlap,
)

nodes = node_parser.get_nodes_from_documents(documents)  #将文档分块
# print(nodes)
print("原始文档数量：",len(documents))
print("切分后的分块数量：",len(nodes))

for node in nodes[:3]:
    text = node.get_text()
    # 生成单个向量
    result = embedding_model.get_text_embedding(text)

    # 存入 Chroma（注意 embeddings 要包一层 []）
    collection.add(
        embeddings=[result],  # 注意这里加了中括号
        documents=[text],  # 建议把原文也存进去，方便以后检索
        ids=[node.node_id]
    )
print("单条向量入库成功")

# # 1. 提取所有文本和 ID
# all_texts = [node.get_text() for node in nodes]
# all_ids = [node.node_id for node in nodes]
#
# # 2. 批量请求 Embedding（这是 LlamaIndex 的核心优势）
# # 注意：这里用的是 get_text_embedding_batch
# all_embeddings = embedding_model.get_text_embedding_batch(all_texts)
#
# # 3. 一次性存入 Chroma
# collection.add(
#     embeddings=all_embeddings,
#     documents=all_texts,
#     ids=all_ids
# )
# print(f"成功将 {len(nodes)} 个节点批量入库！")