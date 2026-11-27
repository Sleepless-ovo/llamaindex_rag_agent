"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 16:47
@Desc    : 
@Version : 1.0
"""

from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.readers.file import PyMuPDFReader
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
import os
from dotenv import load_dotenv
load_dotenv(override=True)
from llama_index.core import Settings, VectorStoreIndex, StorageContext
import chromadb

Settings.embed_model = OpenAILikeEmbedding(
    model_name="BAAI/bge-m3",  # 智源向量模型:bge-m3
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL")
    # embed_batch_size=10  # 每次请求10个向量(qwen模型需要设置)
)

# 1.加载文章
reader = PyMuPDFReader()
documents = reader.load_data('data/670914785-麦当劳工作手册DOC.pdf')

# 2.进行切块
Settings.chunk_size=512
Settings.chunk_overlap=50

# 3.将向量入库
# 创建数据库
client = chromadb.PersistentClient(path="./vector_store/embedding_db002")
# 创建集合
collection = client.get_or_create_collection('test002')
# 将向量入库
vector_store = ChromaVectorStore(collection)
# 创建存储上下文
storage_context = StorageContext.from_defaults(vector_store=vector_store)
# 入库并获取索引
index = VectorStoreIndex.from_documents(documents,storage_context=storage_context)

print("向量入库完成")
print("构建向量总数为：",collection.count())
























