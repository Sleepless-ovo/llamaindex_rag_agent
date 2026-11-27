"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/25 09:16
@Desc    : 
@Version : 1.0
"""

from llama_index.readers.file import PyMuPDFReader
from llama_index.core import Settings,VectorStoreIndex,StorageContext
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import os
from dotenv import load_dotenv
load_dotenv(override=True)
import chromadb

# 1、加载数据
reader = PyMuPDFReader()

documents = reader.load_data('data/中华人民共和国刑法（2023年修正）.pdf')
# print(documents)

# 2、进行切块
Settings.chunk_size=512
Settings.chunk_overlap=50

# 3、向量化
Settings.embed_model = OpenAILikeEmbedding(
    model_name=os.getenv("EMBED_MODEL"),
    api_key=os.getenv("BAAI_API_KEY"),
    api_base=os.getenv("BAAI_BASE_URL")
)

# 4、将向量入库
# 1) 创建数据库
client = chromadb.PersistentClient('vector_store/embedding_db_xingfa')
# 2) 创建集合
collection = client.get_or_create_collection('xingfa')
# 3) 将向量入库
vector_store = ChromaVectorStore(collection)
# 4)创建存储上下文
storage_context = StorageContext.from_defaults(vector_store=vector_store)
# 5)入库并获取索引
index = VectorStoreIndex.from_documents(documents,storage_context=storage_context)

print("向量入库成功")
print("构建向量总数为: ",collection.count())


