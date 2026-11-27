"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/11/24 15:30
@Desc    : 
@Version : 1.0
"""

from llama_index.core import Settings
from llama_index.readers.file import PyMuPDFReader
from llama_index.core.node_parser import SentenceSplitter

# from llama_index.core import SimpleDirectoryReader
# reader = SimpleDirectoryReader("./data") # 读取所有文件
# reader = SimpleDirectoryReader(input_files=['data/民法典.docx'])  # 读取指定文件
# documents = reader.load_data()
# print(documents)

# 1.加载文章
reader = PyMuPDFReader()
documents = reader.load_data("./data/670914785-麦当劳工作手册DOC.pdf")
print(documents)


# 2.进行切块
Settings.chunk_size = 512
Settings.chunk_overlap = 50
#Splitter 句子切分器
node_parser = SentenceSplitter(
    chunk_size=Settings.chunk_size,
    chunk_overlap=Settings.chunk_overlap,
)

# 3.将文档分块
nodes = node_parser.get_nodes_from_documents(documents)
# print(nodes)
print("原始文档数量：",len(documents))
print("切分后的分块数量：",len(nodes))








