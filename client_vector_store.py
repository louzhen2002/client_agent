"""查询客服手册，回答用户提出的问题。
    - 拆分客服手册为文本片段
    - 创建 embedding 和 vectorstore，把文本片段向量化并存入数据库
"""
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_huggingface.embeddings import HuggingFaceEmbeddings


_vector_store: Optional[InMemoryVectorStore] = None


def get_client_vector()->InMemoryVectorStore:
    global _vector_store

    if _vector_store is None:
        # 计算文档所在路径
        project_path = Path(__file__).resolve().parent
        res_path = project_path / "innerdoc"

        # 读取并拆解文档
        loader = Docx2txtLoader(res_path / "不器智能客服手册.docx")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=20)
        docs = loader.load_and_split(text_splitter)

        # 用 embedding 和 vector_store 做一个向量数据库
        embedding = HuggingFaceEmbeddings(model_name="BAAI/bge-large-zh-v1.5", model_kwargs = {"device": "cuda"})
        _vector_store = InMemoryVectorStore(embedding)
        _vector_store.add_documents(docs)

    return _vector_store
