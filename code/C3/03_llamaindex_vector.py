from llama_index.core import VectorStoreIndex, Document, Settings,StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1. 配置全局嵌入模型
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

# 2. 创建示例文档
texts = [
    "张三是法外狂徒",
    "LlamaIndex是一个用于构建和查询私有或领域特定数据的框架。",
    "它提供了数据连接、索引和查询接口等工具。"
]
docs = [Document(text=t) for t in texts]

# 3. 创建索引并持久化到本地
index = VectorStoreIndex.from_documents(docs)
persist_path = "./llamaindex_index_store"
index.storage_context.persist(persist_dir=persist_path)
print(f"LlamaIndex 索引已保存至: {persist_path}")


#自我练习：新建一个代码文件实现对LlamaIndex存储数据的加载和相似性搜索。
# 读取本地持久化存储
storage_context = StorageContext.from_defaults(persist_dir=persist_path)
load_index = load_index_from_storage(storage_context)

# 初始化检索器，similarity_top_k=2 取相似度最高2条
retriever = load_index.as_retriever(similarity_top_k=2)
query_text = "LlamaIndex有什么功能？"
# 执行向量相似度检索
match_nodes = retriever.retrieve(query_text)

# 打印检索结果
print("========== 相似度检索结果 ==========")
for i, node in enumerate(match_nodes, start=1):
    print(f"【匹配片段{i}】相似度分数：{node.score:.4f}")
    print(f"原文内容：{node.text}\n")