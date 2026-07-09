import os
# os.environ['HF_ENDPOINT']='https://hf-mirror.com'
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings 
#Settings：全局全局配置类，统一设置大模型 LLM、嵌入模型 Embedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

#自动读取项目下.env文件，把里面配置的键值对加载到系统环境变量，后面os.getenv("DEEPSEEK_API_KEY")才能拿到密钥。
load_dotenv()

# 使用 AIHubmix
# Settings.llm = OpenAILike(
#     model="glm-4.7-flash-free",
#     api_key=os.getenv("DEEPSEEK_API_KEY"),
#     api_base="https://aihubmix.com/v1",
#     is_chat_model=True
# )

Settings.llm = OpenAILike(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    api_base="https://api.deepseek.com/beta"
)

#配置文本嵌入模型（向量化模型）
#1. BGE-small-zh-v1.5：国内常用轻量中文向量模型，把文档、问题转换成数字向量，用于相似度匹配检索
#2. 全局配置embed_model：后续所有文档、查询文本的向量化都用这个模型，本地下载运行，不消耗大模型 token
#3. 优点：检索效果好、体积小、CPU 也能跑，中文适配优秀
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

#读取本地文档
docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()

#构建向量索引：调用上面配置的bge-small嵌入模型，把每一块文本转为向量
index = VectorStoreIndex.from_documents(docs)

#检索问答引擎，完整 RAG 执行链路封装：用户提问 → 问题向量化
#1. 在向量索引里检索和问题最相似的文档片段
#2. 把【检索到的文档上下文 + 用户问题】拼接成 Prompt 发给 DeepSeek 大模型
#3. 大模型基于提供的文档内容回答，不会随意编造
query_engine = index.as_query_engine()

#打印引擎内置提示词模板，用来调试 Prompt、自定义回答格式
print(query_engine.get_prompts())

print(query_engine.query("文中举了哪些例子?"))

