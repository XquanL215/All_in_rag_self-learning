import os
from langchain_openai import ChatOpenAI

print("读取到的密钥：", os.getenv("AIHUBMIX_API_KEY"))

llm = ChatOpenAI(
    model="glm-4.7-flash-free",
    base_url="https://aihubmix.com/v1",
    api_key=os.getenv("AIHUBMIX_API_KEY")
)

res = llm.invoke("测试一下，你好")
print(res.content)