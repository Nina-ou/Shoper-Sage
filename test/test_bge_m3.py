# import os
#
# # 正确路径
# model_path = r"D:\360Downloads\PyCharm 2026.1.4\Project\Langchain1\rag\assets\models\bge-m3"
# print("路径：", model_path)
# print("是否存在：", os.path.isdir(model_path))
# print("目录里的文件：", os.listdir(model_path))
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

model_path = r"D:\360Downloads\PyCharm 2026.1.4\Project\Langchain1\rag\assets\models\bge-m3"
print("加载BGE-M3：", model_path)

ef = BGEM3EmbeddingFunction(
    model_name_or_path=model_path,
    use_fp16=True,
    # device="cpu"
)

res = ef(["华为Mate60 Pro"])
print("dense shape:", len(res["dense"][0]))
print("sparse:", res["sparse"][0])
print("✅ 向量化成功")