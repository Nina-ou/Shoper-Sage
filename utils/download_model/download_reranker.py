# from modelscope.hub.snapshot_download import snapshot_download
#
# local_dir = r"D:\user\modelscope_cache\models\rerank"
#
# model_dir = snapshot_download(
#     model_id="BAAI/bge-reranker-large",
#     local_dir=local_dir,
# )
#
# print("下载完成，模型目录：", model_dir)

from modelscope.hub.snapshot_download import snapshot_download

local_dir = r"D:\user\modelscope_cache\models\rerank_base"
model_dir = snapshot_download(
    model_id="BAAI/bge-reranker-base",
    local_dir=local_dir,
)
print("下载完成，模型目录：", model_dir)
