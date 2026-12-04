import time
import sys

from processor.query_processor.nodes.node_search_embedding import node_search_embedding
from processor.query_processor.nodes.node_search_embedding_hyde import node_search_embedding_hyde
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_running_task, add_done_task
from common.logging.logger import logger, node_log, step_log


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    """
      获取核心参数并且校验
    :param state:
    :return:
    """
    # 1. 获取参数
    embedding_chunks = state.get("embedding_chunks")
    hyde_embedding_chunks = state.get("hyde_embedding_chunks")
    # 2. 非空校验
    if (not embedding_chunks) or (not hyde_embedding_chunks):
        logger.error(f"embedding_chunks或者hyde_embedding_chunks为空,业务无法继续,提前终止!")
        raise ValueError(f"embedding_chunks或者hyde_embedding_chunks为空,业务无法继续,提前终止!")
    # 3. 返回结果
    return embedding_chunks, hyde_embedding_chunks

@step_log("step_2_use_rrf_rank")
def step_2_use_rrf_rank(data_list: list[tuple[float, list]], k: int = 60):
    # 定义用于存放chunk对应的得分字典
    score_dict: dict[str, float] = {}
    # 定义用于存放chunk的字典
    chunk_dict: dict[str, dict] = {}
    # 双层循环 外层循环将每路数据遍历处理  内层循环遍历每路数据上的chunk
    for weight, chunks in data_list:
        # weight是当前路的权重，chunks是当前路已经排好序的chunk列表
        for rank, chunk in enumerate(chunks, start=1):
            # 计算当前chunk的得分  权重+rrf
            rrf_score = weight * (1/k + rank)
            # 获取chunk_id
            chunk_id = chunk.get("chunk_id")
            # 将得分放到score_list中
            score_dict[chunk_id] = score_dict.get(chunk_id, 0.0) + rrf_score
            # 将chunk放到chunk_dict中
            chunk_dict[chunk_id] = chunk

    # 定义一个列表，用于存放返回的结果
    rrf_chunks: list[dict] = []
    for chunk_id, chunk in chunk_dict.items():
        chunk["score"] = score_dict.get(chunk_id, 0.0)
        rrf_chunks.append(chunk)

    # rrf_chunks进行排名
    logger.debug(f"排序之前,长度:{len(rrf_chunks)},内容: {rrf_chunks}")
    rrf_chunks.sort(key=lambda x: x.get("score"), reverse=True)
    logger.debug(f"排序之后,长度:{len(rrf_chunks)},内容: {rrf_chunks}")
    # 截取分最高的top
    # 假设 top5
    # node_rrf top 5
    # 问题 top5
    rrf_chunks = rrf_chunks[:5]
    return rrf_chunks

@node_log("node_rrf")
def node_rrf(state: QueryGraphState):
    """
    节点功能：Reciprocal Rank Fusion
    将多路召回的结果（向量、HyDE、Web、KG）进行加权融合排序。
    """

    # TODO 1.添加节点到运行时列表
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # TODO 2.从状态中获取数据并进行校验
    embedding_chunks, hyde_embedding_chunks = step_1_validate_and_get_data(state)
    # TODO 3.将向量检索的两路结果加上权重放到一个大的列表中
    # 提前配置好了每一路的权重
    data_list: list[tuple[float, list]] = [
        (0.5, embedding_chunks),
        (0.5, hyde_embedding_chunks)
    ]
    # TODO 4.实现 权重 + rrf融合算法
    rrf_chunks = step_2_use_rrf_rank(data_list)
    # TODO 5.更新状态
    state["rrf_chunks"] = rrf_chunks
    # TODO 6.添加节点到已完成列表
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {
        "rrf_chunks": rrf_chunks
    }

if __name__ == "__main__":
    mock_state = {
        "session_id": "test_rrf_session",
        "is_stream": False,
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤是什么？",
        "item_names": ["HAK 180 烫金机"],
    }

    emb_res = node_search_embedding(mock_state)
    hyde_res = node_search_embedding_hyde(mock_state)
    mock_state["embedding_chunks"] = emb_res.get("embedding_chunks") or []
    mock_state["hyde_embedding_chunks"] = hyde_res.get("hyde_embedding_chunks") or []

    result = node_rrf(mock_state)
    print(result)