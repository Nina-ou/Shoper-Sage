import time
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy.sql.functions import char_length

from common.logging.logger import node_log, logger, step_log
from processor.query_processor import state
from processor.query_processor.state import QueryGraphState
from utils.lm.lm_utils import get_llm_client
from utils.lm.reranker_utils import compute_token_number, get_reranker_model
from utils.load_prompt import load_prompt
from utils.task_utils import add_running_task, add_done_task

load_dotenv()

# -----------------------------
# Rerank / TopK 全局常量（不从 state 读取）
# -----------------------------
# 动态 TopK 硬上限：最多取前 N 条（<=10）
RERANK_MAX_TOPK: int = 10
# 最小 TopK：至少保留前 N 条（>=1，且 <= RERANK_MAX_TOPK）
RERANK_MIN_TOPK: int = 1
# 断崖阈值（相对）
RERANK_GAP_RATIO: float = 0.25
# 断崖阈值（绝对）
RERANK_GAP_ABS: float = 0.5

RERANK_MAX_INPUT_TOKENS: int = 512  # reranker模型的上下窗口
RERANK_SUMMARY_CHAR_RATIO: float = 1.3  # 经验值! 算token -> 字符串
RERANK_MIN_SUMMARY_CHARS: int = 50  # 最低压缩的字符数量

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    # 从状态中获取网络搜索的切片
    web_search_docs = state.get("web_search_docs")
    # 从状态中获取rrf融合后的切片
    rrf_chunks = state.get("rrf_chunks")
    # 获取重写后问题
    rewritten_query = state.get("rewritten_query")

    return web_search_docs, rrf_chunks, rewritten_query

@step_log("step_2_merge_rrf_and_web")
def step_2_merge_rrf_and_web(rrf_chunks, web_search_docs):
    """
    :param rrf_chunks:        rrf融合后的结果   [{chunk_id}]},{}...]
    :param web_search_docs:   网络搜索的结果
    :return: [{"text":答案},{"score":xx},{"type":xx},{"url":xx}...]
    """
    # 定义一个列表，接收返回的结构
    merged_list = []
    # 遍历rrf融合结果
    for chunk in rrf_chunks:
        merged_list.append({
            "title": chunk.get("title"),
            "text": chunk.get("snippet"),
            "score": 0.0,
            "type": "milvus",
            "url": " ",
        })
        logger.info(f"【merge milvus原始chunk】{chunk}")
    # 遍历网络搜索结果
    for doc in web_search_docs:
        merged_list.append({
            "title": doc.get("title"),
            "text": doc.get("content"),
            "score": 0.0,
            "type": "web",
            "url": doc.get("url"),
        })
        logger.info(f"【merge web原始doc】{doc}")
    logger.info(f"完成两路{len(rrf_chunks)}:{len(web_search_docs)}数据融合,融合后的数量:{len(merged_list)}")
    merged_list = [item for item in merged_list if isinstance(item, dict)]
    logger.info(f"【merge融合后merged_list】长度={len(merged_list)}, 内容: {merged_list}")
    return merged_list

@step_log("step_3_create_question_answer_pair")
def step_3_create_question_answer_pair(merged_list: list[dict], rewritten_query: str) -> list[list[str]]:
    """
    封装问题-答案对 判断答案和问题是否超长，不超长就输出，超长就调用模型进行压缩
    :param merged_list:      合并后的列表
    :param rewritten_query:  问题
    :return:                 [[问，答],[问，答],[],[]]
    """

    # 定义列表，用于接收返回的数据
    question_answer_pair: list[list[str]] = []

    # 计算问题的token数量
    question_token_len = compute_token_number(rewritten_query)
    # 对merged_list进行遍历，获取每一个答案
    for chunk in merged_list:
        # 获取答案
        answer = chunk.get("text")
        # 计算答案的token数量
        answer_token_len = compute_token_number(answer)
        # 判断答案是否超长
        # 514 - 2 - 4 = 508 问题 + 答案
        # 答案 > 总长度 - 4 - 问题长度: 满足触发压缩
        if answer_token_len > (RERANK_MAX_INPUT_TOKENS - 4 - question_token_len):
            # 超长了，需要进行压缩
            # 压缩后的字符长度
            # token数量 - 字符长度  1.3 经验之谈
            char_length = max(int((RERANK_MAX_INPUT_TOKENS - 4 - question_token_len)/RERANK_SUMMARY_CHAR_RATIO), RERANK_MIN_SUMMARY_CHARS)
            # 获取模型对象
            llm_model = get_llm_client()
            # 拼接提示词
            prompt_text = load_prompt("rerank_text_refine", question=rewritten_query, answer=answer, limit=char_length)

            # 封装消息
            message = HumanMessage(content=prompt_text)
            # 封装调用链
            chains = llm_model | StrOutputParser()
            # 调用获取结果
            logger.debug(f"已经触发压缩流程,压缩前{len(answer)}:{answer}")
            # node_rerank 是同步节点，step_log 也是同步装饰器；
            # 这里必须用同步 invoke，否则拿到的是未被 await 的协程对象
            answer = chains.invoke([message])
            logger.debug(f"已经触发压缩流程,压缩后{len(answer)}:{answer}")
        # 不超长就直接输出
        question_answer_pair.append([rewritten_query, answer])

    return question_answer_pair

@step_log("step_4_list_score_and_rank")
def step_4_list_score_and_rank(merged_list, question_answer_pair):
    # 获取reranker模型对象
    reranker_model = get_reranker_model()
    # 通过reranker进行打分
    score_list = reranker_model.compute_score(question_answer_pair,normalize=True)
    logger.debug(f"完成了数据打分:{score_list}")

    for chunk,score in zip(merged_list,score_list):
        chunk["score"] = score

    logger.debug(f"未排序之前的合并列表:{merged_list}")
    merged_list.sort(key=lambda c: c.get('score', 0.0), reverse=True)
    logger.debug(f"未排序之后的合并列表:{merged_list}")

@step_log("step_5_dynamic_topk")
def step_5_dynamic_topk(merged_list):
    # 最多返回的top_k 取决于列表中返回的元素个数以及常量限制
    max_top_k = min(RERANK_MAX_TOPK, len(merged_list))
    # 至少返回的top_k
    min_top_k = RERANK_MIN_TOPK
    # 用于截取的top_k
    top_k = max_top_k
    # 注意：只有满足这个条件，才有可能截取
    if max_top_k > min_top_k:
        for index in range(min_top_k-1, max_top_k-1):
            current = merged_list[index]
            next = merged_list[index+1]

            abs_v = current.get("score") - next.get("score")
            radio_v = abs_v / current.get("score")
            # 比较断崖
            if (abs_v > RERANK_GAP_ABS) or (radio_v > RERANK_GAP_RATIO):
                # 发生断崖了
                top_k = index + 1
                logger.debug(
                    f"下标:{index}位置发生了断崖!当前值:{current.get('score')},下一个值:{next.get('score', 0.0)}")
                break

    return merged_list[:top_k]


@node_log("node_rerank")
def node_rerank(state:QueryGraphState):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """
    # TODO 1.添加节点到运行时列表
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # TODO 2.从状态中获取数据并完成校验
    rrf_chunks, web_search_docs, rewritten_query = step_1_validate_and_get_data(state)
    # TODO 3.合并两路数据并对齐结构
    merged_list:list[dict] = step_2_merge_rrf_and_web(rrf_chunks, web_search_docs)
    # TODO 4.封装问答对--[[问，答],[问，答],[],[]]
    question_answer_pair: list[list[str]] = step_3_create_question_answer_pair(merged_list, rewritten_query)
    # TODO 5.调用模型进行打分并进行排序
    step_4_list_score_and_rank(merged_list, question_answer_pair)
    # TODO 6.进行断崖检测实现动态TOPK截取
    reranked_docs = step_5_dynamic_topk(merged_list)
    # TODO 7.更新状态
    state["reranked_docs"] = reranked_docs
    # TODO 8.添加节点到已完成列表
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state

if __name__ == "__main__":
    mock_rrf_chunks = [
        {"chunk_id": "local_1", "content": "RRF是一种倒数排名融合算法", "title": "算法介绍"},
        {"chunk_id": "local_2", "content": "BGE是一个强大的重排序模型", "title": "模型介绍"},
        {"chunk_id": "local_3", "content": "路漫漫其修远兮，吾将上下而求索", "title": "励志诗句"},
        {"chunk_id": "local_4", "content": "尚硅谷-让天下没有难学的技术", "title": "广告"}
    ]
    mock_web_docs = [
        {"title": "Rerank技术详解", "url": "http://web.com/1", "snippet": "Rerank即重排序，常用于RAG系统的第二阶段"},
    ]
    mock_state = {
        "session_id": "test_rerank_session",
        "rewritten_query": "什么是RRF和Rerank？",
        "rrf_chunks": mock_rrf_chunks,
        "web_search_docs": mock_web_docs,
        "is_stream": False,
    }
    result = node_rerank(mock_state)
    print(result)