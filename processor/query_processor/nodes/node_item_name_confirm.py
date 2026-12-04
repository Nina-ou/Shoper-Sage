import time
import sys
from typing import Any

from dotenv import load_dotenv, find_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser

from common.config.milvus_config import milvus_config
from common.logging.logger import node_log, logger, step_log
from processor.query_processor.state import QueryGraphState
from utils.clients.milvus_utils import create_hybrid_search_requests, hybrid_search, get_milvus_client
from utils.clients.mongo_history_utils import save_chat_message, get_recent_messages
from utils.lm.embedding_utils import generate_embeddings
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.task_utils import add_running_task, add_done_task

load_dotenv(find_dotenv())

# 主体名称确认阈值：高于该分数 → 直接确认 [0.75]
ITEM_NAME_CONFIRM_THRESHOLD = 0.70
# 主体名称候选阈值：介于两者之间 → 让用户选择
ITEM_NAME_CANDIDATE_THRESHOLD = 0.60
# 给用户选择时，最多展示几个候选
ITEM_NAME_OPTIONS_TOPK = 2
ITEM_NAME_CONFIRMED_TOPK = 1

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    # 从状态中获取原始问题
    original_query = state.get("original_query")
    # 从状态中获取回话ID
    session_id = state.get("session_id")
    # 2.非空校验
    if (not session_id) or (not original_query):
        logger.error(f"session_id或者original_query为空,业务无法继续,提前终止!")
        raise ValueError(f"session_id或者original_query为空,业务无法继续,提前终止!")
    return original_query, session_id

@step_log("step_2_get_history_by_session_id")
def step_2_get_history_by_session_id(session_id) -> list[dict[str, Any]]:

    history_list = get_recent_messages(session_id, limit=10)
    logger.debug(f"根据:{session_id}查询到的聊天记录:{len(history_list)}")

    history_list = [item for item in history_list if item.get("item_names")]
    logger.debug(f"根据:{session_id}过滤后的有效聊天记录:{len(history_list)}")
    return history_list

@step_log("step_3_call_llm_rewritten_and_extract_itemnames")
def step_3_call_llm_rewritten_and_extract_itemnames(history_list, original_query):
    """
    面试题：如何保证大语言模型返回的是json?
        1.提示词中约定
        2.提示词中提供示例
        3.在创建模型的时候，指定json_mode
          model_kwargs["response_format"] = {"type":"json_object"}
        4.在输出的时候，使用JsonOutputParse解析器
    """
    # 获取大语言模型对象
    llm_model = get_llm_client(json_mode=True)
    # 准备提示词参数
    history_text: str = None
    if history_list:
        # 定义一个新的列表，用于存储拼接的历史记录
        history_text_list:list[str] = []
        # 对history_list进行遍历，得到从monggodb中查询出来的一个文档（字典）
        for index, item in enumerate(history_list, start=1):
            # 判断当前遍历出来的这条历史记录角色是用户user还是助手assistant
            if item.get("role") == "user":
                # 用户提问
                history_text_list.append(f"编号:{index},用户提问,原始问题:{item.get('text')},"
                                         f"重写后的问题:{item.get('rewritten_query')},"
                                         f"关联item_name:{','.join(item.get('item_names'))}")
            else:
                # 助手回答
                history_text_list.append(f"编号:{index},助手回答,重写问题:{item.get('rewritten_query')},回答结果:{item.get('text')[:50]},"
                                                 f"关联item_name:{','.join(item.get('item_names'))}")
        history_text = "\n".join(history_text_list)
    else:
        history_text = "当前会话ID没有对应的历史记录"

    # 拼接提示词
    prompt_text = load_prompt("rewritten_query_and_itemnames", query=original_query, history_text=history_text)
    # 封装消息对象
    message = HumanMessage(content=prompt_text)
    # 封装调用链
    chains = llm_model | JsonOutputParser()
    # 调用获取结果
    json_dict: dict = chains.invoke([message])
    # 对结果进行校验
    if "item_names" not in json_dict:
        json_dict["item_names"] = []

    if "rewritten_query" not in json_dict:
        json_dict["rewritten_query"] = original_query
    logger.error(json_dict)
    # 返回
    return json_dict

@step_log("step_4_select_item_names_milvus")
def step_4_select_item_names_milvus(item_names)-> dict[str, list[dict]]:

    # 定义一个字典，用于接收返回结果
    milvus_search_result_dict: dict[str, list[dict]] = {}

    # 对大模型查询出来的商品主体进行嵌入操作
    # result:{"dense":[], "sparse":[]}
    result = generate_embeddings(item_names)
    # 遍历出每一个模型识别出来的主体
    for index, llm_item_name in enumerate(item_names):
        # 获取当前商品名对应的稠密向量
        dense_vector = result.get("dense")[index]
        # 获取当前商品名对应的稀疏向量
        sparse_vector = result.get("sparse")[index]
        # 封装AnnSearchRequest对象列表
        reqs_list = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
        )
        # 执行混合检索
        response = hybrid_search(
            client=get_milvus_client(),
            collection_name=milvus_config.item_name_collection,
            reqs=reqs_list,
            ranker_weights=(0.5, 0.5),
            norm_score=True,
            output_fields=["item_name"]
        )
        # 对结果进行解析
        real_response = response[0]
        # 判断是否有结果返回
        if not real_response:
            logger.warning(
                f"根据item_name:{llm_item_name}进行向量数据库的相似度搜索,值为空,向量数据库为空,跳出所有查询!")
            break
        # 定义一个新列表，用于存放转换后的字典 [{"item_name":xxx,"score":xxx},{"item_name":xxx,"score":xxx}]
        item_name_score_list: list[dict] = []
        for item in real_response:
            item_name_score_list.append(
                {"item_name": item.get("entity",[]).get("item_name"),
                 "score": item.get("distance")
                 }
            )
        milvus_search_result_dict[llm_item_name] = item_name_score_list
    return milvus_search_result_dict

@step_log("step_5_select_confirmed_and_option_item_names")
def step_5_select_confirmed_and_option_item_names(milvus_dict):
    confirmed_list: list[str] = []  # 确认的item_name
    option_list: list[str] = []  # 可选的item_name
    # 对向量查询的结果进行遍历
    for llm_item_name, item_name_score_list in milvus_dict.items():

        high_list = [item.get("item_name") for item in item_name_score_list if item.get("score",0.0) >= ITEM_NAME_CONFIRM_THRESHOLD]
        middle_list = [item.get("item_name") for item in item_name_score_list if
                       ITEM_NAME_CANDIDATE_THRESHOLD <= item.get("score", 0.0) < ITEM_NAME_CONFIRM_THRESHOLD]
        if high_list:
            confirmed_list.extend(high_list[:ITEM_NAME_CONFIRMED_TOPK])
            logger.info(f"{llm_item_name}已经获取到可信的主体:{high_list[:ITEM_NAME_CONFIRMED_TOPK]}")
            continue
        if middle_list:
            option_list.extend(middle_list[:ITEM_NAME_OPTIONS_TOPK])
            logger.info(f"{llm_item_name}没有可信的主体,但是有可选的主体:{middle_list[:ITEM_NAME_OPTIONS_TOPK]}")
            continue
    return {
        "confirmed": confirmed_list,
        "option": option_list
    }

@step_log("step_6_change_state_property")
def step_6_change_state_property(state, rewritten_query, confirmed_option_dict):
    # 获取确认列表
    confirmed_list = confirmed_option_dict.get("confirmed", [])
    # 获取可选列表
    option_list = confirmed_option_dict.get("option", [])
    # 如果确认列表存在，更新item_name以及rewritten_query
    if confirmed_list:
        state["item_names"] = confirmed_list
        state["rewritten_query"] = rewritten_query
        logger.info(f"已经有明确的item_name列表,已经更新state item_name以及rewritten_query属性!")
        return
    # 如果可选列表存在，更新answer
    if option_list:
        # 场景2: 没有可信,有可选 answer ...
        state['answer'] = f"没有可信的item_name,但是有可选的:{option_list},请您明确!"
        logger.info(f"没有明确的item_name列表,但是有可选的!已经更新answer属性!")
        return
    # 如果确认和可选都不存在，更新answer
    state['answer'] = f"没有可信,也没有可选的实体列表,请明确以后再次问题!!"

@step_log("step_7_save_user_chat_message")
def step_7_save_user_chat_message(state):
    save_chat_message(
        session_id=state.get("session_id"),
        role="user",
        text=state.get("original_query"),  # 前端显示的就是这个字段
        rewritten_query=state.get("rewritten_query"),
        item_names=state.get("item_names", []),
        image_urls=[]
    )


@node_log("node_item_name_confirm")
def node_item_name_confirm(state: QueryGraphState):
    """
    节点功能：确认用户问题中的核心商品名称。
    输入：state['original_query']
    输出：更新 state['item_names']
    """
    # TODO 1.添加节点到运行时列表
    add_running_task(state.get("session_id"), sys._getframe().f_code.co_name, state.get("is_stream"))
    # TODO 2.从状态中获取数据并进行校验
    original_query, session_id = step_1_validate_and_get_data(state)
    # TODO 3.根据session_id获取当前会话的历史记录
    history_list: list[dict] = step_2_get_history_by_session_id(session_id)
    # TODO 4.根据历史记录，调用大语言模型进行意图识别以及问题重写
    llm_dict: dict[str, Any] = step_3_call_llm_rewritten_and_extract_itemnames(history_list, original_query)
    confirmed_option_dict = {}
    milvus_dict: dict[str, list[dict]] = {}
    if llm_dict.get("item_names"):
        # TODO 5.对查询出来的主体进项向量化操作 -- 先嵌入，到milvus中kb_item_names表，查询数据
        milvus_dict: dict[str, list[dict]] = step_4_select_item_names_milvus(llm_dict.get("item_names"))
    # TODO 6.根据向量数据库查询的结果 将数据放到确认、可选列表中
    confirmed_option_dict: dict[str, list[str]] = step_5_select_confirmed_and_option_item_names(milvus_dict)
    # TODO 7.更新状态
    step_6_change_state_property(state, llm_dict.get("rewritten_query"), confirmed_option_dict)
    # TODO 8.将用户问题保存到Monggodb数据库中
    step_7_save_user_chat_message(state)
    # TODO 9.添加节点到已完成列表
    add_done_task(state.get("session_id"), sys._getframe().f_code.co_name, state.get("is_stream"))

    return state

if __name__ == "__main__":
    mock_state = {
        "session_id": "test_session_001",
        "original_query": "苹果手机怎么用？",
        "is_stream": False,
    }
    result_state = node_item_name_confirm(mock_state)
    print(result_state)
