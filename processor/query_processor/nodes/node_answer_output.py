import re
import time
import sys

from common.logging.logger import logger, node_log, step_log
from processor.query_processor.state import QueryGraphState
from utils.clients.mongo_history_utils import save_chat_message, get_recent_messages
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.sse_utils import push_to_session, SSEEvent
from utils.task_utils import add_running_task, add_done_task

@step_log("step_1_has_answer")
def step_1_has_answer(state):
    answer = state.get("answer")
    return True if answer else False

@step_log("step_2_validate_and_get_data")
def step_2_validate_and_get_data(state):
    reranked_docs = state.get("reranked_docs")
    session_id = state.get("session_id")
    item_names = state.get("item_names")
    rewritten_query = state.get("rewritten_query")
    is_stream = state.get("is_stream", False)

    if (not reranked_docs) or (not session_id) or (not item_names) or (not rewritten_query):
        logger.error("核心参数为空,业务无法继续,提前终止!")
        raise ValueError("核心参数为空,业务无法继续,提前终止!")
    return reranked_docs, session_id, item_names, rewritten_query, is_stream

@step_log("step_3_get_history_by_session_id")
def step_3_get_history_by_session_id(session_id):
    history_list: list[dict] = get_recent_messages(session_id=session_id, limit=10)
    logger.debug(f"根据:{session_id}查询到的聊天记录:{len(history_list)}")
    # 2.筛选有效的数据
    history_list = [item for item in history_list if item.get("item_names")]
    logger.debug(f"根据:{session_id}过滤后的有效聊天记录:{len(history_list)}")
    # 3.返回聊天记录结果
    return history_list

@step_log("step_4_create_answer_prompt")
def step_4_create_answer_prompt(reranked_docs, history_list, item_names, rewritten_query):
    # reranked_docs => [{ chunk_id , [  title , text , type , score ] ,url   }]
    # f"标题:xxx,数据类源:{'联网搜索' or '向量数据库'},置信度:xxx,内容:xxx
    context: str = ""
    for doc in reranked_docs:
        context += (f"标题:{doc.get('title')},数据类源:{'联网搜索' if doc.get('type') == 'web' else '向量数据库'}, "
                    f"置信度:{doc.get('score')},内容:{doc.get('text')} \n")

    history_text: str = ""
    if history_list:
        history_text_list: list[str] = []

        for index, history in enumerate(history_list, start=1):
            if history.get("role") == 'user':
                history_text_list.append((
                    f"编号:{index},用户提问,原始问题:{history.get('text')},重写后的问题:{history.get('rewritten_query')},"
                    f"关联item_name:{','.join(history.get('item_names'))}"))
            else:
                history_text_list.append((
                    f"编号:{index},助手回答,重写问题:{history.get('rewritten_query')},回答结果:{history.get('text')[:50]},"
                    f"关联item_name:{','.join(history.get('item_names'))}"))
        history_text = "\n".join(history_text_list)
    else:
        history_text = "没有有效的历史聊天记录!"

    # 关联主体
    item_names_str: str = ",".join(item_names)

    answer_prompt_text = load_prompt("answer_out", context=context, history=history_text, item_names=item_names_str,
                                     question=rewritten_query)
    return answer_prompt_text

@step_log("step_5_create_answer_prompt")
def step_5_call_llm_create_answer(answer_prompt, is_stream, session_id):
    logger.info(f"【STREAM_CHECK】is_stream={is_stream}, type={type(is_stream)}")
    # 获取模型对象
    llm_model = get_llm_client()
    # 定义返回变量
    answer: str = ""
    # 判断是不是流式输出
    if is_stream:
        # 开启了流式输出 使用SSE将实时产生的流式数据推送给客户端，我们需要调用push_to_session这个方法，将数据推到队列中
        logger.info(f"【LLM_STREAM_DEBUG】开始流式生成，session_id={session_id}")
        for chunk in llm_model.stream(answer_prompt):
            chunk_str = chunk.content
            # 将实时产生的数据推送到队列中
            logger.info(f"【LLM_CHUNK】收到分片：{repr(chunk_str)}")
            push_to_session(
                session_id=session_id,
                event=SSEEvent.DELTA,
                data={
                    "delta": chunk_str
                }
            )
            # 拼接答案
            answer += chunk_str
        logger.info(f"【LLM_STREAM_DEBUG】流式循环结束，完整answer={repr(answer)}")
    else:
        # 没有开启流式输出  直接获取答案
        response = llm_model.invoke(answer_prompt)
        answer = response.content

    return answer

@step_log("step_6_extract_chunk_and_url_image")
def step_6_extract_chunk_and_url_image(reranked_docs):
    # 定义列表用于接收返回的数据
    image_urls: list[str] = []
    # 定义一个正则表达式
    rep = re.compile(r"\!\[.*?\]\((.*?)\)")
    # 对reranker结果进行遍历
    for chunk in reranked_docs:
        # chunk{"title":xx,"text":xx,"type":xx,"score":xx,"url":xx}
        # web搜索里从地址获得图片
        url: str = chunk.get("url")
        # 数据库查询从text获得图片地址
        text: str = chunk.get("text")
        if url:
            # 说明网络搜索中包含URL，判断是否是图片
            if url.endswith((".png", ".jpg", ".gif", ".jpeg", ".svg")):
                image_urls.append(url)
        if text:
            image_url_list: list[str] = rep.findall(text)
            if image_url_list:
                image_urls.extend(image_url_list)

    return image_urls

@step_log("step_7_save_assistant_message")
def step_7_save_assistant_message(state):
    # 保存assistant消息到mongodb
    save_chat_message(
        session_id=state.get("session_id"),
        role="assistant",
        text=state.get("answer"),
        rewritten_query=state.get("rewritten_query"),
        item_names=state.get("item_names", []),
        image_urls=state.get("image_urls", [])
    )


@node_log("node_answer_output")
def node_answer_output(state:QueryGraphState):
    """
    节点功能：进行过处理可以是流式输出可以整体输出！
    """
    # TODO 1.添加节点到运行时列表
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # TODO 2.判断状态中是否有答案
    has_answer = step_1_has_answer(state)
    # 如果状态中没有答案，才会执行下面流程；如果有答案，结束节点执行
    logger.info(f"【debug】has_answer={has_answer}, 初始state里面answer={state.get('answer')}")
    if not has_answer:
        # TODO 3.如果没有，需要从状态中获取相关业务数据并进行校验
        reranked_docs, session_id, item_names, rewritten_query, is_stream = step_2_validate_and_get_data(state)
        # TODO 4.根据session_id获取历史消息记录
        history_list = step_3_get_history_by_session_id(session_id)
        # TODO 5.拼接提示词
        answer_prompt: str = step_4_create_answer_prompt(reranked_docs, history_list, item_names, rewritten_query)
        # logger.error(answer_prompt)
        # TODO 6.调用模型生成答案
        # 1.流式->push  2.流式|非流式 answer
        answer: str = step_5_call_llm_create_answer(answer_prompt, is_stream, session_id)

        # TODO 7.处理查询结果中的图片
        image_urls: list[str] = step_6_extract_chunk_and_url_image(reranked_docs)
        logger.error(image_urls)
        # TODO 8.更新状态
        state["answer"] = answer
        state["image_urls"] = image_urls

    # TODO 9.将助手消息保存到mongodb中
    step_7_save_assistant_message(state)

    # TODO 10.将节点添加到已完成列表
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    logger.success("---node_answer_output 节点处理结束---")

    return state
if __name__ == "__main__":
    mock_reranked_docs = [
        {
            "chunk_id": "local_101",
            "type": "milvus",
            "title": "HAK 180 烫金机操作手册_v2.pdf",
            "score": 0.95,
            "text": """
            HAK 180 烫金机的操作面板位于机器正前方。
            具体的操作面板布局请参考下图：
            ![操作面板布局图](http://local-server/images/panel_view.jpg)
            """,
        }
    ]
    mock_history = [
        {"role": "user", "text": "你好，这款机器怎么用？", "rewritten_query": "HAK 180 烫金机的具体操作步骤和面板设置方法"},
    ]
    mock_state = {
        "session_id": "test_answer_session_001",
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤和面板设置方法",
        "item_names": ["HAK 180 烫金机"],
        "history": mock_history,
        "reranked_docs": mock_reranked_docs,
        "is_stream": False,
        "answer": None,
    }
    result = node_answer_output(mock_state)
    print(result)