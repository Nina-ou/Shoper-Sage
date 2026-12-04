import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from pymilvus import DataType
from pymupdf import message

from common.config.milvus_config import milvus_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.milvus_utils import get_milvus_client
from utils.lm.embedding_utils import generate_embeddings
from utils.load_prompt import load_prompt
from utils.lm.lm_utils import get_llm_client
from utils.task_utils import add_running_task, add_done_task


# 主体识别上下文切片数：取前 K 个切片用于 LLM 识别
ITEM_NAME_CONTEXT_CHUNK_K = 5
# 主体识别上下文总字符数上限：防止上下文过长导致大模型输入超限
ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS = 2000

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    # logger.info(
    #     f"调试state: chunk={state.get('chunk')}, md_path={state.get('md_path')}, file_title={state.get('file_title')}")
    # chunks = state.get("chunk")
    # md_path = state.get("md_path")
    # 从状态中获取chunks
    chunks: list[dict[str, Any]] = state.get("chunks")
    # 从状态中获取file_title
    file_title = state.get("file_title")
    # 从状态中获取md_path
    md_path = state.get("md_path")
    md_path_obj: Path = Path(md_path)
    # 判断chunks是否存在
    if not chunks:
        if md_path_obj.is_file():
            json_path_obj :Path = md_path_obj.parent / f"{md_path_obj.stem}.json"
            if json_path_obj.is_file():
                chunks = json.loads(json_path_obj.read_text(encoding="utf-8"))
                state["chunks"] = chunks
                logger.warning("从备份文件中读取chunks")
            else:
                logger.error(f"chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")
                raise ValueError(f"chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")
        else:
            logger.error(f"chunks没有值,同时也没有读取到对应md_path,抛出异常!")
            raise ValueError(f"chunks没有值,同时也没有读取到对应md_path,抛出异常!")

    # 判断file_title是否存在
    if not file_title:
        file_title = md_path_obj.stem or "default_title"
        state["file_title"] = file_title
        logger.warning(f"file_title不存在,给与默认值:{file_title}")
    # 返回数据
    return chunks, file_title
@step_log("step_2_call_llm_return_item_name")
def step_2_call_llm_return_item_name(chunks, file_title):
    # 创建模型对象
    llm_model = get_llm_client()
    # 准备提示词模版需要的参数
    context = ""
    # 从切分的所有chunk中，遍历出前5个
    for chunk in chunks[:ITEM_NAME_CONTEXT_CHUNK_K]:
        # file_title  context => chunks -> top5 最多不超过2000
        # context -> [{ [ parent_title ] ,title,part, [ content ] ,file_title},{}] -> 模型 -> item_name
        # 标题: parent_title , 内容: content \n
        # 标题: parent_title , 内容: content \n
        # 标题: parent_title , 内容: content \n
        context += f"标题：{chunk.get("parent_title")}, 内容：{chunk.get("content")} \n"
    # 如果遍历出来的内容长度超过2000，进行截取
    context = context[:ITEM_NAME_CONTEXT_TOTAL_MAX_CHARS]
    # 调用load_prompt加载提示词模版 拼接提示词
    prompt_text = load_prompt("item_name_recognition", file_title=file_title, context=context)
    # 封装消息对象
    message = HumanMessage(
        content=prompt_text
    )
    # 封装调用链
    chains = llm_model | StrOutputParser()
    # 调用获取结果
    item_name = chains.invoke([message])

    # 对结果进行非空判断
    if not item_name:
        item_name = file_title
        logger.warning(f"没有识别出item_name,使用file_title赋值:{item_name}")
    # 返回结果
    return item_name

@step_log("step_3_padding_item_name_to_chunks")
def step_3_padding_item_name_to_chunks(chunks, item_name):
    # 将识别出来的item_name回填到chunk中
    for chunk in chunks:
        chunk["item_name"] = item_name

@step_log("step_4_prepared_item_name_collection")
def step_4_prepared_item_name_collection():
    # 获取操作milvus数据库的客户端
    milvus_client = get_milvus_client()
    # 判断集合是否存在，如果存在直接用，如果不存在，才需要创建
    has_collection = milvus_client.has_collection(collection_name=milvus_config.item_name_collection)
    if has_collection:
        logger.info(f"{milvus_config.item_name_collection}已经存在,可以直接使用!")
        return
    logger.info(f"{milvus_config.item_name_collection}不存在,进行集合的创建!")
    # 创建schema
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True
    )
    # 通过schema维护表中的字段
    schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    # 创建索引参数  索引作用：提升查询性能
    index_params = milvus_client.prepare_index_params()
    # 添加索引---稠密字段
    index_params.add_index(
        field_name="dense_vector",
        index_type="HNSW",  # 分层导航小世界，一层层去找
        index_name="dense_vector_index",
        metric_type="COSINE",
        params={
            "M": 64,
            "efConstruction": 100
        }
    )
    # 添加索引---稀疏字段
    index_params.add_index(
        field_name="sparse_vector",  # 字段名称
        index_type="SPARSE_INVERTED_INDEX",  # 索引类型,倒排索引
        index_name="sparse_ip_index",  # 索引名称
        metric_type="IP",  # 算分方式
        params={"inverted_index_algo": "DAAT_MAXSCORE"}  # 跳过低分，只算高分
    )
    # 创建collection
    milvus_client.create_collection(
        collection_name=milvus_config.item_name_collection,
        schema=schema,
        index_params=index_params
    )
    logger.success(f"集合{milvus_config.item_name_collection}创建成功")

@step_log("step_5_insert_item_name_data")
def step_5_insert_item_name_data(item_name, file_title):
    # 将模型识别出来的item_name写到milvus向量数据库中
    # 获取milvus客户端
    milvus_client = get_milvus_client()
    # 删除数据
    milvus_client.delete(
        collection_name=milvus_config.item_name_collection,
        # 注意： 1.等值比较用==  2.file_title 用单引号括起来
        filter=f"file_title=='{file_title}'"
    )
    # 对item_name做向量化处理
    result = generate_embeddings([item_name])
    dense_vector = result.get("dense")[0]
    sparse_vector = result.get("sparse")[0]
    # 添加数据
    milvus_client.insert(
        collection_name=milvus_config.item_name_collection,
        data=[

            {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector
            }
        ]
    )


@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 主体识别 (node_item_name_recognition)
    为什么叫这个名字: 识别文档核心描述的物品/商品名称 (Item Name)。
    未来要实现:
    1. 取文档前几段内容。
    2. 调用 LLM 识别这篇文档讲的是什么东西 (如: "Fluke 17B+ 万用表")。
    3. 存入 state["item_name"] 用于后续数据幂等性清理。
    """
    # TODO 1.添加节点到运行时列表
    add_running_task(state.get("task_id"), node_item_name_recognition)
    # TODO 2.从状态中获取数据并进行校验
    chunks, file_title = step_1_validate_and_get_data(state)
    # TODO 3.调用模型识别item_name
    item_name: str = step_2_call_llm_return_item_name(chunks, file_title)
    # TODO 4.向chunk中回填item_name属性
    step_3_padding_item_name_to_chunks(chunks, item_name)
    # state["item_name"] = item_name
    # for chunk in chunks:
    #     chunk["item_name"] = item_name
    # state["chunk"] = chunks

    # TODO 5.在milvus中创建存储item_name的collection
    """
          创建集合的步骤:
             1. 创建schema约束
                schema = client.create_schema(
                      auto_id = True,
                      enable_dyn_field = True )
                schema.add_filed(name=,data_type...)
             2. 创建索引数据[可选]
                index_param = client.prepared_index_params()
                index_param.add_index(...)
                索引: 一种高效的有序的数据结构!提高查询效率! 最终关联主体数据! (频繁查询的添加索引)
             3. 创建集合
                client.create_collection(
                    collection_name = 集合名,
                    schema=xx
                    index_param=xxx
        """
    step_4_prepared_item_name_collection()
    # TODO 6.将数据写到milvus的collection中
    step_5_insert_item_name_data(item_name, file_title)
    # TODO 7.更新状态
    state["item_name"] = item_name
    state["chunks"] = chunks
    # TODO 8.添加节点到已完成列表
    add_done_task(state.get("task_id"), node_item_name_recognition)

    return state

# ===================== 本地测试方法（直接运行调试，无需启动LangGraph） =====================
def test_node_item_name_recognition():
    """
    商品名称识别节点本地测试方法
    功能：模拟LangGraph流程输入，独立测试node_item_name_recognition节点全链路逻辑
    适用场景：本地开发、调试、单节点功能验证，无需启动整个LangGraph流程
    测试前准备：
        1. 确保项目环境变量配置完成（MILVUS_URL/ITEM_NAME_COLLECTION等）
        2. 确保大模型、Milvus、BGE-M3服务均可正常访问
        3. 确保prompt模板（item_name_recognition/product_recognition_system）已存在
    使用方法：
        直接运行该函数：if __name__ == "__main__": test_node_item_name_recognition()
    """
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    try:
        # 1. 构造模拟的ImportGraphState状态（模拟上游节点产出数据）
        mock_state = ImportGraphState({
            "task_id": "test_task_123456",  # 测试任务ID
            "file_title": "华为Mate60 Pro手机使用说明书",  # 模拟文件标题
            "file_name": "华为Mate60Pro说明书.pdf",  # 模拟原始文件名（兜底用）
            "md_path":r"D:\dev\workspace\shopkeeper-brain-demo\output\hak180产品安全手册\hak180产品安全手册_new.md",
            # 模拟文本切片列表（上游切片节点产出，含title/content字段）
            "chunks": [
                {
                    "title": "产品简介",
                    "parent_title":"产品简介",
                    "content": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片，支持卫星通话功能，屏幕尺寸6.82英寸，分辨率2700×1224。"
                },
                {
                    "title": "拍照功能",
                    "parent_title": "拍照功能",
                    "content": "华为Mate60 Pro后置5000万像素超光变摄像头+1200万像素超广角摄像头+4800万像素长焦摄像头，支持5倍光学变焦，100倍数字变焦。"
                },
                {
                    "title": "电池参数",
                    "parent_title": "电池参数",
                    "content": "电池容量5000mAh，支持88W有线超级快充，50W无线超级快充，反向无线充电功能。"
                }
            ]
        })

        # 2. 调用商品名称识别核心节点
        result_state = node_item_name_recognition(mock_state)

        # 3. 打印测试结果（调试用）
        logger.info("=== 商品名称识别节点本地测试完成 ===")
        logger.info(f"测试任务ID：{result_state.get('task_id')}")
        logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
        logger.info(f"切片数量：{len(result_state.get('chunks', []))}")
        logger.info(f"第一个切片商品名称：{result_state.get('chunks', [{}])[0].get('item_name')}")

        # # 4. 验证Milvus存储（可选）
        # milvus_client = get_milvus_client()
        # collection_name = os.environ.get("ITEM_NAME_COLLECTION")
        # if milvus_client and collection_name:
        #     milvus_client.load_collection(collection_name)
        #     # 检索测试结果
        #     item_name = result_state.get('item_name')
        #     safe_name = escape_milvus_string(item_name)
        #     res = milvus_client.query(
        #         collection_name=collection_name,
        #         filter=f'item_name=="{safe_name}"',
        #         output_fields=["file_title", "item_name"]
        #     )
        #     logger.info(f"Milvus中检索到的数据：{res}")

    except Exception as e:
        logger.error(f"商品名称识别节点本地测试失败，原因：{str(e)}", exc_info=True)


# 测试方法运行入口：直接执行该文件即可触发测试
if __name__ == "__main__":
    # 执行本地测试
    test_node_item_name_recognition()