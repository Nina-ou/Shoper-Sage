import json
import uuid

from langgraph.graph import StateGraph

from langgraph.graph import StateGraph, END, START
from processor.import_processor.nodes.node_bge_embedding import node_bge_embedding
from processor.import_processor.nodes.node_document_split import node_document_split
from processor.import_processor.nodes.node_entry import node_entry
from processor.import_processor.nodes.node_import_milvus import node_import_milvus
from processor.import_processor.nodes.node_item_name_recognition import node_item_name_recognition
from processor.import_processor.nodes.node_md_img import node_md_img
from processor.import_processor.nodes.node_pdf_to_md import node_pdf_to_md

from processor.import_processor.state import ImportGraphState, create_default_state
from common.logging.logger import logger
from utils.path_util import PROJECT_ROOT

# 创建stategraph图对象
work_flow = StateGraph(ImportGraphState)
# 注册节点
work_flow.add_node("node_entry", node_entry)
work_flow.add_node("node_pdf_to_md", node_pdf_to_md)
work_flow.add_node("node_md_img", node_md_img)
work_flow.add_node("node_document_split", node_document_split)
work_flow.add_node("node_item_name_recognition", node_item_name_recognition)
work_flow.add_node("node_bge_embedding", node_bge_embedding)
work_flow.add_node("node_import_milvus", node_import_milvus)
# 添加边
work_flow.add_edge("__start__", "node_entry")
# work_flow.add_edge("node_entry", "node_pdf_to_md")
#
# 路由函数
def after_node_entry(state: ImportGraphState):
    if state.get("is_pdf_read_enabled"):
        return "node_pdf_to_md"
    elif state.get("is_md_read_enabled"):
        return "node_md_img"
    else:
        return END

# 添加条件边
work_flow.add_conditional_edges(
    "node_entry",  # 要执行条件的判断的节点
    after_node_entry,   # 路由函数
    # path_map 映射路由函数和节点唯一标记，如果路由函数返回的值和节点标记一致，不需要加path_map;反之则要加;如果要打印图结构，需要显示就加
{
        "node_pdf_to_md": "node_pdf_to_md",
        "node_md_img": "node_md_img",
        END: END
    }
)
work_flow.add_edge("node_pdf_to_md", "node_md_img")
work_flow.add_edge("node_md_img", "node_document_split")
work_flow.add_edge("node_document_split", "node_item_name_recognition")
work_flow.add_edge("node_item_name_recognition", "node_bge_embedding")
work_flow.add_edge("node_bge_embedding", "node_import_milvus")
work_flow.add_edge("node_import_milvus", END)


# 编译
kb_import_app = work_flow.compile()

if __name__ == "__main__":
    logger.info("===== 开始测试 =====")
    pdf_full = PROJECT_ROOT / "doc" / "hak180产品安全手册.pdf"
    # initial_state = create_default_state(local_file_path="hak180产品安全手册.pdf")
    initial_state = create_default_state(
        task_id=str(uuid.uuid4()),
        is_pdf_read_enabled=True,
        is_stream=False,
        local_file_path=str(pdf_full)
    )
    final_state = None

    # 只输出更最终的状态值（字典形式），不包含节点名称、执行日志、元数据等额外信息
    # for event in kb_import_app.stream(initial_state):
    #     for key, value in event.items():
    #         logger.info(f"节点: {key}")
    #         final_state = value

    final_state = kb_import_app.invoke(initial_state)
    # 格式化输出最终状态
    logger.info(f"最终状态: {json.dumps(final_state, indent=4, ensure_ascii=False)}")

    logger.info("图结构:")
    # uv add grandalf
    kb_import_app.get_graph().print_ascii()

    logger.info("===== 测试结束 =====")