import json
import os
import re
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_running_task, add_done_task

# ====================== 全局配置（可根据模型调整）======================
# 文本切块最大长度：单个文本块最多包含 1000 字符（防止过长导致向量失真）
CHUNK_MAX_SIZE = 1000
# 文本切块基准长度：单个文本块理想大小为 600 字符（兼顾语义完整性 + 检索精度）
CHUNK_SIZE = 600
# 文本块重叠长度：相邻块之间重叠 20 字符，保证语义不被切断、上下文连贯
CHUNK_OVERLAP = 50
# 最小碎片阈值：低于这个长度判定为短碎片，需要尝试合并
CHUNK_MIN = 400

@step_log("step_1_validate_get_data")
def step_1_validate_get_data(state):
    # 从状态中获取md_content
    md_content = state.get("md_content")
    # 从状态中获取md_path
    md_path = state.get("md_path")
    # 从状态中获取file_title
    file_title = state.get("file_title")
    # 判断md_content是否为空
    if not md_content:
        if (not md_path) or (not Path(md_path).is_file()):
            logger.error(f"md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")
            raise ValueError(f"md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")
        # 从md-path中读取数据
        md_content = Path(md_path).read_text(encoding="utf-8")
        state["md_content"] = md_content
    if not file_title:
        file_title = Path(md_path).stem or "default"
        logger.warning(f"file_title为空,给与默认值:{file_title}")
        state['file_title'] = file_title
    # 后续我们会以行为单位，对md进行处理，所以需要先统一不同操作系统的换行符
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    return md_content, file_title, md_path

@step_log("step_2_split_document_by_title")
def step_2_split_document_by_title(md_content, file_title):
    # 按照标题对文本进行切割---保语义
    # :param md_content: md文件内容
    # :param file_title  文件标题
    # :return:   list[{"file_title":xxx, "title":"", content:""}]

    # 用于存储返回数据的列表
    chunks:list[dict[str,Any]] = []

    # 用于存放已激活的完成的标题 例如 （#标题1_##标题2）
    current_title: str = None
    # 正文缓冲区
    current_content_lines : list[str] = []
    # 孤儿数据缓存区
    orphan_lines: list[str] = []
    # 标记位： 记录开头累积的孤儿数据是否已经被成功合并到了首个chunk中
    has_flushed_first_chunk: bool = False
    # 标记位 用于标记是否是代码内容
    is_code : bool = False
    # 标题栈 用于维护标题顺序结构
    heading_stack : list[str] = []

    # 对md_content按行进行切分
    document_lines: list[str] = md_content.splitlines()
    # 定义匹配标题的正则
    title_reg = re.compile(r"^#{1,6}\s.+")
    # 遍历所有行数据
    for line in document_lines:
        # 去除前后空格
        line_strip = line.strip()
        # 跳过空行
        if not line_strip:
            continue
        # 判断是不是代码块起始标记
        if line_strip.startswith("```") or line_strip.startswith("~~~"):
            # 标记位状态取反  对应的是进入/跳出代码块两种状态
            is_code = not is_code
            # 判断是否有激活的标题 ,没有则放进孤儿数据缓冲区
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)
            continue
        # 判断是不是代码块内容
        if is_code:
            # 判断是否有激活的标题 ,没有则放进孤儿数据缓冲区
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
            continue

        # 判断当前处理的行是标题还是正文
        if title_reg.match(line_strip):
            # 标题处理逻辑
            # 判断是否需要进行结算操作
            if current_title and len(current_content_lines) > 0:
                # 判断是否有孤儿数据需要处理
                if (not has_flushed_first_chunk) and len(orphan_lines) > 0:
                    current_content_lines = orphan_lines + current_content_lines
                    has_flushed_first_chunk = True
                    orphan_lines = []
                full_content = f"{current_title}\n" + "\n".join(current_content_lines)
                chunks.append({
                    "file_title": file_title,
                    "title": current_title,
                    "content": full_content,
                })
                current_content_lines = []
            # 对上级标题进行结算
            if current_title and len(current_content_lines)>0:
                # 判断是否有孤儿数据进行处理
                if len(orphan_lines)>0:
                    # 将孤儿数据和正文数据进行拼接 并清空
                    current_content_lines = orphan_lines + current_content_lines
                    orphan_lines = []
                full_content = f"{current_title}\n" + "\n".join(current_content_lines)
                chunks.append({
                    "title": current_title,
                    "content": full_content,
                    "file_title": file_title
                })
                current_content_lines = []

            # 维护标题栈的内容
            # 获取当前标题层级
            heading_level = len(line_strip) - len(line_strip.lstrip("#"))\
            # 处理跳级的情况 给标题赋初始值
            while len(heading_stack) < heading_level:
                heading_stack.append(None)
            # 对标题栈中的元素进行切片 只保留和当前层级对应的元素个数
            heading_stack = heading_stack[:heading_level]
            # 将当前标题名，赋值到栈中对应的位置
            heading_stack[heading_level-1] = line_strip
            # 激活标题
            current_title = "_".join([h for h in heading_stack if h])
            continue
        else:
            # 正文处理逻辑
            # 判断是否有激活的标题
            # 判断是否有激活的标题 ,没有则放进孤儿数据缓冲区
            if not current_title:
                orphan_lines.append(line)
            else:
                current_content_lines.append(line)
    # 所有行循环结束后，最后一个标题的结算处理操作
    if current_title and (len(current_content_lines) > 0 or (len(orphan_lines) > 0)):
        if (not has_flushed_first_chunk) and len(orphan_lines) > 0:

            current_content_lines = orphan_lines + current_content_lines
            has_flushed_first_chunk = True
            orphan_lines = []
        full_content = f"{current_title}\n" + "\n".join(current_content_lines)
        chunks.append({
            "file_title": file_title,
            "title": current_title,
            "content": full_content
        })
    elif (not current_title) and len(orphan_lines) > 0:
        chunks.append({
            "title": file_title,
            "content": "\n".join(orphan_lines),
            "file_title": file_title
        })
    logger.info(f"已经根据标题进行多级切块（极简稳健版），现有的块: {len(chunks)}")
    # for chunk in chunks:
    #     logger.debug(chunk)
    return chunks

@step_log("_split_chunk_content")
def _split_chunk_content(chunk):
    """
    使用递归切分器对chunk进行切分
    :param chunk:   需要切分的chunk
    :return:        返回chunk列表
    """
    sub_chunks: list[dict[str, Any]] = []
    # 获取chunk的内容
    chunk_content = chunk.get("content")
    # 获取chunk的前缀（标题 + \n)
    prefix = chunk.get("title") + "\n"
    # 去掉内容中的前缀
    deal_content = chunk_content[len(prefix):]

    # 创建递归切分器对象
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE - len(prefix),
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "]
    )
    # 对切分后的列表进行遍历
    for index,text in enumerate(splitter.split_text(deal_content), start=1):
        sub_chunks.append({
            "file_title":chunk.get("file_title"),
            "parent_title":chunk.get("title"),
            "part":index,
            "title":f"{chunk.get('title')}_{index}",
            "content":prefix + text
        })

    return sub_chunks

@step_log("_merge_chunk_content")
def _merge_chunk_content(refine_chunks):
    """
    对递归切分后的内容进行合并处理
    refine_chunk:list[dict[str,Any]] 里面的内容是什么？
        如果没有做递归切分：{title,file_title,content}
        如果没有做了递归切分：{title,file_title,content，parent_title,part}
    :param refine_chunks:
    :return:
    """
    # 定义一个列表用于存储返回的数据
    merge_refine_chunks: list[dict[str, Any]] = []
    # 定义一个基准chunk
    base_chunk:dict[str, Any] = None
    # 对递归切分后的列表进行遍历
    for next_chunk in refine_chunks:
        # 当第一个元素进来的时候，base_chunk是空的，将第一个元素赋值给base_chunk
        if base_chunk is None:
            base_chunk = next_chunk
            continue
        # 先判断base_chunk是否超过了400
        is_too_long = len(base_chunk.get("content")) > CHUNK_MIN
        if not is_too_long:
            # 如果没有超过400字符，尝试进行合并
            # 判断base_chunk和当前遍历出来的chunk是不是在同一个父标题下
            is_same_parent_title = (base_chunk.get("parent_title") and base_chunk.get("parent_title") == next_chunk.get("parent_title"))
            if is_same_parent_title:
                # 如果是同一个父标题，尝试进行合并
                # 判断合并后的长度是不是大于CHUNK_MAX_SIZE(1000)
                base_content = base_chunk.get("content")
                next_cleared_content:str = next_chunk.get("content")[len(next_chunk.get("parent_title")) + 1:]
                is_merged_too_long = (len(base_content) + len(next_cleared_content)) > CHUNK_MAX_SIZE
                if not is_merged_too_long:
                    # 如果没有大于1000.进行合并
                    base_chunk["content"] = base_content + "\n" + next_cleared_content

                else:
                    # 如果大于1000.不进行合并
                    merge_refine_chunks.append(base_chunk)
                    base_chunk = next_chunk
            else:
                # 如果不是同一个父标题，不需要进行合并，直接将基准chunk放到merge_refine_chunks中
                merge_refine_chunks.append(base_chunk)
                # 更新基准chunk为当前遍历出来的chunk
                base_chunk = next_chunk
        else:
            # 如果超过400字符，不需要进行合并，直接将base_chunk放到返回列表merge_refine_chunks中
            merge_refine_chunks.append(base_chunk)
            # 更新base_chunk为当前遍历出来的chunk
            base_chunk = next_chunk
    if base_chunk:
        merge_refine_chunks.append(base_chunk)
    logger.info(f"完成小于400的chunk的合并,合并后的数量:{len(merge_refine_chunks)}")

    return merge_refine_chunks

@step_log("step_3_refine_split_and_merge_chunks")
def step_3_refine_split_and_merge_chunks(title_chunks):
    """
    # 精细化切分
           思路：1.使用递归切分器对较大的chunk进行再次切分
           2 对同一个标题下较小的内容再次进行合并
      :param title_chunks:   经过按标题切分后得到的chunk列表
      :return   经过精细化切分处理后的chunk列表
    """
    refine_chunks: list[dict[str, Any]] = []
    # 对按标题进行切分的列表进行遍历
    for chunk in title_chunks:
        if len(chunk.get("content")) > CHUNK_SIZE:
            # 如果内容超出chunk_size，那么需要使用递归切分器进行再次切分
            refine_chunks.extend(_split_chunk_content(chunk))
        else:
            # 如果没有超出chunk_size，不需要切分
            refine_chunks.append(chunk)
    logger.info(f"chunks经过超长以后向短切割处理! 切割后的数量:{len(refine_chunks)}")
    # 对同一父标题下经过递归切分后的chunk进行合并 且待合并的chunks内容<CHUNK_MIN(400) 而且合并后内容不能大于CHUNK_MAX_SIZE(1000）
    # refine_chunks = _merge_chunk_content(refine_chunks)
    #
    # for chunk in refine_chunks:
    #     logger.error(chunk)
    # 对经过递归切分后的chunk进行合并
    refine_chunks = _merge_chunk_content(refine_chunks)
    # for chunk in refine_chunks:
    #     logger.success(chunk)

    return refine_chunks

@step_log("step_4_padding_chunks_metadata")
def step_4_padding_chunks_metadata(refine_chunks):
    # 对切分后的列表进行遍历
    for chunk in refine_chunks:
        if "parent_title" not in chunk:
            chunk["parent_title"] = chunk.get("title")
        if "part" not in chunk:
            chunk["part"] = 1

@step_log("step_5_backup_chunks_json")
def step_5_backup_chunks_json(refine_chunks, md_path):
    # 封装md_path对象
    md_path_obj = Path(md_path)
    json_path_obj = md_path_obj.parent / f"{md_path_obj.stem}.json"
    # 将chunks列表数据写到json_path_obj对应的路径文件中
    json_path_obj.write_text(data=json.dumps(refine_chunks, ensure_ascii=False, indent=4), encoding="utf-8")
    logger.info(f"完成chunks数据的备份,备份位置:{str(json_path_obj)}")

@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    1. 基于 Markdown 标题层级进行递归切分。
    2. 对过长的段落进行二次切分。
    3. 生成包含 Metadata (标题路径) 的 Chunk 列表。
    """
    # TODO 1.将节点添加到运行时列表
    add_running_task(state.get("task_id"), "node_document_split")
    # TODO 2.从状态中获取数据并进行校验
    md_content, file_title, md_path = step_1_validate_get_data(state)
    # TODO 3.按照标题对文档进行切割---保语义
    title_chunks:list[dict[str, Any]] = step_2_split_document_by_title(md_content, file_title)
    # TODO 4.精细化切分---保大小，边界
    refine_chunks: list[dict[str, Any]] = step_3_refine_split_and_merge_chunks(title_chunks)
    # TODO 5.补充元数据信息（part,parent_title）---可追溯
    step_4_padding_chunks_metadata(refine_chunks)
    # TODO 6.将chunk持久化到磁盘文件
    step_5_backup_chunks_json(refine_chunks, md_path)
    # TODO 7.更新状态
    state["chunks"] = refine_chunks
    # TODO 8.将节点添加到已完成列表
    add_done_task(state.get("task_id"), "node_document_split")
    return state

if __name__ == '__main__':
    """
    单元测试：联合node_md_img（图片处理节点）进行集成测试
    测试条件：1.已配置.env（MinIO/大模型环境） 2.存在测试MD文件 3.能导入node_md_img
    测试流程：先运行图片处理→再运行文档切分，验证端到端流程
    """

    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from utils.path_util import PROJECT_ROOT
    from processor.import_processor.nodes.node_md_img import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": "",
            "file_title": "hak180产品安全手册",
            "local_dir":os.path.join(PROJECT_ROOT, "output"),
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
        logger.info("\n=== 开始执行文档切分节点集成测试 ===")

        logger.info(">> 开始运行当前节点：node_document_split（文档切分）")
        final_state = node_document_split(test_state)
        final_chunks = final_state.get("chunks", [])
        logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")