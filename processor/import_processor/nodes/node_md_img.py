import base64
import os
import re
import sys
from mimetypes import guess_type
from pathlib import Path

import httpx
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from minio.deleteobjects import DeleteObject

from common.config.lm_config import lm_config
from common.config.minio_config import minio_config
from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.clients.minio_utils import get_minio_client
from utils.lm.lm_utils import get_llm_client
from utils.load_prompt import load_prompt
from utils.rate_limit_utils import apply_api_rate_limit
from utils.task_utils import add_running_task, add_done_task

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}

def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state)->tuple[str, Path, Path]:
    # 从状态中获取md_path
    md_path = state.get("md_path")
    if not md_path:
        # 如果在状态中未找到md_path，直接抛出异常
        logger.error("md_path变量为空!")
        raise ValueError("md_path变量为空!")
    # 将md_path封装为一个Path对象
    md_path_obj = Path(md_path)
    # 判断对应的md_path文件是否存在
    if not md_path_obj.is_file():
        # 如果不存在，抛出异常
        logger.error(f"{md_path_obj}不存在!")
        raise FileNotFoundError(f"{md_path_obj}不存在!")
    # 从md_path中读取异常->md_content
    md_content = md_path_obj.read_text(encoding="utf-8")
    # 将md_content放到状态中（可选）
    state["md_content"] = md_content
    # 获取存放md图片的路径
    md_images_dir_obj = md_path_obj.parent / "images"
    # 返回
    return md_content, md_path_obj, md_images_dir_obj

@step_log("step_2_scan_images")
def step_2_scan_images(md_content: str, md_images_dir_obj: Path) -> list[tuple[str, str, tuple[str, str]]]:
    # 用于存储返回数据的列表
    image_info_list = []
    # 对图片目录下的所有图片进行遍历
    for image_file_obj in md_images_dir_obj.iterdir():
        # 获取图片名
        image_name = image_file_obj.name
        # 获取图片路径
        image_path = str(image_file_obj)
        # 过滤非图片格式
        if not is_supported_image(image_name):
            logger.warning(f"跳过非图片文件：{image_name}")
            continue
        # 使用正则表达式到md_content找到对应的图片位置
        # re.compile(), 一句话：**把正则表达式（pattern）提前编译成一个正则对象，重复多次匹配时，提升性能，也方便复用**
        # re.escape()一句话：**自动把字符串里所有正则特殊符号，全部转义，变成普通文本字符**。
        rep = re.compile(r"!\[.*?\]\(.*?"+re.escape(image_name)+r".*?\)")
        search_match = rep.search(md_content)
        if not search_match:
            # 为空,真没有匹配到
            logger.warning(f"{image_name}没有被md_content引用,跳过,直接下一次!!")
            continue
        # 获取匹配内容的起始下标位置
        start = search_match.start()
        # 获取匹配内容的结束下标位置
        end = search_match.end()
        # 获取图片上文信息  起始位置向前截取100个字符
        pre_content = md_content[max(0, start - 100):start]
        # 获取图片下文信息  结束位置向后截取100个字符
        post_content = md_content[end:min(end + 100, len(md_content))]
        logger.debug(f"{image_name}在md_content被引用,引用的位置:{start}:{end},截取的上文:{pre_content} , 下文:{post_content}")
        # 封装元组并放到返回列表中
        image_info_list.append((image_name, image_path, (pre_content, post_content)))
    # 返回
    logger.info(f"所有图片的上下文信息已经识别完毕,数量为:{len(image_info_list)}")
    return image_info_list

@step_log("step_3_image_summary")
def step_3_image_summary(image_info_list, root_folder) -> dict[str, str]:

    # 定义一个接收返回数据的字典
    summary_image_dict: dict[str, str] = {}
    # 获取模型客户端对象
    vl_model = get_llm_client(lm_config.vl_model)
    # 对图片信息列表进行遍历
    for image_name, image_path, image_content in image_info_list:
        # 通过提示词工具类加载提示词
        prompt_text = load_prompt(name="image_summary", root_folder=root_folder, image_content=image_content)
        # 封装HumanMessage
        # image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
        # image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
        image_path_obj = Path(image_path)
        image_data = base64.b64encode(image_path_obj.read_bytes()).decode("utf-8")

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{guess_type(image_name)[0]};base64,{image_data}"},
                },
            ]
        )
        # 封装调用链
        chains = vl_model | StrOutputParser()
        # 调用获取结果
        # 添加范围内限制(调用模型的时候，使用滑动窗口限速器对调用频率进行显示）
        apply_api_rate_limit()
        image_summary = chains.invoke([message])
        # 将图片名称和摘要放到字典中
        summary_image_dict[image_name] = image_summary
        logger.debug(f"完成:{image_name}的视觉识别,对应的含义:{image_summary}")
    # 返回
    return summary_image_dict



@step_log("step_4_upload_images_get_url")
def step_4_upload_images_get_url(image_info_list, stem):
    # 获取minio客户端
    minio_client = get_minio_client()
    # 查看置顶目录下的所有图片对象
    objects = minio_client.list_objects(
        bucket_name=minio_config.bucket_name,
        # /upload-images/文件名  前缀在指定的时候，不能以/开始
        prefix=minio_config.minio_img_dir[1:] + "/" + stem,
        recursive=True
    )
    # for obj in objects:
    #     logger.error(obj)
    delete_object_list = [DeleteObject(obj.object_name) for obj in objects]
    # # 删除对应目录下的所有图片对象
    errors = minio_client.remove_objects(
        bucket_name=minio_config.bucket_name,
        delete_object_list=delete_object_list
    )
    # 返回生成器，需要通过for循环触发执行删除的操作
    for error in errors:
        logger.warning(f"删除图片出现问题:{error}")
    # 重新上传
    image_url_dict: dict[str, str] = {}
    for image_name, image_path, _ in image_info_list:
        try:
            # fput_object(bucket_name, object_name, file_path, content_type=”application/octet-stream”,
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=minio_config.minio_img_dir + "/" + stem + "/" + image_name,  # 对象会决定在minio的中显示 桶名/前缀/文件/图片名
                file_path=image_path,
                content_type=guess_type(image_name)[0]
            )
            image_url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}{minio_config.minio_img_dir}/{stem}/{image_name}"

            image_url_dict[image_name] = image_url
            logger.debug(f"{image_name}已经完成上传,对应的地址为:{image_url}")
        except Exception as e:
            logger.warning(f"{image_name}上传失败,跳过,继续下一张图片传递!!")
    # 3.记录图片和对应的访问地址即可
    return image_url_dict


def step_5_md_content_image_replace(md_content, summary_image_dict, image_url_dict):
    # 对图片字典进行遍历
    for image_name, image_summary in summary_image_dict.items():
        # 获取图片对应的网络地址
        image_url = image_url_dict.get("image_url")
        # 定义正则表达式
        reg = re.compile(r"!\[.*?\]\(.*?"+re.escape(image_name)+r".*?\)")
        # 使用正则进行替换图片
        md_content = reg.sub(lambda _: f"![{image_summary}]({image_url})", md_content)
        logger.debug(f"已经完成:{image_name}图片的替换,替换入的描述:{image_summary},替换的地址:{image_url}")
    return md_content
@step_log("step_6_backup_new_md_content")
def step_6_backup_new_md_content(md_content_new, md_path_obj):
    # 拼接新的md文件路径
    md_path_obj_new = md_path_obj.with_name(f"{md_path_obj.stem} _new.md")
    # 将新的md文件内容写到指定的路径文件上
    md_path_obj_new.write_text(encoding="utf-8", data=md_content_new)
    logger.info(f"已经将新的md_content内容备份到:{str(md_path_obj_new)}")
    return md_path_obj_new
@node_log("node_md_img")
def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. (可选) 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """
    # TODO 1.添加节点到运行时列表
    add_running_task(state.get("task_id"), "node_md_img")
    # TODO 2.从状态中获取数据并进行校验  获取md_content, md_oath_obj, md_images_dir_obj
    md_content, md_path_obj, md_images_dir_obj = step_1_validate_and_get_data(state)
    # 判断解析后的md文件是否存在图片，如果不存在，直接跳过当前节点
    if not md_images_dir_obj.is_dir() or len(list(md_images_dir_obj.iterdir())) == 0:
        logger.info(f"{md_path_obj}对应的md,没有图片内容,无需后续处理,直接跳出!!")
        # 添加节点到已完成列表
        add_done_task(state.get("task_id"), "node_md_img")
        return state
    # TODO 3.获取图片信息和上下文 list[tuple(图片名，图片路径，tuple（上文，下文））
    # list((图片名,图片地址,(前缀,后缀)))  =  scan_images(md_content,md_images_dir_obj)
    image_info_list: list[tuple[str, str, tuple[str, str]]] = step_2_scan_images(md_content, md_images_dir_obj)
    # 每张图片 ->  图片名 图片的完整地址  pre = xxxxxxxxx  post = jjjjjjjjjjjjjjjjj
    # TODO 4.调用视觉模型生成图片摘要信息  dict{k：图片名，v：图片对应的摘要}
    image_summary_dict: dict[str, str] = step_3_image_summary(image_info_list, md_path_obj.stem)
    # TODO 5.将图片上传到minio服务器  dict{k:图片名，v:图片在minio服务器上的网络地址}
    image_url_dict: dict[str, str] = step_4_upload_images_get_url(image_info_list, md_path_obj.stem)
    # TODO 6.对md文件中图片的内容进行替换
    # summary_image_dict -> image_name : 图片的描述  image_url_dict  image_name : url
    md_content_new: str = step_5_md_content_image_replace(md_content, image_summary_dict, image_url_dict)
    # TODO 7.对新的md进行磁盘持久化存储
    md_path_obj_new: Path = step_6_backup_new_md_content(md_content_new, md_path_obj)
    # TODO 8.更新状态  md_content  md_path
    state["md_content"] = md_content_new
    state["md_path"] = str(md_path_obj_new)
    # TODO 9.添加节点到已完成列表
    add_done_task(state.get("task_id"), "node_md_img")
    return state

if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from utils.path_util import PROJECT_ROOT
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
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")