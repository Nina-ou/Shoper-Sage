import os
import shutil
import uuid
from datetime import datetime
from importlib.metadata import files
from pathlib import Path
from typing import Any
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from starlette.middleware.cors import CORSMiddleware
from processor.import_processor.state import get_default_state
from common.logging.logger import logger
from utils.task_utils import *
from processor.import_processor.main_graph import kb_import_app
from utils.path_util import PROJECT_ROOT
from utils.lm.embedding_utils import release_bge_m3_ef

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# 定义fastapi对象
app = FastAPI()

@app.exception_handler(RequestValidationError)
async def handle_validation_err(request, exc: RequestValidationError):
    logger.error(f"===== 422校验错误详情 =====")
    logger.error(f"url: {request.url}")
    logger.error(f"errors: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()}
    )



# 跨域配置，服务器端放行
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------
# 静态页面路由：返回文件导入前端页面import.html
# 访问地址：http://localhost:8000/import.html
# --------------------------
@app.get("/import.html")
def import_page():
    import_page_path = PROJECT_ROOT / "page" / "import.html"
    return FileResponse(import_page_path, media_type="text/html")

# 调用langgraph执行流程---后台任务
def run_graph_task(task_id:str,local_dir:str, local_file_path:str,is_pdf: bool, is_md: bool):
    try:
        # 更新全局状态为处理中
        update_task_status(task_id, TASK_STATUS_PROCESSING, )
        # 创建状态对象
        init_state = get_default_state()
        # 初始化状态中的属性
        init_state["task_id"] = task_id
        init_state["is_stream"] = False
        init_state["local_dir"] = local_dir
        init_state["local_file_path"] = local_file_path
        init_state["is_pdf_read_enabled"] = is_pdf
        init_state["is_md_read_enabled"] = is_md

        for event in kb_import_app.stream(init_state, stream_mode="updates"):
            for node_name, node_result in event.items():
                # 记录每个节点完成的日志，包含任务ID和节点名，方便追踪执行顺序
                logger.info(f"[{task_id}] LangGraph节点执行完成：{node_name}")
                # 将完成的节点名加入【已完成列表】，前端轮询/status/{task_id}可实时获取
                add_done_task(task_id, node_name)
        # 更新全局状态为已完成
        update_task_status(task_id, TASK_STATUS_COMPLETED)
        logger.info(f"[{task_id}] LangGraph全流程执行完毕，任务完成")
    except Exception as e:
        # 更新全局状态为失败
        update_task_status(task_id, TASK_STATUS_FAILED)
        logger.error(f"[{task_id}] LangGraph全流程执行失败，异常信息：{str(e)}", exc_info=True)
    finally:
        # 文档导入是低频操作，任务结束后释放 BGE-M3（约 2GB+），
        # 避免导入服务常驻占用内存，导致同机的查询服务加载模型时 OOM
        try:
            release_bge_m3_ef()
        except Exception as e:
            logger.warning(f"[{task_id}] 释放 BGE-M3 模型失败：{e}")



# 文件上传处理接口  /upload
# 注意：如果要接收前端上传的文件，在处理函数的形参中，声明的参数类型应该是UploadFile;
# 如果要上传多个文件，参数类型是list[UploadFile]
# 要求，形参的名字和前端页面 文件名必须要一致
# background_tasks后台任务
@app.post("/upload")
async def upload_file(file: list[UploadFile], background_tasks: BackgroundTasks):
    # 获取当前日期字符串 形式：年月日
    today_str = datetime.now().strftime("%Y%m%d")
    date_based_root_dir = PROJECT_ROOT / "output" / today_str

    # 定义task_ids
    task_ids = []
    # 对多个文件进行遍历
    for single_file in file:
        # 生成不会重复的随机数
        task_id = str(uuid.uuid4())
        # 将当前任务ID添加到列表中
        task_ids.append(task_id)
        filename = single_file.filename
        logger.info(f"[{task_id}] 开始处理上传文件，文件名：{single_file.filename}，文件类型：{single_file.content_type}")
        add_running_task(task_id, "upload_file")
        # 4. 构建该任务的本地独立目录：output/YYYYMMDD/TaskID，避免多文件重名冲突
        task_local_dir: Path = date_based_root_dir / task_id
        task_local_dir.mkdir(parents=True, exist_ok=True)
        # 5. 构建上传文件的本地保存绝对路径
        local_file_abs_path: Path = task_local_dir / single_file.filename
        # 获取当前上传文件的字节数据
        data = await single_file.read()
        local_file_abs_path.write_bytes(data)


        add_done_task(task_id, "upload_file")
        logger.info(f"[{task_id}] 文件已保存至本地，路径：{local_file_abs_path}")

        # ✅ 根据后缀自动判断开启哪个分支
        suffix = Path(single_file.filename).suffix.lower()
        is_pdf = suffix == ".pdf"
        is_md = suffix == ".md"

        if not is_pdf and not is_md:
            logger.error(f"[{task_id}] 文件后缀不支持：{suffix}")
            update_task_status(task_id, TASK_STATUS_FAILED)
            continue
        # 以异步的方式执行langgraph的调用流程
        background_tasks.add_task(run_graph_task, task_id, str(task_local_dir), str(local_file_abs_path),is_pdf,is_md)
        logger.info(f"[{task_id}] 已将LangGraph全流程加入后台任务，任务已启动,is_pdf={is_pdf}")
    return {
        "code": 200,
        "message": f"success",
        "task_ids": task_ids
    }


# 获取节点，全局状态  /status/${taskId}
@app.get("/status/{task_id}")
async def get_status(task_id: str):
    # 获取当前任务正在运行的节点
    running_task_list: list[str] = get_running_task_list(task_id)
    # 获取当前任务已经完成的节点
    done_task_list: list[str] = get_done_task_list(task_id)
    # 获取任务的全局状态  --processing/completed/failed
    task_status = get_task_status(task_id)

    return {
        "code": 200,
        "task_id": task_id,
        "done_list": done_task_list,
        "running_list": running_task_list,
        "status": task_status
    }
if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.2", port=8000)