import gc
import threading
from pathlib import Path

from FlagEmbedding import FlagReranker
from transformers import AutoTokenizer
from common.config.reranker_config import reranker_config
from common.logging.logger import logger

_reranker_model = None
_reranker_lock = threading.Lock()

# 只用 tokenizer 时不应该把 ~1.1GB 的打分模型一起拉起来
_tokenizer = None
_tokenizer_lock = threading.Lock()

_model_path = None
_model_path_lock = threading.Lock()


def _resolve_reranker_path() -> str:
    """
    解析 reranker 模型路径。

    huggingface_hub 会把「看起来像本地路径但目录不存在」的字符串当成 repo id 去校验，
    从而抛出难懂的 HFValidationError（Windows 路径含 : 和反斜杠必然不合法）。
    这里提前判断并给出明确错误。
    """
    global _model_path
    if _model_path is not None:
        return _model_path
    with _model_path_lock:
        if _model_path is not None:
            return _model_path

        raw = (reranker_config.bge_reranker_large or "").strip()
        if not raw:
            raise ValueError(
                "未配置 BGE_RERANKER_LARGE。请在 .env 中填写本地模型目录或 HuggingFace repo id。"
            )

        # 判断是否像本地路径：Windows 盘符 / 反斜杠 / 正斜杠绝对路径 / ./ ../
        looks_local = (
            (len(raw) > 1 and raw[1] == ":")
            or "\\" in raw
            or raw.startswith("/")
            or raw.startswith("./")
            or raw.startswith("../")
        )
        if looks_local:
            p = Path(raw)
            if not p.is_dir():
                raise FileNotFoundError(
                    f"reranker 本地模型目录不存在：{raw}\n"
                    "请检查 .env 的 BGE_RERANKER_LARGE："
                    "① 模型是否被移动到别处/删除（可从回收站还原）；"
                    "② 或改指向已存在的目录，例如 D:/user/modelscope_cache/models/rerank_base。"
                )
            # 用 posix 风格路径，兼容 transformers 对本地目录的判定
            _model_path = p.resolve().as_posix()
        else:
            # HuggingFace / ModelScope repo id，交给 from_pretrained 自行处理
            _model_path = raw

        logger.info(f"reranker 模型路径已解析：{_model_path}")
        return _model_path


def _get_reranker_tokenizer():
    """单独缓存轻量 tokenizer，用于 compute_token_number 等纯分词场景。"""
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer
    with _tokenizer_lock:
        if _tokenizer is None:
            path = _resolve_reranker_path()
            _tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=Path(path).is_dir())
        return _tokenizer


def get_reranker_model():
    """获取 FlagReranker 单例（并发安全的双重检查锁）。"""
    global _reranker_model
    if _reranker_model is not None:
        return _reranker_model
    with _reranker_lock:
        if _reranker_model is not None:
            return _reranker_model

        device = reranker_config.bge_reranker_device or "cpu"
        use_fp16 = bool(reranker_config.bge_reranker_fp16)
        if device == "cpu" and use_fp16:
            # CPU 上 fp16 会触发 LayerNormKernelImpl 未实现，强制回退 fp32
            logger.warning("CPU 设备不支持 fp16 推理，已自动关闭 BGE_RERANKER_FP16")
            use_fp16 = False

        _reranker_model = FlagReranker(
            model_name_or_path=_resolve_reranker_path(),
            device=device,
            use_fp16=use_fp16
        )
        return _reranker_model


def release_reranker_model():
    """释放 reranker 单例，回收约 1.1~2.2GB 内存（低频导入流程可在用完后调用）。"""
    global _reranker_model
    with _reranker_lock:
        _reranker_model = None
    gc.collect()


def compute_token_number(content: str):
    """
      计算字符串对应的token的数量
    :param content:
    :return:
    """
    tokenizer = _get_reranker_tokenizer()
    token_list = tokenizer.encode(content or "", add_special_tokens=False)
    return len(token_list)
