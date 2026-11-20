"""notebook 公共工具：整个教程系列唯一的一份 preamble。

notebook 里统一这样引入（**不要**把这里的代码复制进 notebook）：

    import sys
    from pathlib import Path
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "_nb_common.py").exists():
            sys.path.insert(0, str(p))
            break
    import _nb_common as nb

设计原则
--------
1. **降级可见**：环境探测失败要在首屏就报出来，不要等到第 10 个 cell 才炸。
   端点不可达、模型不存在、工具调用能力缺失——每种都有自己的判定函数。
2. **模型只在这里构造一次**：参数全部从 `.env` 读，换模型/换端点不用改 notebook。
3. **每次 LLM 调用都计时**：CPU 推理很慢，学员得看到真实代价（本机热身后约 10–20 秒/次）。
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 仓库根目录

# --------------------------------------------------------------------------
# 1. 环境
# --------------------------------------------------------------------------


def load_env() -> Path:
    """读仓库根目录的 .env。已经存在同名环境变量时以环境变量为准。"""
    from dotenv import load_dotenv

    env_path = ROOT / ".env"
    load_dotenv(env_path, override=False)
    return env_path


def env_value(key: str, default: str | None = None) -> str | None:
    """读环境变量并去掉 .env 里常见的引号。"""
    raw = os.getenv(key, default)
    if raw is None:
        return None
    return raw.strip().strip('"').strip("'")


def model_name() -> str:
    return env_value("LLM_MODEL_ID", "qwen3:latest") or "qwen3:latest"


def base_url() -> str:
    return env_value("LLM_BASE_URL", "http://localhost:11434/v1") or "http://localhost:11434/v1"


def endpoint_up(timeout: float = 2.0) -> bool:
    """TCP 探活：端点端口通不通。不通就说明本地 Ollama 没起。"""
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(base_url())
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _pkg_version(name: str) -> str:
    """报版本号：先问 importlib.metadata（发行版名），再退回模块的 __version__。

    langgraph 这类包的模块上不挂 __version__，只查属性会得到 "unknown"。
    """
    dist_name = name.replace("_", "-")
    try:
        return importlib.metadata.version(dist_name)
    except Exception:  # noqa: BLE001 - 发行版名和导入名不一定一致，换下一路
        pass
    try:
        module = __import__(name)
    except Exception:  # noqa: BLE001 - 探测失败就是"没装"，不该炸
        return "MISSING"
    return getattr(module, "__version__", "unknown")


def env_fingerprint(check_endpoint: bool = True) -> dict:
    """本次运行的环境指纹。所有结论都挂在它上面，别在 notebook 里另写一份。"""
    load_env()
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(terse=True),
        "interpreter": sys.executable,
        "langchain": _pkg_version("langchain"),
        "langchain_core": _pkg_version("langchain_core"),
        "langgraph": _pkg_version("langgraph"),
        "langchain_openai": _pkg_version("langchain_openai"),
        "model": model_name(),
        "base_url": base_url(),
        "api_key_set": bool(env_value("LLM_API_KEY")),
        "timeout_s": env_value("LLM_TIMEOUT", "300"),
    }
    if check_endpoint:
        info["endpoint_reachable"] = endpoint_up()
    return info


def show_fingerprint(check_endpoint: bool = True) -> dict:
    """打印环境指纹，并把不可用的项明确标成 ❌（降级可见）。"""
    info = env_fingerprint(check_endpoint=check_endpoint)
    width = max(len(k) for k in info)
    for key, value in info.items():
        print(f"{key:<{width}} : {value}")
    if check_endpoint and not info.get("endpoint_reachable"):
        print(
            "\n❌ 端点不可达：%s\n"
            "   本教程默认用本机 Ollama（CPU 推理）。启动方式见 ch00 第 2 节。" % info["base_url"]
        )
    if info["langchain"] == "MISSING":
        print("\n❌ 没有安装 langchain：请先按 ch00 第 2 节装依赖。")
    return info


def require_ready() -> dict:
    """后续 notebook 的首个 cell 调它：不满足前置条件就**立刻**失败，并说清缺什么。"""
    info = show_fingerprint()
    problems = []
    if info["langchain"] == "MISSING":
        problems.append("langchain 未安装")
    if not info.get("endpoint_reachable"):
        problems.append(f"LLM 端点不可达：{info['base_url']}（Ollama 没启动？）")
    if not info["api_key_set"]:
        problems.append("LLM_API_KEY 未设置（Ollama 用任意非空值即可）")
    if problems:
        raise RuntimeError("前置条件不满足：\n  - " + "\n  - ".join(problems))
    return info


# --------------------------------------------------------------------------
# 2. 模型
# --------------------------------------------------------------------------


def make_model(temperature: float = 0.0, timeout: int | None = None, **overrides):
    """构造本教程统一使用的 ChatOpenAI（OpenAI 兼容端点，本机是 Ollama）。

    为什么显式构造 ChatOpenAI 而不是 `init_chat_model("openai:xxx")`：
      `"provider:model"` 短写法走不到自定义 base_url，官方推荐的写法是把
      `model=` / `model_provider=` / `base_url=` 分开传（见注 1）。
    为什么固定 temperature=0：教程里的输出要能对得上，随机性只会让学员怀疑自己。
    """
    from langchain_openai import ChatOpenAI

    load_env()
    kwargs = dict(
        model=model_name(),
        api_key=env_value("LLM_API_KEY", "ollama") or "ollama",
        base_url=base_url(),
        temperature=temperature,
        timeout=timeout or int(env_value("LLM_TIMEOUT", "300") or 300),
        max_retries=2,
    )
    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)


# --------------------------------------------------------------------------
# 3. 计时 / 断言 / 打印
# --------------------------------------------------------------------------


@contextmanager
def timer(label: str):
    """with nb.timer("一次 invoke"): ... → 打印 [耗时] 一次 invoke：12.3s"""
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"[耗时] {label}：{time.perf_counter() - start:.1f}s")


def check(condition: bool, message: str) -> bool:
    """本教程的"对拍"断言：不成立就抛错，成立就打印一行 ✅。

    为什么不直接 assert：assert 被 `python -O` 吃掉，而且看不出通过了什么。
    """
    if condition:
        print(f"✅ {message}")
    else:
        raise AssertionError(f"❌ {message}")
    return condition


def text_of(message) -> str:
    """统一取一条消息的纯文本。

    v1 里 `content` 可能是字符串、也可能是结构块列表；`text` 是归一化后的属性。
    教学代码里永远用这个函数，学员就不会在各处踩 `content` 形态不一致的坑。
    """
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return text
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def brief(message, limit: int = 160) -> str:
    """截断预览，避免一条长消息把 notebook 输出撑爆。"""
    text = " ".join(text_of(message).split())
    return text if len(text) <= limit else text[:limit] + "…"


def show_messages(messages, limit: int = 160) -> None:
    """把一条消息轨迹按 [i] 类型 + 关键字段打印出来——本教程最常用的观察窗口。"""
    for i, msg in enumerate(messages):
        name = type(msg).__name__
        print(f"[{i}] {name}")
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for call in tool_calls:
                print(f"      tool_calls → {call['name']}({call['args']})  id={call.get('id')}")
        tool_call_id = getattr(msg, "tool_call_id", None)
        if tool_call_id:
            print(f"      tool_call_id = {tool_call_id}")
        text = brief(msg, limit)
        if text:
            print(f"      text: {text}")


def hr(title: str = "", width: int = 72) -> None:
    """分节打印，让 notebook 输出能一眼看到边界。"""
    if title:
        print(f"\n{'─' * 3} {title} {'─' * max(0, width - len(title) - 5)}")
    else:
        print("─" * width)
