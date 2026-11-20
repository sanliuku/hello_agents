"""批量执行 `notebooks/langchain/*.ipynb`，把输出写回原文件，并记一份运行指纹。

用法（仓库根目录）：

    .\\.venv\\Scripts\\python.exe scripts\\nb_run.py notebooks\\langchain --manifest
    .\\.venv\\Scripts\\python.exe scripts\\nb_run.py notebooks\\langchain\\ch00-setup-and-map.ipynb
    .\\.venv\\Scripts\\python.exe scripts\\nb_run.py notebooks\\langchain --only ch00
    .\\.venv\\Scripts\\python.exe scripts\\nb_run.py notebooks\\langchain --kernel   # 用真内核（不在沙箱里时）

两种执行模式，为什么默认不是内核
--------------------------------
默认 **in-process**：在一个 Python 进程里按顺序 `exec` 每个 code cell，捕获 stdout/stderr 与异常，
再把 outputs 写回 .ipynb。理由是本仓库的受限沙箱下 jupyter_client 起内核会失败
（`PermissionError: (5, 'SetFileSecurity', '拒绝访问。')`——它在 Windows 上要给子进程设安全描述符）。
in-process 执行对"验证 notebook 能不能跑通"完全等价，且不依赖内核。

`--kernel` 走 nbclient + 真内核：**你在自己机器上（没有这层沙箱）想看执行计数、富输出时才用**。
它需要 ipykernel（已在 .venv 里）。

其它要点
--------
1. 工作目录固定为**仓库根**：notebook 里的 `Path.cwd()` 因此能直接找到 `notebooks/_nb_common.py`。
2. 一个 notebook 失败不影响其它：逐条记录，最后汇总，退出码非 0。
3. 记录耗时：CPU 推理很慢，"这条 notebook 要跑几分钟"是学员必须知道的事实。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KERNEL_NAME = "hello-agents"


def ensure_kernel() -> Path:
    """在仓库内写一份 kernelspec，指向当前解释器（也就是 .venv 的 python）。"""
    kernel_dir = ROOT / ".jupyter" / "kernels" / KERNEL_NAME
    kernel_dir.mkdir(parents=True, exist_ok=True)
    kernel = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python (hello_agents .venv)",
        "language": "python",
    }
    (kernel_dir / "kernel.json").write_text(json.dumps(kernel, indent=2), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter")
    return kernel_dir


def collect(targets: list[str], only: list[str] | None) -> list[Path]:
    files: list[Path] = []
    for target in targets:
        path = (ROOT / target).resolve() if not Path(target).is_absolute() else Path(target)
        if path.is_dir():
            files.extend(sorted(path.glob("*.ipynb")))
        elif path.suffix == ".ipynb":
            files.append(path)
    if only:
        files = [f for f in files if any(token in f.name for token in only)]
    return files


# ---------------------------------------------------------------- in-process 模式


def _stream(text: str, name: str = "stdout") -> dict:
    return nbf.v4.new_output("stream", name=name, text=text)


def _error_outputs(exc: BaseException) -> list[dict]:
    tb = exc.__traceback__
    lines = traceback.format_exception(type(exc), exc, tb)
    return [
        nbf.v4.new_output(
            "error",
            ename=type(exc).__name__,
            evalue=str(exc),
            traceback=[line.rstrip("\n") for line in lines],
        )
    ]


def run_one_inprocess(path: Path) -> dict:
    nb = nbf.read(path, as_version=4)
    record = {"notebook": str(path.relative_to(ROOT)), "status": "OK", "cells": len(nb.cells), "mode": "inprocess"}
    # 命名空间必须是 __main__ 的真身：pydantic / typing.get_type_hints 解析
    # TypedDict 注解时走 sys.modules[cls.__module__].__dict__，若这里给一个新 dict，
    # 注解里的名字（如 Annotated）就解析不到，会误报 NameError。真内核的 cell
    # 命名空间本来就是 __main__.__dict__，这里照抄。
    namespace: dict = getattr(sys.modules.get("__main__"), "__dict__", None) or {"__name__": "__main__"}
    namespace["__name__"] = "__main__"
    namespace["__file__"] = str(path)
    previous_cwd = Path.cwd()
    sys.path.insert(0, str(ROOT))
    started = time.perf_counter()
    failed_cell = None
    cell_count = 0
    try:
        os.chdir(ROOT)
        for index, cell in enumerate(nb.cells):
            if cell.get("cell_type") != "code":
                continue
            cell_count += 1
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(source)
            cell["outputs"] = []
            cell["execution_count"] = cell_count
            cell_started = time.perf_counter()
            buffer_out, buffer_err = io.StringIO(), io.StringIO()
            try:
                code = compile(source, f"{path.name}:cell{index}", "exec")
                with contextlib.redirect_stdout(buffer_out), contextlib.redirect_stderr(buffer_err):
                    exec(code, namespace)  # noqa: S102 - 这就是执行 notebook 的方式
            except BaseException as exc:  # noqa: BLE001 - 要把失败位置报清楚，而不是吞掉
                stdout_text = buffer_out.getvalue()
                if stdout_text:
                    cell["outputs"].append(_stream(stdout_text))
                cell["outputs"].extend(_error_outputs(exc))
                cell.setdefault("metadata", {})["execution"] = {
                    "duration_s": round(time.perf_counter() - cell_started, 2),
                    "status": "error",
                }
                failed_cell = {
                    "index": index,
                    "ename": type(exc).__name__,
                    "evalue": str(exc)[:400],
                    "source_head": source[:200],
                }
                raise
            else:
                stdout_text = buffer_out.getvalue()
                stderr_text = buffer_err.getvalue()
                if stdout_text:
                    cell["outputs"].append(_stream(stdout_text))
                if stderr_text:
                    cell["outputs"].append(_stream(stderr_text, "stderr"))
                cell.setdefault("metadata", {})["execution"] = {
                    "duration_s": round(time.perf_counter() - cell_started, 2),
                    "status": "ok",
                }
    except BaseException as exc:  # noqa: BLE001
        record["status"] = "FAIL"
        record["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        record["failed_cell"] = failed_cell
    finally:
        os.chdir(previous_cwd)
        record["duration_s"] = round(time.perf_counter() - started, 1)
        nbf.write(nb, path)  # 成功失败都写回：学员打开能看到输出，也能看到断在哪
    return record


# ---------------------------------------------------------------- 内核模式


def run_one_kernel(path: Path, timeout: int) -> dict:
    from nbclient import NotebookClient

    nb = nbf.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name=KERNEL_NAME,
        allow_errors=False,
        record_timing=True,
        resources={"metadata": {"path": str(ROOT)}},
    )
    record = {"notebook": str(path.relative_to(ROOT)), "status": "OK", "cells": len(nb.cells), "mode": "kernel"}
    started = time.perf_counter()
    try:
        client.execute()
        record["duration_s"] = round(time.perf_counter() - started, 1)
        nbf.write(nb, path)
    except Exception as exc:  # noqa: BLE001
        record["duration_s"] = round(time.perf_counter() - started, 1)
        record["status"] = "FAIL"
        record["error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        failed_cell = None
        for index, cell in enumerate(nb.cells):
            if cell.get("cell_type") != "code":
                continue
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    failed_cell = {
                        "index": index,
                        "ename": output.get("ename"),
                        "evalue": str(output.get("evalue"))[:400],
                        "source_head": "".join(cell.get("source", ""))[:200],
                    }
        record["failed_cell"] = failed_cell
        nbf.write(nb, path)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="执行教程 notebook 并校验")
    parser.add_argument("targets", nargs="+", help="notebook、目录，或相对仓库根的路径")
    parser.add_argument("--only", nargs="*", default=None, help="只跑文件名包含这些片段的 notebook")
    parser.add_argument("--timeout", type=int, default=900, help="内核模式下单个 cell 的超时（秒）")
    parser.add_argument("--kernel", action="store_true", help="用真 Jupyter 内核执行（需离开受限沙箱）")
    parser.add_argument("--manifest", action="store_true", help="把运行指纹写进 manifests/")
    args = parser.parse_args(argv)

    if args.kernel:
        ensure_kernel()
    files = collect(args.targets, args.only)
    if not files:
        print("没有匹配到任何 .ipynb")
        return 1

    mode = "kernel" if args.kernel else "in-process"
    print(f"待执行 {len(files)} 条 notebook，模式 {mode}，解释器 {sys.executable}\n")
    records = []
    for path in files:
        print(f"▶ {path.name} …", flush=True)
        record = run_one_kernel(path, args.timeout) if args.kernel else run_one_inprocess(path)
        records.append(record)
        if record["status"] == "OK":
            print(f"  [OK]   {record['duration_s']}s\n")
        else:
            print(f"  [FAIL] {record['duration_s']}s  {record['error']}")
            cell = record.get("failed_cell")
            if cell:
                print(f"         失败 cell #{cell['index']}: {cell['ename']}: {cell['evalue']}")
            print()

    ok = sum(1 for r in records if r["status"] == "OK")
    print(f"执行完成：{ok}/{len(records)} 通过")

    if args.manifest:
        manifests = ROOT / "manifests"
        manifests.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d-%H%M%S")
        payload = {
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "interpreter": sys.executable,
            "mode": mode,
            "kernel": KERNEL_NAME if args.kernel else None,
            "results": records,
        }
        out = manifests / f"{stamp}-nbrun.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"manifest → {out.relative_to(ROOT)}")

    return 0 if ok == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
