"""把 `scripts/nbgen/chXX.py` 的 cell 清单渲染成 `notebooks/langchain/*.ipynb`。

用法（仓库根目录）：

    .\\.venv\\Scripts\\python.exe scripts\\nbgen\\build.py           # 全部章节
    .\\.venv\\Scripts\\python.exe scripts\\nbgen\\build.py ch00      # 只渲染某一章

为什么要"用脚本生成"而不是手写 .ipynb：
  .ipynb 是 JSON，diff 起来满屏都是转义；内容都写在这里，一屏能看完一章，
  改一个错字不用碰 JSON。**注意：.ipynb 是产物，别在 Jupyter 里改完就当源文件**
  ——要长期维护就改这里再重渲染，否则两边会分叉。

每章模块的约定
--------------
    TITLE = "ch00 · 环境与地图"          # 写进第一个 markdown cell
    OUT   = "ch00-setup-and-map"        # 输出文件名（不含 .ipynb）
    CELLS = [("md", "..."), ("code", "...")]   # 顺序即 notebook 顺序
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_DIR = ROOT / "notebooks" / "langchain"
KERNEL_NAME = "hello-agents"
KERNEL_DISPLAY = "Python (hello_agents .venv)"


def load_spec(path: Path):
    """按文件路径加载章节模块（不用 import 包，避免要写 __init__.py）。"""
    spec = importlib.util.spec_from_file_location(f"_nbgen_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_one(path: Path) -> Path:
    module = load_spec(path)
    title = getattr(module, "TITLE", path.stem)
    out_name = getattr(module, "OUT", path.stem)
    cells = getattr(module, "CELLS", None)
    if not cells:
        raise RuntimeError(f"{path.name} 没有 CELLS")

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "name": KERNEL_NAME,
        "display_name": KERNEL_DISPLAY,
        "language": "python",
    }
    nb.metadata["language_info"] = {"name": "python", "version": sys.version.split()[0]}
    nb.metadata["nbgen"] = {"source": f"scripts/nbgen/{path.name}", "title": title}

    for index, (kind, source) in enumerate(cells):
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(source.strip("\n")))
        elif kind == "code":
            nb.cells.append(nbf.v4.new_code_cell(source.strip("\n")))
        else:
            raise RuntimeError(f"{path.name} 第 {index} 个 cell 的类型 {kind!r} 不认识（只认 md / code）")

    nbf.validate(nb)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / f"{out_name}.ipynb"
    nbf.write(nb, target)
    return target


def main(argv: list[str]) -> int:
    wanted = [a for a in argv if not a.startswith("-")]
    specs = sorted(HERE.glob("ch*.py"))
    if wanted:
        specs = [p for p in specs if p.stem in wanted or any(p.stem.startswith(w) for w in wanted)]
    if not specs:
        print("没有找到任何章节模块（scripts/nbgen/ch*.py）")
        return 1

    results = []
    for spec_path in specs:
        try:
            target = build_one(spec_path)
            rel = target.relative_to(ROOT)
            cells = len(nbf.read(target, as_version=4).cells)
            results.append((spec_path.name, "OK", f"{rel} （{cells} 个 cell）"))
            print(f"[OK]   {spec_path.name} -> {rel} （{cells} 个 cell）")
        except Exception as exc:  # noqa: BLE001 - 一章坏了不该挡住其它章
            results.append((spec_path.name, "FAIL", f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {spec_path.name}: {type(exc).__name__}: {exc}")

    failed = [r for r in results if r[1] != "OK"]
    print(f"\n渲染完成：{len(results) - len(failed)} 成功 / {len(failed)} 失败")
    (ROOT / ".tmp").mkdir(exist_ok=True)
    (ROOT / ".tmp" / "nb_build_last.json").write_text(
        json.dumps([{"module": m, "status": s, "detail": d} for m, s, d in results],
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
