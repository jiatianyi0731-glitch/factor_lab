"""模拟盘的 git 操作：只提交自己的路径，绝不碰别人的改动。

* 先 ``git add -- <自己的路径>``，再 ``git commit -m ... -- <自己的路径>``（只提交这些路径，
  别的会话已经暂存或没暂存的改动原样留着）。
* 遇到 ``index.lock``（别的会话正在用 git）就等几秒重试。
* 不用 ``git add -A``、``stash``、``checkout``、``reset``，也不 push。
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

# 生成持仓时用到的代码。有未提交的改动时拒绝写账本（否则记录里的提交号对不上实际运行的代码）
CODE_PATHS = [
    "paper", "capstone/spec.py", "capstone/portfolio.py", "capstone/engine.py", "config.py", "features.py",
    "labels.py", "models.py", "cv.py", "backtest.py", "metrics.py", "pipeline.py", "data/loader.py",
    "data/universe.py", "data/download.py", "vol",
]
CODE_SUFFIXES = (".py",)


class GitError(RuntimeError):
    pass


def _git(repo, *args, check=True) -> subprocess.CompletedProcess:
    p = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise GitError(f"git {' '.join(args)} 失败：{p.stderr.strip() or p.stdout.strip()}")
    return p


def head(repo) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def dirty_code(repo) -> list[str]:
    """CODE_PATHS 里已跟踪、但有未提交改动的 .py 文件。"""
    p = _git(repo, "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    out = []
    for line in p.stdout.splitlines():
        f = line[3:].strip()
        if f.endswith(CODE_SUFFIXES):
            out.append(f)
    return out


def commit_paths(repo, paths, message: str, retries: int = 30, wait: float = 3.0, log=print) -> str | None:
    """只提交 ``paths``。没有变化时返回 None，否则返回新的提交号。"""
    repo = Path(repo)
    rel = sorted({str(Path(p).resolve().relative_to(repo.resolve())) for p in paths if Path(p).exists()})
    if not rel:
        return None
    for attempt in range(retries):
        try:
            _git(repo, "add", "--", *rel)
            if _git(repo, "diff", "--cached", "--quiet", "--", *rel, check=False).returncode == 0:
                return None
            _git(repo, "commit", "-q", "-m", message, "--", *rel)
            return head(repo)
        except GitError as e:
            if "index.lock" in str(e) and attempt < retries - 1:
                log(f"git 正在被占用（index.lock），{wait:.0f} 秒后重试")
                time.sleep(wait)
                continue
            raise
    return None
