"""安装 / 停用 / 查看 macOS 用户级定时任务（launchd，``~/Library/LaunchAgents/``，不需要 sudo）。

    .venv/bin/python -m paper.schedule install     # 安装并启用
    .venv/bin/python -m paper.schedule status      # 查看状态
    .venv/bin/python -m paper.schedule uninstall   # 停用并删除

时间安排：每小时第 20 分钟跑一次 ``paper.tick``（= ``paper.run`` + 断联告警 + 月报），加上开机 / 登录时
跑一次（``RunAtLoad``）。``paper.run`` 自己按**美东时间**判断有没有该做的事：只有某个交易日美东 17:00 以后、而且这一天还没记录时
才会下载数据、生成记录；其余时候一秒内退出。这样不管 Mac 的系统时区是什么、夏令时怎么切换，
都会在每个交易日美东 17:00 后的第一个整点 20 分处理当天的数据（现在的系统时区是美国中部时间，
也就是每天中部 16:20 = 美东 17:20）。Mac 睡眠时错过的运行，launchd 会在唤醒后补跑一次；
关机错过的，开机登录时 ``RunAtLoad`` 补跑。
"""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

import config

LABEL = "com.factorlab.papertrade"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
LOGS = config.ROOT / "paper" / "logs"


def plist_dict() -> dict:
    py = config.ROOT / ".venv" / "bin" / "python"
    return {
        "Label": LABEL,
        "ProgramArguments": [str(py), "-m", "paper.tick"],
        "WorkingDirectory": str(config.ROOT),
        "StartCalendarInterval": [{"Minute": 20}],
        "RunAtLoad": True,
        "StandardOutPath": str(LOGS / "launchd.out.log"),
        "StandardErrorPath": str(LOGS / "launchd.err.log"),
        "EnvironmentVariables": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8",
                                 "PYTHONUNBUFFERED": "1"},
        "ProcessType": "Background",
        "LowPriorityIO": True,
    }


def _domain() -> str:
    return f"gui/{os.getuid()}"


def install() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["launchctl", "bootout", f"{_domain()}/{LABEL}"], capture_output=True)
    with open(PLIST, "wb") as f:
        plistlib.dump(plist_dict(), f)
    p = subprocess.run(["launchctl", "bootstrap", _domain(), str(PLIST)], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"launchctl bootstrap 失败：{p.stderr.strip()}")
    subprocess.run(["launchctl", "enable", f"{_domain()}/{LABEL}"], capture_output=True)
    print(f"已安装：{PLIST}")
    print(f"日志：{LOGS}/run.log（以及 launchd.out.log / launchd.err.log）")


def uninstall() -> None:
    subprocess.run(["launchctl", "bootout", f"{_domain()}/{LABEL}"], capture_output=True)
    if PLIST.exists():
        PLIST.unlink()
    print(f"已停用并删除 {PLIST}")


def status() -> None:
    p = subprocess.run(["launchctl", "print", f"{_domain()}/{LABEL}"], capture_output=True, text=True)
    if p.returncode != 0:
        print("定时任务没有安装（或已停用）。")
    else:
        keep = ("state", "last exit code", "runs", "path", "program")
        for line in p.stdout.splitlines():
            if any(line.strip().startswith(k) for k in keep):
                print(line.strip())
    log = LOGS / "run.log"
    if log.exists():
        print("\n最近的日志：")
        print("\n".join(log.read_text(encoding="utf-8").splitlines()[-8:]))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"install": install, "uninstall": uninstall, "status": status}[cmd]()
