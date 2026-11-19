# 第 4 步：在 Windows PC（NVIDIA GPU）上给 8-K 打分。不需要管理员权限，可以中断后重新运行（已完成的跳过）。
#
#   用法（在 PowerShell 里，不需要管理员；共享文件夹不在 C:\factor_share 时换成实际路径）：
#     powershell -ExecutionPolicy Bypass -File C:\factor_share\step4_package\run_on_pc.ps1
#
#   做的事情：
#     1. nvidia-smi 检查 GPU 和驱动（CUDA 12.8 需要驱动 >= 570）
#     2. 用 uv（装在用户目录）装 Python 3.11 和 CUDA 12.8 版 torch，在本机建虚拟环境
#     3. FinBERT 给全部 8-K 打分；FinBERT 匿名化版（业绩公告，作对照）。已经完成的（有 stage_*.done）跳过
#     4. Qwen2.5-7B-Instruct（bitsandbytes 4-bit NF4），打分规则 qwen-v2（text/score_llm2.py：
#        7 档概率期望值 + 单 token 字段），给全部业绩公告打分：先原文，再匿名化
#     5. 结果写到 <共享文件夹>\results\text_scores\，日志写到 <共享文件夹>\logs\，
#        全部完成后写 <共享文件夹>\results\DONE_v2.json
#   旧版（qwen-v1）留下的部分结果在另一个目录（..._qwen-v1-nf4_...），不会被用到。
param(
    [string]$Share = (Split-Path -Parent $PSScriptRoot),          # 默认：这个包所在的共享文件夹
    [string]$WorkDir = (Join-Path $env:LOCALAPPDATA "factor_lab_pc"),  # 本机工作目录：代码、虚拟环境、模型缓存（约 25 GB）
    [int]$QwenBatch = 8,                                        # 每批最多几段
    [int]$QwenTokens = 16384,                                   # 每批 条数 × 最长长度 的上限（7B 峰值约 9–11 GB；显存不足会自动对半拆）
    [int]$FinbertBatch = 256,
    [string]$HfEndpoint = "",                                   # 例如 https://hf-mirror.com（连不上 huggingface.co 时）
    [switch]$NoPause
)

$ErrorActionPreference = "Stop"
# Python 输出 UTF-8；不设的话中文 Windows 会按 GBK 解码，日志里的中文变成乱码
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$Package  = $PSScriptRoot
$Results  = Join-Path $Share "results"
$Logs     = Join-Path $Share "logs"
New-Item -ItemType Directory -Force -Path $Results, $Logs, $WorkDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Log   = Join-Path $Logs "run_on_pc_$Stamp.log"
Set-Content -LiteralPath (Join-Path $Logs "LATEST.txt") -Value (Split-Path -Leaf $Log) -Encoding UTF8

function Log([string]$msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -LiteralPath $Log -Value $line -Encoding UTF8
}

function Status([string]$msg) {
    Set-Content -LiteralPath (Join-Path $Results "STATUS.txt") -Value ("{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg) -Encoding UTF8
    Log $msg
}

# 运行外部程序：输出同时显示在窗口和写进日志；返回退出码
function Run([string]$exe, [string[]]$argv) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"   # 否则 Windows PowerShell 会把 stderr 当成错误中止
    try {
        & $exe @argv 2>&1 | ForEach-Object {
            $l = "$_"
            Write-Host $l
            Add-Content -LiteralPath $Log -Value $l -Encoding UTF8
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $old
    }
    return $code
}

function Fail([string]$msg) {
    Status "失败：$msg"
    Set-Content -LiteralPath (Join-Path $Results "FAILED.txt") -Value $msg -Encoding UTF8
    throw $msg
}

# 运行期间不让电脑睡眠（只对这个进程有效，脚本结束自动恢复；不需要管理员）
try {
    Add-Type -Namespace Win32 -Name Power -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@ -ErrorAction SilentlyContinue
    [Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
} catch { }

try {
    Remove-Item -LiteralPath (Join-Path $Results "FAILED.txt") -ErrorAction SilentlyContinue
    Status "开始。共享文件夹 $Share，工作目录 $WorkDir，日志 $Log"

    # ------------------------------------------------------------------ 1. GPU
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { Fail "找不到 nvidia-smi：请先安装 NVIDIA 显卡驱动（570 或更新）。" }
    $q = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | Select-Object -First 1)
    Log "GPU：$q"
    $parts = $q.Split(",") | ForEach-Object { $_.Trim() }
    $driverMajor = [int]($parts[1].Split(".")[0])
    if ($driverMajor -lt 570) {
        Fail ("显卡驱动版本 {0} 太旧：RTX 50 系列需要 CUDA 12.8，驱动必须 >= 570。请到 https://www.nvidia.com/Download/index.aspx 或 GeForce Experience / NVIDIA App 更新驱动后重新运行。" -f $parts[1])
    }

    $drive = (Get-Item $WorkDir).PSDrive
    $freeGB = [math]::Round($drive.Free / 1GB, 1)
    Log "工作目录所在磁盘剩余 $freeGB GB"
    if ($freeGB -lt 30) { Log "警告：剩余空间少于 30 GB（Qwen 7B 权重约 15 GB，虚拟环境约 6 GB）。可以用 -WorkDir D:\factor_lab_pc 换到别的盘。" }

    # ------------------------------------------------------------------ 2. uv + Python + 依赖
    $uv = $null
    $cand = @((Join-Path $env:USERPROFILE ".local\bin\uv.exe"), (Join-Path $env:USERPROFILE ".cargo\bin\uv.exe"))
    foreach ($c in $cand) { if (Test-Path $c) { $uv = $c } }
    if (-not $uv) { $g = Get-Command uv -ErrorAction SilentlyContinue; if ($g) { $uv = $g.Source } }
    if (-not $uv) {
        Status "安装 uv（装到用户目录 %USERPROFILE%\.local\bin，不需要管理员）"
        $code = Run "powershell" @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "irm https://astral.sh/uv/install.ps1 | iex")
        foreach ($c in $cand) { if (Test-Path $c) { $uv = $c } }
        if (-not $uv) { Fail "uv 安装失败（见日志）。" }
    }
    Log "uv：$uv"

    # 代码：code.zip 有变化才重新解压
    $Repo = Join-Path $WorkDir "repo"
    $zip  = Join-Path $Package "code.zip"
    $sha  = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash
    $shaFile = Join-Path $WorkDir "code.sha256"
    if (-not (Test-Path $shaFile) -or (Get-Content $shaFile -Raw).Trim() -ne $sha) {
        Status "解压代码到 $Repo"
        if (Test-Path $Repo) { Remove-Item -Recurse -Force -LiteralPath (Join-Path $Repo "text"), (Join-Path $Repo "experiments") -ErrorAction SilentlyContinue }
        Expand-Archive -LiteralPath $zip -DestinationPath $Repo -Force
        Set-Content -LiteralPath $shaFile -Value $sha
    }
    # 输入：解析后的正文表和公告元数据
    $edgar = Join-Path $Repo "data\cache\edgar"
    New-Item -ItemType Directory -Force -Path (Join-Path $edgar "docs_8k") | Out-Null
    Get-ChildItem -LiteralPath (Join-Path $Package "inputs\docs_8k") -Filter *.parquet | ForEach-Object {
        $dst = Join-Path $edgar ("docs_8k\" + $_.Name)
        if (-not (Test-Path $dst) -or (Get-Item $dst).Length -ne $_.Length) { Copy-Item -LiteralPath $_.FullName -Destination $dst -Force }
    }
    Copy-Item -LiteralPath (Join-Path $Package "inputs\filings_8k.parquet") -Destination (Join-Path $edgar "filings_8k.parquet") -Force

    $Venv = Join-Path $WorkDir "venv"
    $Py   = Join-Path $Venv "Scripts\python.exe"
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $WorkDir "uv-python"
    $env:UV_CACHE_DIR = Join-Path $WorkDir "uv-cache"
    if (-not (Test-Path $Py)) {
        Status "安装 Python 3.11，建虚拟环境"
        if ((Run $uv @("python", "install", "3.11")) -ne 0) { Fail "uv python install 3.11 失败" }
        if ((Run $uv @("venv", "--python", "3.11", $Venv)) -ne 0) { Fail "uv venv 失败" }
    }
    $depsMark = Join-Path $WorkDir "deps.done"
    if (-not (Test-Path $depsMark)) {
        Status "安装 CUDA 12.8 版 torch（约 3 GB）"
        $code = Run $uv @("pip", "install", "--python", $Py, "torch==2.15.0", "--index-url", "https://download.pytorch.org/whl/cu128")
        if ($code -ne 0) {
            Log "torch 2.15.0 没有 cu128 版本，改装 cu128 索引里的最新版"
            $code = Run $uv @("pip", "install", "--python", $Py, "torch", "--index-url", "https://download.pytorch.org/whl/cu128")
            if ($code -ne 0) { Fail "安装 CUDA 12.8 版 torch 失败（见日志）" }
        }
        Status "安装其他依赖"
        $code = Run $uv @("pip", "install", "--python", $Py, "numpy==2.4.6", "pandas==3.1.1", "pyarrow==26.0.1",
                          "transformers==5.23.0", "accelerate", "bitsandbytes>=0.46", "lxml", "requests")
        if ($code -ne 0) { Fail "安装依赖失败（见日志）" }
        Set-Content -LiteralPath $depsMark -Value (Get-Date)
    }

    # 检查 torch 真能在这块卡上算（Blackwell = sm_120；旧版 torch 会报 no kernel image）
    if ((Run $Py @((Join-Path $Repo "text\pc\check_gpu.py"))) -ne 0) { Fail "torch / bitsandbytes 不能在这块 GPU 上运行（见日志）。确认驱动 >= 570、torch 是 cu128 版。" }

    # ------------------------------------------------------------------ 3–4. 打分
    $env:HF_HOME = Join-Path $WorkDir "hf"
    $env:TEXT_SCORES_DIR = Join-Path $Results "text_scores"
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUNBUFFERED = "1"
    $env:HF_HUB_DISABLE_PROGRESS_BARS = "1"
    $env:TRANSFORMERS_VERBOSITY = "error"
    if ($HfEndpoint) { $env:HF_ENDPOINT = $HfEndpoint }
    Set-Location $Repo

    $stages = @(
        @{ name = "finbert_all";       desc = "FinBERT：全部 8-K（约 7.6 万份）";
           args = @("-m", "text.score_finbert", "--device", "cuda", "--batch-size", "$FinbertBatch") },
        @{ name = "finbert_anon_earn"; desc = "FinBERT 匿名化：业绩公告（T4 对照）";
           args = @("-m", "text.score_finbert", "--device", "cuda", "--batch-size", "$FinbertBatch", "--earnings-only", "--variant", "anon") },
        @{ name = "qwen7b_v2_raw";     desc = "Qwen2.5-7B（4-bit，qwen-v2）：业绩公告原文（首次运行要下载约 15 GB 权重）";
           args = @("-m", "text.score_llm2", "--model", "Qwen/Qwen2.5-7B-Instruct", "--device", "cuda", "--quant", "nf4",
                    "--batch-size", "$QwenBatch", "--token-budget", "$QwenTokens", "--earnings-only", "--variants", "raw") },
        @{ name = "qwen7b_v2_anon";    desc = "Qwen2.5-7B（4-bit，qwen-v2）：业绩公告匿名化";
           args = @("-m", "text.score_llm2", "--model", "Qwen/Qwen2.5-7B-Instruct", "--device", "cuda", "--quant", "nf4",
                    "--batch-size", "$QwenBatch", "--token-budget", "$QwenTokens", "--earnings-only", "--variants", "anon") }
    )
    foreach ($s in $stages) {
        $mark = Join-Path $Results ("stage_" + $s.name + ".done")
        if (Test-Path $mark) { Log ("跳过（已完成）：" + $s.desc); continue }
        Status ("运行：" + $s.desc)
        $t0 = Get-Date
        if ((Run $Py $s.args) -ne 0) { Fail ("阶段失败：" + $s.desc + "。修好后重新运行脚本即可，已打分的会跳过。") }
        Set-Content -LiteralPath $mark -Value ("{0}  用时 {1:N1} 小时" -f (Get-Date), ((Get-Date) - $t0).TotalHours) -Encoding UTF8
        Log ("完成：" + $s.desc)
    }

    # ------------------------------------------------------------------ 5. 完成标记
    if ((Run $Py @("-m", "text.pc.write_done", (Join-Path $Results "DONE_v2.json"))) -ne 0) { Fail "写 DONE_v2.json 失败" }
    Status "全部完成。结果在 $Results，Mac 会自动取回。"
}
catch {
    Log ("出错：" + $_)
}
finally {
    try { [Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null } catch { }
    if (-not $NoPause) { Read-Host "按回车关闭窗口" | Out-Null }
}
