# 第 4 步：在 Windows PC 上打分

这个文件夹（`factor_share\step4_package\`）是 Mac 打好的包：

| 文件 | 内容 |
|---|---|
| `run_on_pc.ps1` | 一键脚本：装环境 → FinBERT（已完成的跳过）→ Qwen 7B（qwen-v2），结果写回共享文件夹 |
| `code.zip` | factor_lab 代码（git 当前提交，见 `MANIFEST.txt`） |
| `inputs\docs_8k\*.parquet` | 解析后的 8-K 正文（按年份分文件），不含原始 HTML |
| `inputs\filings_8k.parquet` | 公告元数据（代码、Item、接收时间、可用日） |
| `MANIFEST.txt` | 文件清单、大小、SHA-256、git 提交号 |

## 怎么运行

1. 确认显卡驱动 **≥ 570**（RTX 50 系列要 CUDA 12.8）。在 PowerShell 里运行 `nvidia-smi`，右上角能看到 Driver Version。
2. **把电脑设成运行期间不睡眠**：设置 → 系统 → 电源 → 「屏幕和睡眠」里，「接通电源时，使计算机进入睡眠状态」选「从不」（跑完再改回来）。脚本自己也会在运行期间阻止系统睡眠，但手动设置更保险；合上笔记本盖子、手动点「睡眠」或者 Windows 更新重启都会打断它。
3. 打开 PowerShell（**不需要**管理员）。Windows 默认不允许运行未签名的脚本，所以用 `-ExecutionPolicy Bypass` 只对这一次放行（不改系统设置），运行：

   ```powershell
   powershell -ExecutionPolicy Bypass -File C:\factor_share\step4_package\run_on_pc.ps1
   ```

   如果共享文件夹在 PC 上不是 `C:\factor_share`，把路径换成它的实际位置（在资源管理器里右键这个文件夹 → 属性 → 「位置」）。

4. 窗口可以一直开着。中途关掉、断电或者出错，都可以**重新运行同一条命令**：已经完成的阶段和已经打过分的公告会跳过。

可选参数：`-WorkDir D:\factor_lab_pc`（C 盘空间不够时，换个盘放虚拟环境和模型，约 25 GB）；`-QwenBatch 8 -QwenTokens 16384`（默认值；每批最多 8 段、16,384 token，7B 峰值约 9–11 GB。脚本给 PyTorch 设了 85% 的显存上限，超了会自动把这一批对半拆开，不会悄悄借用共享内存变慢）；`-HfEndpoint https://hf-mirror.com`（连不上 huggingface.co 时用镜像）。

## 脚本做什么

1. 用 `nvidia-smi` 检查 GPU 和驱动版本，低于 570 会提示你更新驱动，然后停下。
2. 用 [uv](https://github.com/astral-sh/uv) 装 Python 3.11，再装 CUDA 12.8 版的 torch 和其他依赖。uv 装在 `%USERPROFILE%\.local\bin`，Python、虚拟环境和模型缓存放在 `%LOCALAPPDATA%\factor_lab_pc`，不改系统设置，也不需要管理员权限。装好后实际在 GPU 上算一次，检查 torch 和 bitsandbytes 能用。
3. 按顺序跑四个阶段，每完成一个就在 `results\` 里写一个 `stage_*.done`：

   | 阶段 | 内容 | 估计用时（5070 Ti） |
   |---|---|---|
   | `finbert_all` | FinBERT 给全部约 7.6 万份 8-K 按句打分（fp16） | 约 1 小时 |
   | `finbert_anon_earn` | FinBERT 给业绩公告的匿名化版打分（对照组） | 约 20 分钟 |
   | `qwen7b_v2_raw` | Qwen2.5-7B-Instruct，bitsandbytes 4-bit NF4，打分规则 qwen-v2，全部 23,817 份业绩公告的原文 | 约 7.5–8 小时（2026-11 实测 7 小时 40 分） |
   | `qwen7b_v2_anon` | 同上，匿名化版 | 约 7.5–8 小时（2026-11 实测 7 小时 40 分） |

   已经有 `results\stage_*.done` 的阶段会直接跳过（FinBERT 两段第一次运行时已经完成）。Qwen 的用时按第一次运行（qwen-v1）实测的约 0.9 秒/份估计：v2 不再生成文字，只读概率，但提示词长一些。日志里每 200 份打印一次速度、显存峰值和预计剩余时间；第一个 200 份里每一批都打印用时，正常时每批几秒。如果任务管理器里「共享 GPU 内存」一直在涨、每批要几十秒，就按 Ctrl+C，加 `-QwenTokens 8192 -QwenBatch 4` 重新运行。旧版 qwen-v1 留下的部分结果在 `..._qwen-v1-nf4_...` 目录里，不会被用到。7B 用 4-bit 是因为 bf16 的权重约 15 GB，放不进 16 GB 显存。4-bit NF4 约占 5.5 GB，bitsandbytes 在 Windows 上有官方 wheel。量化方式写进了打分版本号（`qwen-v2-nf4`），不会和不量化的结果混在一起。

## 结果和进度

- 打分结果：`factor_share\results\text_scores\<版本>\part-*.parquet` 和 `meta.json`（模型名、修订号、提示词全文、量化方式）。
- 进度：`factor_share\results\STATUS.txt`（当前阶段），`factor_share\logs\run_on_pc_*.log`（完整日志；`LATEST.txt` 写着最新的日志文件名）。
- 全部完成后写 `factor_share\results\DONE_v2.json`。Mac 在后台等这个文件，出现后会自动把结果拷回去，接着做 T4–T6。
- 出错时写 `factor_share\results\FAILED.txt`，错误详情见日志。
