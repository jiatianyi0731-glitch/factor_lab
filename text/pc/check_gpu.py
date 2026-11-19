"""PC 环境检查：torch 能不能在这块 GPU 上真的算（Blackwell = sm_120，旧版 torch 会报 no kernel image）。"""
import bitsandbytes as bnb
import torch
import transformers

assert torch.cuda.is_available(), "CUDA 不可用：torch 可能是 CPU 版，或者驱动太旧"
x = torch.randn(1024, 1024, device="cuda")
_ = (x @ x).sum().item()
cap = torch.cuda.get_device_capability(0)
print(f"torch {torch.__version__}  CUDA {torch.version.cuda}  {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}  "
      f"显存 {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
print(f"bitsandbytes {bnb.__version__}  transformers {transformers.__version__}")
# 4-bit 量化层实际跑一次
lin = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
_ = lin(torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)).sum().item()
print("bitsandbytes 4-bit 正常")
