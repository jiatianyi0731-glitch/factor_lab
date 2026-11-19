"""PC 全部阶段完成后写完成标记：python text/pc/write_done.py <results 目录>\\DONE.json"""
import json
import platform
import sys

import pandas as pd
import torch
import transformers

from text.store import list_versions

v = list_versions()
print(v.to_string())
info = {"finished": pd.Timestamp.now().isoformat(), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "python": platform.python_version(), "versions": v.to_dict("records")}
try:
    import bitsandbytes
    info["bitsandbytes"] = bitsandbytes.__version__
except ImportError:
    pass
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(info, fh, ensure_ascii=False, indent=2, default=str)
print("写入", sys.argv[1])
