#!/bin/bash
# 打 PC 包：代码（git 当前提交）+ 解析后的正文和元数据（不含原始 HTML）+ 脚本和说明。
#   bash text/pc/make_package.sh        → data/cache/pc_package/step4_package/
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=data/cache/pc_package/step4_package
rm -rf "$OUT"
mkdir -p "$OUT/inputs/docs_8k"
git archive --format=zip -o "$OUT/code.zip" HEAD
cp data/cache/edgar/docs_8k/*.parquet "$OUT/inputs/docs_8k/"
cp data/cache/edgar/filings_8k.parquet "$OUT/inputs/"
cp text/pc/run_on_pc.ps1 text/pc/PC_README.md "$OUT/"
{
  echo "factor_lab 第 4 步 PC 包  $(date '+%Y-%m-%d %H:%M:%S')"
  echo "git 提交：$(git rev-parse HEAD)"
  echo
  (cd "$OUT" && find . -type f ! -name MANIFEST.txt | sort | while read -r f; do
     printf "%12d  %s  %s\n" "$(stat -f %z "$f")" "$(shasum -a 256 "$f" | cut -c1-16)" "$f"; done)
} > "$OUT/MANIFEST.txt"
du -sh "$OUT"
