#!/bin/bash
# Mac 端后台流程（Mac → PC → Mac）：
#   等 8-K 全部下载完 → 解析 → 打包 → 等 /Volumes/factor_share 挂载且可写后拷过去
#   → Mac 上跑 Qwen 1.5B 小样本（qwen-v2，调试用）→ 等 PC 写 results/DONE_v2.json
#   → 把打分结果拷回 data/cache/text_scores/
#   nohup bash text/pc/mac_pipeline.sh > data/cache/mac_pipeline.log 2>&1 &
#   只重新打包并拷贝（代码改了，正文不用重新解析）：先删 data/cache/pc_package/.copied，再加 REPACK=1 运行
# 不会自己挂载共享文件夹（要输 PC 的密码，留给用户）。
set -uo pipefail
cd "$(dirname "$0")/../.."
caffeinate -i -w $$ &            # 这个脚本运行期间不让 Mac 空闲睡眠
SHARE=/Volumes/factor_share
PKG=data/cache/pc_package/step4_package
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

writable() { mount | grep -q " on $SHARE (smbfs" && touch "$SHARE/.mac_write_test" 2>/dev/null && rm -f "$SHARE/.mac_write_test"; }
SMB_URL="${FACTOR_SHARE_SMB_URL:-smb://<pc-address>/factor_share}"   # PC 共享文件夹地址：用环境变量 FACTOR_SHARE_SMB_URL 设置
DONE_NAME=DONE_v2.json                       # qwen-v2 的完成标记（v1 的 DONE.json 不再等）
# 当前 PC 运行是不是在这次的包拷过去以后才启动的：比较日志文件名里的启动时间（run_on_pc_YYYYmmdd_HHMMSS.log）
# 和 PACKAGE_READY.txt 里的拷贝时间（旧运行的日志一直在追加，不能用修改时间比）
pc_run_is_new() {
  local lf ready
  lf=$(tr -d '\r\357\273\277' < "$SHARE/logs/LATEST.txt" 2>/dev/null)
  ready=$(tr -d -- '-: \r\n' < "$SHARE/step4_package/PACKAGE_READY.txt" 2>/dev/null)   # 20261119133027
  lf=${lf#run_on_pc_}; lf=${lf%.log}; lf=${lf/_/}                                       # 20261119121645
  [ -n "$lf" ] && [ -n "$ready" ] && [ "$lf" \> "$ready" ]
}
pc_failed_now() { [ -f "$SHARE/results/FAILED.txt" ] && pc_run_is_new; }

# 等共享文件夹可写；断开时在日志里写一行「共享文件夹未挂载」（只写一次），提示用户在访达里 ⌘K 重连
wait_share() {
  local warned=0
  until writable; do
    if [ $warned -eq 0 ]; then
      say "共享文件夹未挂载或不可写：请在访达里按 ⌘K 连接 $SMB_URL（不会自动挂载）"; warned=1
    fi
    sleep 180
  done
  [ $warned -eq 1 ] && say "共享文件夹已重新挂载"
  return 0
}

if [ ! -f data/cache/pc_package/.copied ]; then
  if [ -z "${REPACK:-}" ]; then
    say "等 8-K 下载完成"
    until grep -q "完成：" data/cache/edgar/download_stdout.log; do sleep 60; done
    grep "完成：" data/cache/edgar/download_stdout.log | tail -1
    say "解析正文"
    .venv/bin/python -m text.build_docs || { say "解析失败"; exit 1; }
  fi
  say "打包"
  bash text/pc/make_package.sh || { say "打包失败"; exit 1; }
  say "检查共享文件夹 $SHARE（每 3 分钟检查一次）"
  wait_share
  say "拷贝到 $SHARE/step4_package"
  if [ -e "$SHARE/step4_package" ] && ! mv "$SHARE/step4_package" "$SHARE/step4_package.old_$(date +%Y%m%d_%H%M%S)"; then
    say "拷贝失败：旧的 step4_package 改不了名（PC 上可能还开着里面的文件），请先关掉 PC 上的 PowerShell 窗口"; exit 1
  fi
  rm -rf "$SHARE/step4_package.partial"
  if cp -R "$PKG" "$SHARE/step4_package.partial" && mv "$SHARE/step4_package.partial" "$SHARE/step4_package" \
     && diff -q "$PKG/MANIFEST.txt" "$SHARE/step4_package/MANIFEST.txt" >/dev/null \
     && [ "$(du -sk "$SHARE/step4_package/inputs" | cut -f1)" -gt 0 ]; then
    date '+%Y-%m-%d %H:%M:%S' > "$SHARE/step4_package/PACKAGE_READY.txt"
    touch data/cache/pc_package/.copied
    say "已拷贝，PC 上可以运行 step4_package\\run_on_pc.ps1"
  else
    say "拷贝失败（共享文件夹可能断开了）：请在访达里按 ⌘K 连接 $SMB_URL，然后重新运行 text/pc/mac_pipeline.sh"; exit 1
  fi
fi

if [ ! -f data/cache/mac_qwen2_sample.done ]; then
  say "Mac：Qwen 1.5B 小样本（qwen-v2，60 份，原文 + 匿名）"
  .venv/bin/python -m text.score_llm2 --sample 60 --variants raw anon --batch-size 4 --token-budget 8192 \
    --docs-per-part 20 2>&1 | grep -v -i "warn\|Loading weights\|Redirects" && touch data/cache/mac_qwen2_sample.done
fi

say "等 PC 完成（$SHARE/results/$DONE_NAME，每 5 分钟检查一次）"
warned_done=0
until [ -f "$SHARE/results/$DONE_NAME" ]; do
  if ! writable && [ $warned_done -eq 0 ]; then
    say "共享文件夹未挂载或不可写：请在访达里按 ⌘K 连接 $SMB_URL（PC 结果要等重连后才能取回）"; warned_done=1
  elif writable; then warned_done=0; fi
  # 只认这次的包拷过去以后启动的运行写的 FAILED.txt（用户按 Ctrl+C 停掉旧版时留下的不算）
  if pc_failed_now; then
    [ ! -f data/cache/pc_failed_seen_v2 ] && say "PC 报告失败：$(cat "$SHARE/results/FAILED.txt")" && touch data/cache/pc_failed_seen_v2
  else
    rm -f data/cache/pc_failed_seen_v2     # 用户修好后重跑，FAILED.txt 会被删掉；之后再失败还会提示
  fi
  sleep 300
done
say "取回打分结果"
mkdir -p data/cache/text_scores
rsync -a "$SHARE/results/text_scores/" data/cache/text_scores/ && cp "$SHARE/results/$DONE_NAME" "data/cache/pc_results_$DONE_NAME" \
  && touch data/cache/pc_results_v2_imported.done && say "结果已取回到 data/cache/text_scores/"
