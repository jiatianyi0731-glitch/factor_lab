#!/usr/bin/env bash
# Build factor_lab/.venv (Python 3.11) without Homebrew or sudo.
#   bash tools/setup_env.sh
# 1. uv: use the one on PATH, otherwise install it from PyPI into the user site of python3
# 2. Python 3.11 managed by uv (~/.local/share/uv/python)
# 3. .venv + requirements.txt
# 4. LightGBM's macOS wheel links @rpath/libomp.dylib and only searches Homebrew/MacPorts
#    paths.  scikit-learn's wheel ships its own libomp.dylib, so we add one relative rpath
#    to lib_lightgbm.dylib pointing at it and re-sign the dylib (ad-hoc).  Only files inside
#    .venv are touched.  Re-run this script after reinstalling/upgrading lightgbm.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="${UV:-$(command -v uv || true)}"
if [ -z "$UV" ] || [ ! -x "$UV" ]; then
  python3 -m pip install --user uv
  UV="$(python3 -m site --user-base)/bin/uv"
fi
"$UV" python install 3.11
[ -d .venv ] || "$UV" venv --python 3.11 .venv
VIRTUAL_ENV=.venv "$UV" pip install -r requirements.txt

if [ "$(uname)" != "Darwin" ]; then .venv/bin/python tools/check_env.py; exit 0; fi   # 下面的 libomp 修补只在 macOS 需要
SITE=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
LIB="$SITE/lightgbm/lib/lib_lightgbm.dylib"
RPATH="@loader_path/../../sklearn/.dylibs"
test -f "$SITE/sklearn/.dylibs/libomp.dylib"
if ! otool -l "$LIB" | grep -q "$RPATH"; then
  install_name_tool -add_rpath "$RPATH" "$LIB"
  codesign --force --sign - "$LIB"
fi
.venv/bin/python tools/check_env.py
