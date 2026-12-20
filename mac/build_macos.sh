#!/usr/bin/env bash
set -euo pipefail

# Nota macOS 一键打包脚本（生成 Nota.app 和 Nota-macOS.dmg）
# 请在 macOS 终端中运行：chmod +x build_macos.sh && ./build_macos.sh

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

echo "=== [1/5] 检查 Python 环境 ==="
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "未找到 python3，请先安装 Python 3.10~3.12（推荐：brew install python@3.11）"
  exit 1
fi
"$PYTHON_BIN" --version

echo "=== [2/5] 创建并激活虚拟环境 ==="
if [ ! -d ".venv_mac" ]; then
  "$PYTHON_BIN" -m venv .venv_mac
fi
source .venv_mac/bin/activate
python -m pip install --upgrade pip wheel setuptools

echo "=== [3/5] 安装 macOS 运行与打包依赖 ==="
pip install -r requirements.txt pyinstaller

echo "=== [4/5] 生成 macOS 应用图标 (Nota.icns) ==="
mkdir -p assets
if [ -f "web/nota_icon.png" ] && command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
  ICONSET_DIR="assets/Nota.iconset"
  rm -rf "$ICONSET_DIR"
  mkdir -p "$ICONSET_DIR"
  for sz in 16 32 128 256 512; do
    sips -z "$sz" "$sz" "web/nota_icon.png" --out "$ICONSET_DIR/icon_${sz}x${sz}.png" >/dev/null
    sz2=$((sz * 2))
    sips -z "$sz2" "$sz2" "web/nota_icon.png" --out "$ICONSET_DIR/icon_${sz}x${sz}@2x.png" >/dev/null
  done
  iconutil -c icns "$ICONSET_DIR" -o "assets/Nota.icns"
  rm -rf "$ICONSET_DIR"
  echo "已生成 assets/Nota.icns"
fi

echo "=== [5/5] 使用 PyInstaller 构建 Nota.app 并打包 DMG ==="
rm -rf build dist
pyinstaller --clean --noconfirm Nota.spec

if [ ! -d "dist/Nota.app" ]; then
  echo "构建失败：未找到 dist/Nota.app"
  exit 1
fi

# Ad-hoc 签名，避免 Apple Silicon 上本地运行报错
codesign --force --deep --sign - "dist/Nota.app" || true

ARCH="$(uname -m)"
DMG_NAME="dist/Nota-v2.3.0-macOS-${ARCH}.dmg"
DMG_STAGE="build/dmg_stage"
rm -rf "$DMG_STAGE" "$DMG_NAME"
mkdir -p "$DMG_STAGE"
cp -R "dist/Nota.app" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"

hdiutil create -volname "Nota" -srcfolder "$DMG_STAGE" -ov -format UDZO "$DMG_NAME"

echo ""
echo "打包完成！"
echo "  App: $ROOT_DIR/dist/Nota.app"
echo "  DMG: $ROOT_DIR/$DMG_NAME"
echo ""
echo "提示：首次打开如遇 macOS 提示“无法验证开发者”，请在访达中右键 Nota.app -> 打开，或在终端执行："
echo "  xattr -cr /Applications/Nota.app"
