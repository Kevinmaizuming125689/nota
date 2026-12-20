# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building Nota.app on macOS (safe to run directly inside StaffToJianpu)."""
import os
from PyInstaller.utils.hooks import collect_all

block_cipher = None

# Explicitly bundle ONLY runtime files from train/ (never train/data/ or train/corpus/)
TRAIN_RUNTIME_FILES = [
    "hybrid_omr.py",
    "neural_omr.py",
    "omr_v2_plugins.py",
    "measure_auditor_plugin.py",
    "layout_auditor_plugin.py",
    "music_mark_detectors.py",
    "symbol_verifier_plugin.py",
    "train_omr.py",
    "train_auditor.py",
    "render_data.py",
    "omr_unet.pt",
    "auditor_net.pt",
    "layout_auditor_net.pt",
    "layout_auditor_weights.json",
]

datas = [
    ("web", "web"),
]
if os.path.isfile("cloud_config.json"):
    datas.append(("cloud_config.json", "."))
for fname in TRAIN_RUNTIME_FILES:
    fpath = os.path.join("train", fname)
    if os.path.isfile(fpath):
        datas.append((fpath, "train"))

binaries = []
hiddenimports = [
    "web_server",
    "nota_accounts",
    "webview",
    "webview.platforms.cocoa",
    "objc",
    "Foundation",
    "AppKit",
    "WebKit",
    "Quartz",
    "cv2",
    "fitz",
    "pymupdf",
    "PIL",
    "torch",
    "numpy",
    "omr_v2_plugins",
    "deskew",
    "music21",
    "music21.meter",
]

for pkg in ("homr", "rapidocr_onnxruntime", "rapidocr", "onnxruntime"):
    try:
        p_datas, p_bins, p_hidden = collect_all(pkg)
        datas += p_datas
        binaries += p_bins
        hiddenimports += p_hidden
    except Exception:
        pass

icon_path = os.path.join("assets", "Nota.icns")
if not os.path.isfile(icon_path):
    icon_path = None

a = Analysis(
    ["nota_desktop.py"],
    pathex=[".", "train"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pytest"],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Nota",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="Nota",
)

app = BUNDLE(
    coll,
    name="Nota.app",
    icon=icon_path,
    bundle_identifier="com.nota.desktop.studio",
    info_plist={
        "CFBundleName": "Nota",
        "CFBundleDisplayName": "Nota",
        "CFBundleVersion": "2.3.0",
        "CFBundleShortVersionString": "2.3.0",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "12.0",
        "NSRequiresAquaSystemAppearance": False,
        "NSAppTransportSecurity": {
            "NSAllowsLocalNetworking": True,
        },
    },
)
