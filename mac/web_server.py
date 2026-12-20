"""Nota · 纯网页版五线谱转简谱服务 (跨平台 / 局域网 / 云端通用)

启动方式:
  python web_server.py               # 默认监听 0.0.0.0:8765 并自动打开浏览器
  python web_server.py --port 8080 --no-browser   # 服务器 / 无头部署模式
"""
import argparse
import base64
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = ROOT
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import nota_accounts as accounts
WEB_DIR = os.path.join(ROOT, "web")
TRAIN_DIR = os.path.join(ROOT, "train")
HYBRID_SCRIPT = os.path.join(TRAIN_DIR, "hybrid_omr.py")

SUPPORTED_EXTS = {
    ".pdf", ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".mxl", ".xml", ".musicxml"
}

JOBS = {}
JOBS_LOCK = threading.Lock()
_OMR_LOCK = threading.Lock()


def _prune_old_jobs_and_cache():
    """Prevent unbounded RAM growth in JOBS and disk growth in orig_pages."""
    now = time.time()
    with JOBS_LOCK:
        stale = [k for k, v in JOBS.items() if v.get("status") in ("done", "error", "cancelled") and (now - v.get("created", now)) > 1800]
        for k in stale:
            JOBS.pop(k, None)
        if len(JOBS) > 25:
            finished = sorted(
                [(k, v.get("created", 0)) for k, v in JOBS.items() if v.get("status") in ("done", "error", "cancelled")],
                key=lambda x: x[1],
            )
            for k, _ in finished[:-20]:
                JOBS.pop(k, None)
    try:
        orig_root = os.path.join(accounts.DATA_DIR, "orig_pages")
        if os.path.isdir(orig_root):
            entries = sorted(
                [(os.path.join(orig_root, d), os.path.getmtime(os.path.join(orig_root, d))) for d in os.listdir(orig_root)],
                key=lambda x: x[1],
            )
            if len(entries) > 60:
                for p, _ in entries[:-60]:
                    shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass


def get_lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def translate_log_for_user(raw):
    """套一层中文展示翻译，底层 Python 引擎日志原样保留。"""
    if not raw or not raw.strip():
        return ""
    s = raw.strip()
    low = s.lower()
    if "[rapidocr]" in low or "onnxruntime" in low or "userwarning" in low:
        return ""

    m = re.search(r"HybridOMR:\s*page\s+(\d+)/(\d+)\s*->\s*detected\s+(\d+)\s+system\(s\)", s, re.I)
    if m:
        return f"正在识别第 {m.group(1)}/{m.group(2)} 页（检测到 {m.group(3)} 行谱表，正在逐行高清识谱）..."

    m = re.search(r"HybridOMR:\s*page\s+(\d+)\s+auto-deskewed\s+by\s+([+\-]?\d+(?:\.\d+)?)\s*deg", s, re.I)
    if m:
        return f"第 {m.group(1)} 页检测到轻微倾斜，已自动纠偏（{m.group(2)}°）"

    m = re.search(r"HybridOMR:\s*running per-measure 2x zoomed TTA.*on page\s+(\d+)/(\d+)", s, re.I)
    if m:
        return f"正在对第 {m.group(1)}/{m.group(2)} 页执行逐小节 2 倍高清放大复核（力度 / 渐强 / 房子 / 升降号）..."

    m = re.search(r"MeasureAuditor:\s*M(\d+)\s+upgraded hollow half-notehead", s, re.I)
    if m:
        return f"终审复查：已将第 {m.group(1)} 小节的空心二分音符校准为 2 拍"

    m = re.search(r"MeasureAuditor:\s*M(\d+)\s+restored missing dot", s, re.I)
    if m:
        return f"终审复查：已补回第 {m.group(1)} 小节漏检的附点时值"

    m = re.search(r"MeasureAuditor:\s*M(\d+)\s+rhythm fixed\s*\(([^)]+)\)", s, re.I)
    if m:
        return f"终审复查：已校准第 {m.group(1)} 小节时值（{m.group(2).replace('beats', '拍')}）"

    m = re.search(r"HybridOMR:\s*MeasureAuditor fixed\s+(\d+)\s+measure\(s\)\s+on page\s+(\d+)", s, re.I)
    if m:
        return f"终审复查：第 {m.group(2)} 页共自动校准了 {m.group(1)} 个小节的节奏时值"

    m = re.search(r"HybridOMR done:\s*measures\s*=\s*(\d+)", s, re.I)
    if m:
        return f"识别完成，共提取 {m.group(1)} 个小节，正在生成简谱排版..."

    m = re.search(r"homr skipped sys\s+(\d+)", s, re.I)
    if m:
        return f"第 {m.group(1)} 行未检测到有效音符，已自动跳过"

    if any("\u4e00" <= ch <= "\u9fff" for ch in s):
        return s
    if "error" in low or "exception" in low or "traceback" in low:
        return "引擎提示：" + s
    return ""


def _parse_direct_musicxml(file_path, title):
    sys.path.insert(0, TRAIN_DIR)
    import hybrid_omr as homr

    xml_path = file_path
    tmp_extract = None
    try:
        if file_path.lower().endswith(".mxl"):
            tmp_extract = tempfile.mkdtemp(prefix="nota_mxl_")
            with zipfile.ZipFile(file_path, "r") as zf:
                xml_names = [n for n in zf.namelist() if n.endswith(".xml") and "META-INF" not in n]
                if not xml_names:
                    raise RuntimeError("MXL 压缩包内未找到有效的 MusicXML 文件")
                xml_path = zf.extract(xml_names[0], tmp_extract)
        measures, st_cnt, _ = homr.parse_musicxml_to_measures(xml_path, 0, 0, 1)
        score = {
            "Title": title,
            "Subtitle": "",
            "Composer": "",
            "Instrument": "",
            "TempoText": "",
            "TempoBpm": 0.0,
            "Software": "",
            "Parts": [{"Id": "P1", "Name": "Part 1", "StavesCount": max(1, st_cnt), "Measures": measures}],
        }
        homr.validate_meter_and_rests(score)
        return score
    finally:
        if tmp_extract:
            shutil.rmtree(tmp_extract, ignore_errors=True)


def _save_original_pages(job_id, file_paths):
    """Persist crisp preview images of the original uploaded staff PDF/images so users can inspect them anytime."""
    out_dir = os.path.join(accounts.DATA_DIR, "orig_pages", re.sub(r"[^a-zA-Z0-9_-]", "", job_id))
    os.makedirs(out_dir, exist_ok=True)
    urls = []
    idx = 0
    for fp in file_paths:
        ext = os.path.splitext(fp)[1].lower()
        try:
            if ext == ".pdf":
                import fitz
                doc = fitz.open(fp)
                mat = fitz.Matrix(1.8, 1.8)
                for page in doc:
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    fn = f"page_{idx:03d}.jpg"
                    pix.save(os.path.join(out_dir, fn), jpg_quality=86)
                    urls.append(f"api/orig-page/{job_id}/{fn}")
                    idx += 1
                doc.close()
            elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
                from PIL import Image
                im = Image.open(fp).convert("RGB")
                if max(im.size) > 2200:
                    im.thumbnail((2200, 2200))
                fn = f"page_{idx:03d}.jpg"
                im.save(os.path.join(out_dir, fn), "JPEG", quality=86)
                urls.append(f"api/orig-page/{job_id}/{fn}")
                idx += 1
        except Exception as e:
            print(f"[Nota orig-pages] failed on {fp}: {e}", flush=True)
    return urls


_BENCH_PATH = os.path.join(accounts.DATA_DIR, "omr_bench.json")


def _load_sec_per_page():
    try:
        with open(_BENCH_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
            v = float(d.get("secPerPage", 22.0))
            if 2.0 <= v <= 300.0:
                return v
    except Exception:
        pass
    return 22.0


def _save_sec_per_page(measured_sec_per_page):
    try:
        if not (1.5 <= measured_sec_per_page <= 300.0):
            return
        old = _load_sec_per_page()
        blended = round(old * 0.4 + measured_sec_per_page * 0.6, 2)
        with open(_BENCH_PATH, "w", encoding="utf-8") as f:
            json.dump({"secPerPage": blended, "updated": int(time.time())}, f)
    except Exception:
        pass


def _prewarm_omr_models():
    """Quietly pre-load TinyUNet + homr in background at app startup so first recognition has zero cold-start delay."""
    try:
        if TRAIN_DIR not in sys.path:
            sys.path.insert(0, TRAIN_DIR)
        import hybrid_omr as _hm
        _hm._get_cached_unet()
        _hm.ensure_homr_weights(False)
    except Exception:
        pass


def _run_conversion_job(job_id, file_paths, cleanup_dir):
    t_job_start = time.time()
    base_sec_per_page = _load_sec_per_page()
    try:
        orig_pages = _save_original_pages(job_id, file_paths)
        n_total_pages = max(1, len(orig_pages) if orig_pages else len(file_paths))
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id]["totalPages"] = n_total_pages
                JOBS[job_id]["curPage"] = 1
                JOBS[job_id]["completedPages"] = 0
                JOBS[job_id]["progress"] = 1.0
                JOBS[job_id]["etaSec"] = round(n_total_pages * base_sec_per_page, 1)
                JOBS[job_id]["message"] = f"正在启动识别引擎（共 {n_total_pages} 页）..."

        first_file = file_paths[0]
        ext0 = os.path.splitext(first_file)[1].lower()
        title = os.path.splitext(os.path.basename(first_file))[0]

        if len(file_paths) == 1 and ext0 in (".mxl", ".xml", ".musicxml"):
            with JOBS_LOCK:
                JOBS[job_id]["message"] = "检测到 MusicXML 乐谱，正在直接解析..."
                JOBS[job_id]["progress"] = 50.0
                JOBS[job_id]["etaSec"] = 1.0
            score = _parse_direct_musicxml(first_file, title)
        else:
            if TRAIN_DIR not in sys.path:
                sys.path.insert(0, TRAIN_DIR)
            import hybrid_omr as _homr_mod

            def _on_prog(raw_line):
                zh = translate_log_for_user(raw_line)
                if zh:
                    with JOBS_LOCK:
                        if job_id in JOBS:
                            JOBS[job_id]["message"] = zh

            def _on_stats(info):
                tp = max(1, int(info.get("totalPages") or n_total_pages))
                cp = max(1, min(tp, int(info.get("curPage") or 1)))
                done_p = max(0, min(tp, int(info.get("completedPages") or 0)))
                p_frac = max(0.0, min(1.0, float(info.get("pageFrac") or 0.0)))
                phase = info.get("phase") or ""
                # Exact 100 / N per-page allocation!
                if phase == "page_done":
                    work_done = done_p / float(tp)
                else:
                    work_done = ((cp - 1) + p_frac) / float(tp)
                pct = max(1.0, min(99.0, work_done * 100.0))
                elapsed = max(0.5, time.time() - t_job_start)
                # Real reference-based ETA: blend machine benchmark + live measured speed
                bench_rem = max(1.0, (1.0 - work_done) * tp * base_sec_per_page)
                if work_done >= 0.04 and elapsed >= 1.5:
                    live_rem = max(1.0, elapsed * (1.0 - work_done) / work_done)
                    w_live = min(0.88, work_done / 0.15)
                    eta = w_live * live_rem + (1.0 - w_live) * bench_rem
                else:
                    eta = bench_rem
                with JOBS_LOCK:
                    if job_id in JOBS:
                        JOBS[job_id]["totalPages"] = tp
                        JOBS[job_id]["curPage"] = cp
                        JOBS[job_id]["completedPages"] = done_p
                        JOBS[job_id]["progress"] = round(pct, 1)
                        JOBS[job_id]["etaSec"] = round(max(1.0, min(1800.0, eta)), 1)

            def _is_cancelled():
                with JOBS_LOCK:
                    return bool(JOBS.get(job_id, {}).get("cancelled"))

            with _OMR_LOCK:
                score = _homr_mod.recognize_hybrid(
                    list(file_paths), progress_cb=_on_prog, cancel_cb=_is_cancelled, stats_cb=_on_stats
                )
            with JOBS_LOCK:
                if JOBS.get(job_id, {}).get("cancelled"):
                    JOBS[job_id]["status"] = "cancelled"
                    JOBS[job_id]["message"] = "已取消识别"
                    return
            _save_sec_per_page((time.time() - t_job_start) / float(n_total_pages))

        if orig_pages:
            score["_origPages"] = orig_pages
        m_cnt = len(score.get("Parts", [{}])[0].get("Measures", []))
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["progress"] = 100.0
            JOBS[job_id]["etaSec"] = 0.0
            JOBS[job_id]["message"] = f"识别完成，共 {m_cnt} 小节"
            JOBS[job_id]["measuresCount"] = m_cnt
            JOBS[job_id]["origPages"] = orig_pages
            JOBS[job_id]["score"] = score
    except Exception as ex:
        with JOBS_LOCK:
            if JOBS.get(job_id, {}).get("cancelled"):
                JOBS[job_id]["status"] = "cancelled"
                JOBS[job_id]["message"] = "已取消识别"
            else:
                JOBS[job_id]["status"] = "error"
                JOBS[job_id]["error"] = str(ex)
                JOBS[job_id]["message"] = "识别失败：" + str(ex)
    finally:
        shutil.rmtree(cleanup_dir, ignore_errors=True)
        _prune_old_jobs_and_cache()


def _safe_filename(name, fallback="score.png"):
    base = os.path.basename(urllib.parse.unquote(name or fallback))
    base = re.sub(r'[\x00-\x1f<>:"/\\|?*]+', "_", base).strip(" .")
    return base or fallback


class NotaHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Keep console output crisp and uncluttered
        pass

    def _send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html_path = os.path.join(WEB_DIR, "index.html")
            if not os.path.exists(html_path):
                self.send_error(404, "web/index.html not found")
                return
            with open(html_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path in ("/nota_icon.png", "/favicon.ico"):
            fp = os.path.join(WEB_DIR, "nota_icon.png") if parsed.path.endswith(".png") else os.path.join(BASE_DIR, "nota.ico")
            if not os.path.isfile(fp):
                fp = os.path.join(WEB_DIR, "nota_icon.png")
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    data = f.read()
                ctype = "image/png" if fp.endswith(".png") else "image/x-icon"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(data)
                return

        if parsed.path.startswith("/ai_logos/"):
            fname = os.path.basename(parsed.path)
            fp = os.path.join(WEB_DIR, "ai_logos", fname)
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    data = f.read()
                ctype = "image/svg+xml" if fname.endswith(".svg") else "image/png"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(data)
                return

        if parsed.path.startswith("/api/orig-page/"):
            parts = parsed.path[len("/api/orig-page/"):].split("/", 1)
            if len(parts) == 2:
                jid = re.sub(r"[^a-zA-Z0-9_-]", "", parts[0])
                fn = os.path.basename(parts[1])
                fp = os.path.join(accounts.DATA_DIR, "orig_pages", jid, fn)
                if os.path.isfile(fp):
                    with open(fp, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self.send_error(404, "Page Not Found")
            return

        if parsed.path == "/api/first-run":
            flag = os.path.join(BASE_DIR, ".first_run")
            lang_fp = os.path.join(BASE_DIR, "installer_lang.txt")
            inst_lang = ""
            if os.path.isfile(lang_fp):
                try:
                    inst_lang = open(lang_fp, "r", encoding="utf-8").read().strip()
                except Exception:
                    pass
            self._send_json({"firstRun": os.path.isfile(flag), "installerLang": inst_lang}, 200)
            return

        if parsed.path in ("/api/auth/me", "/api/library"):
            tok = self.headers.get("X-Nota-Token") or ""
            if parsed.path == "/api/library":
                code, obj = accounts.get_library(tok)
            else:
                u = accounts.user_from_token(tok)
                cfg = accounts.get_cloud_config()
                code, obj = 200, {
                    "loggedIn": bool(u),
                    "user": u,
                    "hasEmailJs": bool(cfg.get("emailjs_service_id") and cfg.get("emailjs_template_id") and cfg.get("emailjs_public_key")),
                    "hasCloud": accounts._sb_enabled(cfg),
                }
            self._send_json(obj, code)
            return

        if parsed.path == "/api/status":
            qs = urllib.parse.parse_qs(parsed.query)
            job_id = (qs.get("jobId") or [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self._send_json({"status": "error", "error": "任务不存在或已过期"}, 404)
                return
            self._send_json({k: v for k, v in job.items() if not k.startswith("_")}, 200)
            return

        self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/first-run/done":
            flag = os.path.join(BASE_DIR, ".first_run")
            try:
                if os.path.isfile(flag):
                    os.remove(flag)
            except Exception:
                pass
            self._send_json({"ok": True}, 200)
            return
        if parsed.path == "/api/feedback":
            try:
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n) if 0 < n <= 2 * 1024 * 1024 else b"{}"
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self._send_json({"error": "bad_json"}, 400)
                return
            rec = {
                "ts": int(time.time()),
                "category": str(payload.get("category") or "general")[:40],
                "message": str(payload.get("message") or "").strip()[:2000],
                "contact": str(payload.get("contact") or "").strip()[:120],
            }
            if not rec["message"]:
                self._send_json({"error": "empty"}, 400)
                return
            try:
                fb_path = os.path.join(accounts.DATA_DIR, "feedback.jsonl")
                with open(fb_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass
            cfg = accounts.get_cloud_config()
            ej = None
            if cfg.get("emailjs_service_id") and cfg.get("emailjs_template_id") and cfg.get("emailjs_public_key"):
                ej = {
                    "service_id": str(cfg.get("emailjs_service_id")).strip(),
                    "template_id": str(cfg.get("emailjs_template_id")).strip(),
                    "user_id": str(cfg.get("emailjs_public_key")).strip(),
                    "to_email": "maizuming19@gmail.com",
                }
            self._send_json({"ok": True, "emailJs": ej}, 200)
            return

        if parsed.path in ("/api/auth/check-email", "/api/auth/send-code", "/api/auth/register", "/api/auth/login", "/api/auth/reset-password", "/api/auth/change-password", "/api/auth/verify", "/api/auth/logout", "/api/auth/profile", "/api/library/save", "/api/library/stage", "/api/library/commit", "/api/library/discard"):
            try:
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n) if 0 < n <= 200 * 1024 * 1024 else b"{}"
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self._send_json({"error": "bad_json"}, 400)
                return
            tok = self.headers.get("X-Nota-Token") or ""
            if parsed.path == "/api/auth/check-email":
                code, obj = accounts.check_email(payload.get("email"))
            elif parsed.path == "/api/auth/send-code":
                code, obj = accounts.send_code(payload.get("email") or payload.get("ident"), mode=payload.get("mode", "register"))
            elif parsed.path == "/api/auth/register":
                code, obj = accounts.register_account(
                    payload.get("email"),
                    payload.get("code"),
                    payload.get("nickname"),
                    payload.get("password"),
                    payload.get("confirmPassword"),
                    avatar=payload.get("avatar", ""),
                )
            elif parsed.path == "/api/auth/login":
                code, obj = accounts.login_password(payload.get("email"), payload.get("password"))
            elif parsed.path == "/api/auth/reset-password":
                code, obj = accounts.reset_password(
                    payload.get("email"),
                    payload.get("code"),
                    payload.get("newPassword"),
                    payload.get("confirmPassword"),
                )
            elif parsed.path == "/api/auth/change-password":
                code, obj = accounts.change_password(
                    tok,
                    payload.get("oldPassword"),
                    payload.get("newPassword"),
                    payload.get("confirmPassword"),
                )
            elif parsed.path == "/api/auth/verify":
                code, obj = accounts.verify_code(
                    payload.get("ident") or payload.get("phone"),
                    payload.get("code"),
                    avatar=payload.get("avatar", ""),
                    nickname=payload.get("nickname", ""),
                )
            elif parsed.path == "/api/auth/profile":
                code, obj = accounts.update_profile(
                    tok,
                    avatar=payload.get("avatar"),
                    nickname=payload.get("nickname"),
                )
            elif parsed.path == "/api/auth/logout":
                accounts.logout(tok)
                code, obj = 200, {"ok": True}
            elif parsed.path == "/api/library/stage":
                code, obj = accounts.stage_library(tok, payload)
            elif parsed.path == "/api/library/commit":
                code, obj = accounts.commit_library(tok)
            elif parsed.path == "/api/library/discard":
                code, obj = accounts.discard_library(tok)
            else:
                code, obj = accounts.save_library(tok, payload)
            self._send_json(obj, code)
            return
        cl = int(self.headers.get("Content-Length") or "0")
        if cl <= 0 or cl > 150 * 1024 * 1024:
            self._send_json({"error": "上传内容为空或超过 150MB 限制"}, 400)
            return
        body = self.rfile.read(cl)

        if parsed.path == "/api/convert":
            raw_name = self.headers.get("X-Filename") or "score.png"
            fname = _safe_filename(raw_name)
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXTS:
                self._send_json({"error": f"不支持的文件格式: {ext}"}, 400)
                return
            work_dir = tempfile.mkdtemp(prefix="nota_job_")
            fp = os.path.join(work_dir, fname)
            with open(fp, "wb") as f:
                f.write(body)
            job_id = uuid.uuid4().hex[:12]
            with JOBS_LOCK:
                JOBS[job_id] = {"status": "running", "message": "已接收文件，准备识别...", "measuresCount": 0, "score": None, "error": ""}
            threading.Thread(target=_run_conversion_job, args=(job_id, [fp], work_dir), daemon=True).start()
            self._send_json({"jobId": job_id}, 200)
            return

        if parsed.path == "/api/convert-batch":
            try:
                payload = json.loads(body.decode("utf-8"))
                files = payload.get("files") or []
            except Exception:
                self._send_json({"error": "无效的批量上传请求"}, 400)
                return
            if not files:
                self._send_json({"error": "未选择任何文件"}, 400)
                return
            work_dir = tempfile.mkdtemp(prefix="nota_batch_")
            saved = []
            for idx, item in enumerate(files):
                fname = _safe_filename(item.get("name") or f"page_{idx + 1}.png", f"page_{idx + 1}.png")
                ext = os.path.splitext(fname)[1].lower()
                if ext not in SUPPORTED_EXTS:
                    continue
                fp = os.path.join(work_dir, f"{idx:03d}_{fname}")
                with open(fp, "wb") as f:
                    f.write(base64.b64decode(item.get("data") or ""))
                saved.append(fp)
            if not saved:
                shutil.rmtree(work_dir, ignore_errors=True)
                self._send_json({"error": "没有可识别的乐谱文件"}, 400)
                return
            job_id = uuid.uuid4().hex[:12]
            with JOBS_LOCK:
                JOBS[job_id] = {"status": "running", "message": f"已接收 {len(saved)} 个文件，准备连续识别...", "measuresCount": 0, "score": None, "error": ""}
            threading.Thread(target=_run_conversion_job, args=(job_id, saved, work_dir), daemon=True).start()
            self._send_json({"jobId": job_id}, 200)
            return

        if parsed.path in ("/api/export-pdf", "/api/export-png"):
            want_png = (parsed.path == "/api/export-png")
            work_dir = None
            try:
                payload = json.loads(body.decode("utf-8"))
                html_doc = payload.get("html") or ""
                title = (payload.get("title") or "Nota_简谱").strip()
                if not html_doc:
                    self._send_json({"error": "没有可导出的乐谱内容"}, 400)
                    return
                safe_title = re.sub(r'[\\/:*?"<>|\r\n]+', "_", title)[:80] or "Nota_简谱"
                work_dir = tempfile.mkdtemp(prefix="nota_pdf_")
                html_path = os.path.join(work_dir, "score.html")
                pdf_path = os.path.join(work_dir, "score.pdf")

                browser_cands = [
                    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                    "/Applications/Chromium.app/Contents/MacOS/Chromium",
                    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
                    "/Applications/Arc.app/Contents/MacOS/Arc",
                    os.path.expanduser("~/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                    os.path.expanduser("~/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
                    shutil.which("msedge") or "",
                    shutil.which("chromium") or "",
                    shutil.which("google-chrome") or "",
                    shutil.which("chromium-browser") or "",
                ]
                browser_exe = next((p for p in browser_cands if p and os.path.isfile(p)), "")
                if not browser_exe:
                    self._send_json({"error": "未找到内置 Edge/Chrome 渲染器"}, 500)
                    return

                # Sanitize HTML against file:// LFI / external SSRF before headless PDF render
                html_doc = re.sub(r'(?i)(?:file|ftp)://[^\s"\'<>]+', "", html_doc)
                html_doc = re.sub(r'(?i)<(iframe|object|embed|applet)\b[^>]*>.*?</\1>', "", html_doc, flags=re.S)
                with open(html_path, "w", encoding="utf-8") as _hf:
                    _hf.write(html_doc)

                from pathlib import Path
                file_url = Path(html_path).resolve().as_uri()
                prof_dir = os.path.join(work_dir, "edge_prof")
                kw = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "timeout": 90}
                if os.name == "nt":
                    kw["creationflags"] = subprocess.CREATE_NO_WINDOW
                for hl_flag in ("--headless=new", "--headless"):
                    cmd = [
                        browser_exe,
                        hl_flag,
                        "--disable-gpu",
                        "--no-sandbox",
                        "--no-first-run",
                        "--disable-extensions",
                        "--disable-sync",
                        "--disable-default-apps",
                        "--disable-background-networking",
                        "--disable-component-update",
                        "--no-pdf-header-footer",
                        "--print-to-pdf-no-header",
                        f"--user-data-dir={prof_dir}",
                        f"--print-to-pdf={pdf_path}",
                        file_url,
                    ]
                    subprocess.run(cmd, **kw)
                    if os.path.isfile(pdf_path) and os.path.getsize(pdf_path) >= 200:
                        break

                if not os.path.isfile(pdf_path) or os.path.getsize(pdf_path) < 200:
                    self._send_json({"error": "渲染失败，请稍后重试"}, 500)
                    return

                if want_png:
                    import fitz
                    from PIL import Image
                    import io as _io
                    doc = fitz.open(pdf_path)
                    imgs = []
                    mat = fitz.Matrix(2.2, 2.2)
                    for pg in doc:
                        pix = pg.get_pixmap(matrix=mat, alpha=False)
                        imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
                    doc.close()
                    if not imgs:
                        self._send_json({"error": "PNG 渲染为空"}, 500)
                        return
                    total_w = max(im.width for im in imgs)
                    total_h = sum(im.height for im in imgs)
                    stitched = Image.new("RGB", (total_w, total_h), (255, 255, 255))
                    y_off = 0
                    for im in imgs:
                        stitched.paste(im, (0, y_off))
                        y_off += im.height
                    buf = _io.BytesIO()
                    stitched.save(buf, format="PNG", optimize=True)
                    out_bytes = buf.getvalue()
                    enc_name = urllib.parse.quote(safe_title + ".png")
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Disposition", f"attachment; filename=\"nota.png\"; filename*=UTF-8''{enc_name}")
                    self.send_header("Content-Length", str(len(out_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(out_bytes)
                    return

                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                enc_name = urllib.parse.quote(safe_title + ".pdf")
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", f"attachment; filename=\"nota.pdf\"; filename*=UTF-8''{enc_name}")
                self.send_header("Content-Length", str(len(pdf_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(pdf_bytes)
                return
            except Exception as ex:
                self._send_json({"error": "导出失败: " + str(ex)}, 500)
                return
            finally:
                if work_dir:
                    try:
                        shutil.rmtree(work_dir, ignore_errors=True)
                    except Exception:
                        pass

        if parsed.path == "/api/preprocess-image":
            try:
                import cv2
                import numpy as np
                payload = json.loads(body.decode("utf-8", errors="replace"))
                raw_b64 = str(payload.get("data") or "")
                if "," in raw_b64:
                    raw_b64 = raw_b64.split(",", 1)[1]
                img_bytes = base64.b64decode(raw_b64)
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    self._send_json({"error": "无法解析图片"}, 400)
                    return
                rot = int(payload.get("rotate") or 0) % 360
                if rot == 90:
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif rot == 180:
                    img = cv2.rotate(img, cv2.ROTATE_180)
                elif rot == 270:
                    img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if payload.get("deshadow", True):
                    # Illumination shadow removal (divide by morphological background)
                    dil = cv2.dilate(gray, np.ones((7, 7), np.uint8))
                    bg = cv2.medianBlur(dil, 31)
                    diff = 255 - cv2.absdiff(gray, bg)
                    gray = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
                if payload.get("enhance", True):
                    # Crisp print-like contrast enhancement preserving thin staff lines
                    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
                    gray = clahe.apply(gray)
                    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    # Blend 65% crisp Otsu + 35% clean grayscale to keep fine stems/dots anti-aliased
                    gray = cv2.addWeighted(bw, 0.65, gray, 0.35, 0)
                ok, buf = cv2.imencode(".png", gray)
                if not ok:
                    self._send_json({"error": "编码失败"}, 500)
                    return
                out_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                self._send_json({"ok": True, "data": out_b64, "dataUrl": "data:image/png;base64," + out_b64}, 200)
                return
            except Exception as ex:
                self._send_json({"error": "预处理失败: " + str(ex)}, 500)
                return

        if parsed.path.startswith("/api/cancel/"):
            jid = parsed.path[len("/api/cancel/"):].strip("/")
            with JOBS_LOCK:
                j = JOBS.get(jid)
                if not j:
                    self._send_json({"error": "job_not_found"}, 404)
                    return
                j["cancelled"] = True
                j["status"] = "cancelled"
                j["message"] = "已取消识别"
                proc = j.get("_proc")
                if proc is not None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            self._send_json({"ok": True, "cancelled": True})
            return

        self.send_error(404, "Not Found")


def main():
    parser = argparse.ArgumentParser(description="Nota · 五线谱转简谱网页服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1 仅本机安全访问；传 0.0.0.0 可开启局域网访问)")
    parser.add_argument("--port", type=int, default=8765, help="监听端口 (默认 8765)")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    args = parser.parse_args()

    threading.Timer(1.5, _prewarm_omr_models).start()
    srv = ThreadingHTTPServer((args.host, args.port), NotaHandler)
    lan_ip = get_lan_ip()
    local_url = f"http://127.0.0.1:{args.port}"
    lan_url = f"http://{lan_ip}:{args.port}"
    print("=" * 56)
    print("  Nota 网页版服务已启动")
    print(f"  本机访问 : {local_url}")
    print(f"  局域网/手机访问 : {lan_url}")
    print("  按 Ctrl+C 停止服务")
    print("=" * 56, flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nNota 服务已停止。")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
