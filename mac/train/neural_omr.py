"""End-to-end Neural OMR Engine: TinyUNet (61 classes) + Geometry + Strict Music-Theory Rhythm Solver -> ScoreModel JSON."""
import json, math, os, sys
import numpy as np
import cv2
import pymupdf
import torch
import torch.nn.functional as F
from train_omr import TinyUNet, NCLS
from render_data import CLASSES, CID, NORM_SS

HERE = os.path.dirname(os.path.abspath(__file__))
DYN_CLASSES = [
    ("dyn_ppp", "ppp"), ("dyn_pp", "pp"), ("dyn_p", "p"),
    ("dyn_mp", "mp"), ("dyn_mf", "mf"),
    ("dyn_fff", "fff"), ("dyn_ff", "ff"), ("dyn_f", "f"),
    ("dyn_sf", "sfz"), ("dyn_fp", "fp"),
]
ART_CLASSES = [
    ("staccato", "staccato"), ("accent", "accent"), ("tenuto", "tenuto"),
    ("marcato", "accent"), ("fermata", "fermata"), ("tremolo", "tremolo"),
    ("bow_down", "down-bow"), ("bow_up", "up-bow"), ("ornament", "trill"),
]
SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]
STEP_TO_LETTER = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
STEP_TO_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def load_pages_clean_gray(path):
    """Load PDF or image (supporting Unicode paths) and suppress colored watermarks."""
    ext = os.path.splitext(path)[1].lower()
    bgr_pages = []
    if ext == ".pdf":
        doc = pymupdf.open(path)
        for page in doc:
            w, h = page.rect.width, page.rect.height
            scale = 2.6
            if w * scale > 2600:
                scale = 2600.0 / w
            if h * scale > 3600:
                scale = min(scale, 3600.0 / h)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            bgr_pages.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    else:
        raw = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError("Cannot decode image: " + path)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            # Composite transparent PNG (RGBA) onto pure white background so transparent pixels never turn dark!
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr_f = img[:, :, :3].astype(np.float32)
            img = np.clip(bgr_f * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
        bgr_pages.append(img)

    grays = []
    for bgr in bgr_pages:
        b = bgr[:, :, 0].astype(np.int32)
        g = bgr[:, :, 1].astype(np.int32)
        r = bgr[:, :, 2].astype(np.int32)
        luma = ((299 * r + 587 * g + 114 * b + 500) // 1000).astype(np.uint8)
        chroma = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)).astype(np.uint8)
        # Wipe out colored watermarks (red/pink/blue/cyan)
        # Remove only bright saturated colored watermarks; preserve colored teaching notes & aged/yellow paper!
        luma[(chroma > 48) & (luma > 135)] = 255
        luma = enhance_blurry_gray(luma)
        grays.append(luma)
    return grays


def enhance_blurry_gray(gray):
    """Adaptive restoration for blurry, low-contrast, or photographed sheet music.
    Leaves crisp digital PDF renders untouched; gently rescues blurry/faint scans via
    CLAHE local contrast + unsharp masking so noteheads, hollow cavities, dots & #/b/♮/x are crisp.
    """
    h, w = gray.shape
    if h < 64 or w < 64:
        return gray
    sc = min(1.0, 1200.0 / max(1, w))
    probe = cv2.resize(gray, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA) if sc < 0.99 else gray
    lap_var = float(cv2.Laplacian(probe, cv2.CV_64F).var())
    p5, p95 = np.percentile(probe, [5, 95])
    contrast = float(p95 - p5)
    # Crisp digital renders have lap_var >= 350 and contrast >= 180 -> keep 100% original!
    if lap_var >= 320.0 and contrast >= 175.0:
        return gray
    out = gray.copy()
    if contrast < 175.0 or p95 < 230.0:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        out = clahe.apply(out)
        # Normalize white paper background cleanly to 255
        bg = float(np.percentile(out, 90))
        if bg > 120.0:
            out = np.clip(out.astype(np.float32) * (255.0 / bg), 0, 255).astype(np.uint8)
    if lap_var < 320.0:
        sigma = 1.6 if lap_var < 120.0 else 1.1
        amount = 0.72 if lap_var < 120.0 else 0.45
        blur = cv2.GaussianBlur(out, (0, 0), sigma)
        out = cv2.addWeighted(out, 1.0 + amount, blur, -amount, 0)
    return out


def estimate_page_skew_deg(gray, max_deg=8.0):
    """Estimate page tilt angle in [-max_deg, +max_deg] using horizontal staff-line projection variance.
    Returns angle in degrees (positive = counter-clockwise tilt; rotate by -angle to straighten).
    Returns 0.0 on straight digital scores so they are never resampled.
    """
    h, w = gray.shape
    if h < 40 or w < 100:
        return 0.0
    sc = min(1.0, 900.0 / max(1, w))
    small = cv2.resize(gray, (max(64, int(round(w * sc))), max(32, int(round(h * sc)))), interpolation=cv2.INTER_AREA) if sc < 0.99 else gray
    ink = (small < 220).astype(np.uint8)
    kw = max(9, min(19, small.shape[1] // 60))
    horiz = cv2.erode(cv2.dilate(ink, np.ones((3, 1), np.uint8)), np.ones((1, kw), np.uint8))
    if horiz.sum() < small.shape[1] * 1.5:
        return 0.0
    sh, sw = horiz.shape
    center = (sw * 0.5, sh * 0.5)

    def _score_angle(ang):
        if abs(ang) < 1e-4:
            proj = horiz.sum(axis=1, dtype=np.float64)
        else:
            M = cv2.getRotationMatrix2D(center, ang, 1.0)
            rot = cv2.warpAffine(horiz, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
            proj = rot.sum(axis=1, dtype=np.float64)
        return float(np.dot(proj, proj))

    base_sc = _score_angle(0.0)
    best_ang, best_sc = 0.0, base_sc
    for a in np.linspace(-max_deg, max_deg, int(round(max_deg * 8)) + 1):
        s = _score_angle(float(a))
        if s > best_sc:
            best_sc, best_ang = s, float(a)
    # Fine 0.05-deg refinement around best_ang
    for a in np.linspace(best_ang - 0.30, best_ang + 0.30, 13):
        s = _score_angle(float(a))
        if s > best_sc:
            best_sc, best_ang = s, float(a)
    # Require a meaningful sharpness gain (>= 8% over 0 deg) so straight digital scores stay 0.0
    if abs(best_ang) < 0.22 or best_sc < base_sc * 1.08:
        return 0.0
    return best_ang


def deskew_gray_if_needed(gray):
    """Return (deskewed_gray, angle_deg). Straight digital scores (angle == 0) are returned untouched."""
    ang = estimate_page_skew_deg(gray)
    if abs(ang) < 0.22:
        return gray, 0.0
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
    rot = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return rot, ang


def detect_staves_raw(gray):
    """Detect all 5-line staves directly on grayscale image using skew-aware grayscale horizontal opening
    (threshold-free: preserves faint gray lines AND never merges JPEG-ringing lines!) + 1D local-maxima 4-of-5 grid matching."""
    oh, ow = gray.shape
    det_sc = 1.0
    work = gray
    if ow < 1800:
        det_sc = min(3.0, 2000.0 / max(1, ow))
        work = cv2.resize(gray, (int(round(ow * det_sc)), int(round(oh * det_sc))), interpolation=cv2.INTER_CUBIC)
    h, w = work.shape
    # Deskew ONLY a local analysis copy if this image wasn't already deskewed
    ang = estimate_page_skew_deg(work)
    if abs(ang) >= 0.22:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        work = cv2.warpAffine(work, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # Grayscale horizontal opening: keeps any continuous horizontal line (even light gray!) while eliminating notes/stems/JPEG noise
    dark = (255 - work).astype(np.uint8)
    kw = max(19, min(35, w // 70))
    horiz_gray = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, kw), np.uint8))

    # Row score: mean horizontal-line darkness across the page (smoothly handles both black and faint-gray lines!)
    row_score = horiz_gray.mean(axis=1).astype(np.float32)
    max_rs = float(row_score.max()) if h > 0 else 0.0
    if max_rs < 4.0:
        return [], 12.0

    # 1D local-maxima peak detection (never merges closely-spaced staff lines into a single blob!)
    min_peak_val = max(4.5, max_rs * 0.16)
    win_r = 4
    peaks = []
    peak_scores = []
    for y in range(win_r, h - win_r):
        v = row_score[y]
        if v < min_peak_val:
            continue
        seg = row_score[y - win_r:y + win_r + 1]
        if v >= seg.max() and v > row_score[y - 1] - 1e-4:
            # Sub-pixel parabolic/centroid refinement around y
            r0, r1 = max(0, y - 2), min(h, y + 3)
            ws = float(np.dot(np.arange(r0, r1, dtype=np.float32), row_score[r0:r1]))
            wt = float(row_score[r0:r1].sum())
            py = ws / max(1e-6, wt)
            if not peaks or (py - peaks[-1]) >= 4.5:
                peaks.append(py)
                peak_scores.append(float(v))
            elif v > peak_scores[-1]:
                peaks[-1] = py
                peak_scores[-1] = float(v)

    if len(peaks) < 4:
        return [], 12.0

    raw_gaps = [peaks[k + 1] - peaks[k] for k in range(len(peaks) - 1) if 6.0 <= (peaks[k + 1] - peaks[k]) <= 45.0]
    if not raw_gaps:
        return [], 12.0
    # Use histogram mode around median so inter-staff gaps never bias d_est
    raw_gaps_arr = np.array(raw_gaps, dtype=np.float32)
    best_d, best_cnt = float(np.median(raw_gaps_arr)), -1
    for g in raw_gaps_arr:
        cnt = int(np.sum(np.abs(raw_gaps_arr - g) <= max(1.5, g * 0.15)))
        if cnt > best_cnt:
            best_cnt = cnt
            best_d = float(np.median(raw_gaps_arr[np.abs(raw_gaps_arr - g) <= max(1.5, g * 0.15)]))
    d_est = best_d

    # Adaptive ink mask for verifying horizontal span of each matched 5-line staff
    ink = (horiz_gray >= max(10, int(max_rs * 0.25))).astype(np.uint8)

    # Globally score ALL 4-of-5 / 5-of-5 candidate staves first (prevents dense 32nd-note horizontal beams
    # from greedily stealing real staff-line peaks before the true 5-of-5 full-width staff is formed!)
    cands = []
    for i in range(len(peaks)):
        y0 = peaks[i]
        matched_idx = [i]
        matched_k = [0]
        for k in range(1, 5):
            exp_y = y0 + k * d_est
            best_j, best_err = -1, d_est * 0.28
            for j in range(i + 1, len(peaks)):
                err = abs(peaks[j] - exp_y)
                if err < best_err:
                    best_err = err
                    best_j = j
            if best_j >= 0:
                matched_idx.append(best_j)
                matched_k.append(k)

        if len(matched_idx) >= 4:
            ks = np.array(matched_k, dtype=np.float64)
            ys = np.array([peaks[j] for j in matched_idx], dtype=np.float64)
            b, a = np.polyfit(ks, ys, 1)
            if d_est * 0.78 <= b <= d_est * 1.25:
                lines = [float(a + b * k) for k in range(5)]
                # Verify at least 4 lines have continuous horizontal ink spanning >= 28% of page width
                hits = np.zeros(w, dtype=np.int32)
                for ly in lines:
                    r0 = max(0, int(round(ly)) - 3)
                    r1 = min(h, int(round(ly)) + 4)
                    hits += ink[r0:r1, :].any(axis=0).astype(np.int32)
                cols = np.where(hits >= 4)[0]
                if len(cols) > w * 0.28:
                    mean_sc = float(np.mean([peak_scores[j] for j in matched_idx]))
                    span_w = int(cols[-1] - cols[0])
                    score = (len(matched_idx), mean_sc * (span_w / float(max(1, w))))
                    cands.append((score, matched_idx, lines, float(b), int(cols[0]), int(cols[-1]), mean_sc))

    # Select non-overlapping staves in descending quality order (5-of-5 full-width staves always win!)
    cands.sort(key=lambda c: c[0], reverse=True)
    used = [False] * len(peaks)
    raw_ink = (work < 210).astype(np.uint8)
    staves = []
    for score, matched_idx, lines, b, c_left, c_right, mean_sc in cands:
        if any(used[j] for j in matched_idx):
            continue
        if any(abs(lines[0] - ex["lines"][0] * det_sc) <= d_est * 3.8 for ex in staves):
            continue
        for j in matched_idx:
            used[j] = True
        # Refine true left_x / right_x using raw darkness (so clefs/flats at staff ends never shrink left_x!)
        raw_hits = np.zeros(w, dtype=np.int32)
        for ly in lines:
            r0 = max(0, int(round(ly)) - 2)
            r1 = min(h, int(round(ly)) + 3)
            raw_hits += raw_ink[r0:r1, :].any(axis=0).astype(np.int32)
        lx_ref = c_left
        gap_run = 0
        for cx in range(c_left, max(-1, c_left - int(round(w * 0.16))), -1):
            if raw_hits[cx] >= 4:
                lx_ref = cx
                gap_run = 0
            else:
                gap_run += 1
                if gap_run > max(6, int(round(d_est * 0.8))):
                    break
        rx_ref = c_right
        gap_run = 0
        for cx in range(c_right, min(w, c_right + int(round(w * 0.16)))):
            if raw_hits[cx] >= 4:
                rx_ref = cx
                gap_run = 0
            else:
                gap_run += 1
                if gap_run > max(6, int(round(d_est * 0.8))):
                    break
        staves.append({
            "lines": [ly / det_sc for ly in lines],
            "d": float(b) / det_sc,
            "left_x": int(round(lx_ref / det_sc)),
            "right_x": int(round(rx_ref / det_sc)),
            "_mean_sc": mean_sc,
        })

    staves.sort(key=lambda s: s["lines"][0])
    # Filter out narrow phantom staves AND indented horizontal 32nd-note beam stacks
    if len(staves) >= 2:
        max_sw = max(s["right_x"] - s["left_x"] for s in staves)
        max_ms = max(s.get("_mean_sc", 1.0) for s in staves)
        med_lx = float(np.median([s["left_x"] for s in staves]))
        d_med = float(np.median([s["d"] for s in staves]))
        kept = []
        for s in staves:
            sw = s["right_x"] - s["left_x"]
            if sw < max_sw * 0.55:
                continue
            if (s["left_x"] - med_lx) > d_med * 12.0 and s.get("_mean_sc", 0.0) < max_ms * 0.72:
                continue
            s.pop("_mean_sc", None)
            kept.append(s)
        staves = kept
    else:
        for s in staves:
            s.pop("_mean_sc", None)
    return staves, d_est / det_sc


def run_unet_tiled(gray, model, d_raw, tile=256, stride=192):
    scale = NORM_SS / max(5.0, float(d_raw))
    nh = max(tile, int(round(gray.shape[0] * scale)))
    nw = max(tile, int(round(gray.shape[1] * scale)))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    inp = (255.0 - resized.astype(np.float32)) / 255.0

    prob_sum = np.zeros((NCLS, nh, nw), dtype=np.float32)
    weight_sum = np.zeros((nh, nw), dtype=np.float32)

    ys = list(range(0, max(1, nh - tile + 1), stride))
    if not ys or ys[-1] != nh - tile:
        ys.append(max(0, nh - tile))
    xs = list(range(0, max(1, nw - tile + 1), stride))
    if not xs or xs[-1] != nw - tile:
        xs.append(max(0, nw - tile))

    coords = [(y0, x0) for y0 in ys for x0 in xs]
    batch_size = 16
    with torch.no_grad():
        for bi in range(0, len(coords), batch_size):
            chunk = coords[bi:bi + batch_size]
            batch_np = np.stack([inp[y0:y0 + tile, x0:x0 + tile] for (y0, x0) in chunk], axis=0)[:, None, :, :]
            t = torch.from_numpy(batch_np)
            probs_b = F.softmax(model(t), dim=1).numpy()
            for idx_c, (y0, x0) in enumerate(chunk):
                prob_sum[:, y0:y0 + tile, x0:x0 + tile] += probs_b[idx_c]
                weight_sum[y0:y0 + tile, x0:x0 + tile] += 1.0

    prob_sum /= np.maximum(1.0, weight_sum)[None, :, :]
    return resized, prob_sum, scale


def detect_staves(resized, probs):
    """Detect 5-line staves using dark ink projection + U-Net staffline map."""
    h, w = resized.shape
    ink = (resized < 175).astype(np.float32)
    sl_prob = probs[CID["staffline"]]
    row_score = (ink * (0.4 + 0.6 * sl_prob)).sum(axis=1)
    thresh = w * 0.08

    peaks = []
    y = 0
    while y < h:
        if row_score[y] >= thresh:
            s = y
            ws, wt = 0.0, 0.0
            while y < h and row_score[y] >= thresh * 0.6:
                ws += y * row_score[y]
                wt += row_score[y]
                y += 1
            if y - s <= 6:
                peaks.append(ws / max(1e-6, wt))
        else:
            y += 1

    staves = []
    i = 0
    while i + 4 < len(peaks):
        gaps = [peaks[i + k + 1] - peaks[i + k] for k in range(4)]
        avg = sum(gaps) / 4.0
        if 7.0 <= avg <= 14.0 and all(abs(g - avg) <= avg * 0.28 for g in gaps):
            lines = peaks[i:i + 5]
            # Find leftX / rightX where >= 3 staff lines have ink
            hits = np.zeros(w, dtype=np.int32)
            for ly in lines:
                r0 = max(0, int(round(ly)) - 2)
                r1 = min(h, int(round(ly)) + 3)
                hits += (ink[r0:r1, :].max(axis=0) > 0.5).astype(np.int32)
            cols = np.where(hits >= 3)[0]
            if len(cols) > w * 0.18:
                staves.append({
                    "lines": lines,
                    "d": (lines[4] - lines[0]) / 4.0,
                    "left_x": int(cols[0]),
                    "right_x": int(cols[-1]),
                })
                i += 5
                continue
        i += 1
    return staves


def group_into_systems(resized, staves):
    if not staves:
        return []
    h, w = resized.shape
    ink = resized < 220
    systems = [[staves[0]]]
    for i in range(1, len(staves)):
        prev = staves[i - 1]
        nxt = staves[i]
        d = prev["d"]
        gap = nxt["lines"][0] - prev["lines"][4]
        connected = False
        # Pair ONLY on a true continuous vertical connecting barline between the two staves!
        # Never block on left_x difference (dense chords/clefs can shorten one staff's detected left_x!).
        if d * 1.2 < gap < d * 18.0:
            y1 = int(round(prev["lines"][4]))
            y2 = int(round(nxt["lines"][0]))
            lx_c = min(prev["left_x"], nxt["left_x"])
            for x in range(max(0, lx_c - int(d * 3.0)), min(w, lx_c + int(d * 3.5))):
                if ink[y1:y2 + 1, x].mean() >= 0.76:
                    connected = True
                    break
            if not connected:
                rx_c = max(prev["right_x"], nxt["right_x"])
                for x in range(max(0, rx_c - int(d * 3.0)), min(w, rx_c + int(d * 2.5))):
                    if ink[y1:y2 + 1, x].mean() >= 0.76:
                        connected = True
                        break
        if connected:
            # Unify left_x / right_x across paired staves so downstream barlines & zoomed crops cover the full bar!
            u_lx = min(prev["left_x"], nxt["left_x"])
            u_rx = max(prev["right_x"], nxt["right_x"])
            prev["left_x"] = nxt["left_x"] = u_lx
            prev["right_x"] = nxt["right_x"] = u_rx
            systems[-1].append(nxt)
        else:
            systems.append([nxt])
    return systems


def detect_barlines(resized, probs, st):
    h, w = resized.shape
    ink = resized < 175
    y0 = max(0, int(round(st["lines"][0])) + 1)
    y1 = min(h - 1, int(round(st["lines"][4])) - 1)
    span = max(1, y1 - y0 + 1)
    bar_p = probs[CID["barline"]]
    rep_p = probs[CID["repeat_dot"]]
    d = st["d"]

    col_bar = np.zeros(w, dtype=bool)
    top_l = int(round(st["lines"][0]))
    bot_l = int(round(st["lines"][4]))
    top_band_0, top_band_1 = max(0, top_l - 2), min(h, top_l + 3)
    bot_band_0, bot_band_1 = max(0, bot_l - 2), min(h, bot_l + 3)
    for x in range(st["left_x"], st["right_x"] + 1):
        col = ink[y0:y1 + 1, x]
        cov = col.mean()
        if cov >= 0.96:
            # Rule 1: barline MUST strictly touch both top and bottom staff-line boundaries (±2px)
            if not ink[top_band_0:top_band_1, x].any() or not ink[bot_band_0:bot_band_1, x].any():
                continue
            # Verify no big white gap (distinguishes true barlines from note stems!)
            max_gap, cur_g = 0, 0
            for v in col:
                if not v:
                    cur_g += 1
                    if cur_g > max_gap:
                        max_gap = cur_g
                else:
                    cur_g = 0
            if max_gap <= 2:
                col_bar[x] = True

    raw = []
    x = st["left_x"]
    while x <= st["right_x"]:
        if col_bar[x]:
            x1 = x
            while x <= st["right_x"] and col_bar[x]:
                x += 1
            x2 = x - 1
            if x2 - x1 + 1 <= max(6, int(d * 0.9)):
                raw.append((x1, x2))
        else:
            x += 1

    bars = []
    i = 0
    while i < len(raw):
        x1, x2 = raw[i]
        kind = "normal"
        if i + 1 < len(raw) and raw[i + 1][0] - x2 <= d * 1.2:
            w1 = x2 - x1 + 1
            w2 = raw[i + 1][1] - raw[i + 1][0] + 1
            x2 = raw[i + 1][1]
            i += 2
            left_rep = rep_p[y0:y1 + 1, max(0, x1 - int(d * 1.2)):max(1, x1)].sum() > 3.0
            right_rep = rep_p[y0:y1 + 1, min(w - 1, x2 + 1):min(w, x2 + int(d * 1.3))].sum() > 3.0
            if right_rep or w1 > w2 * 1.5:
                kind = "repeat-start" if right_rep else "double"
            elif left_rep:
                kind = "repeat-end"
            elif w2 > w1 * 1.4:
                kind = "final"
            else:
                kind = "double"
        else:
            i += 1
        # Rule 2: reject spurious closely-spaced vertical stems/lines within minimum measure width
        min_bar_gap = max(d * 3.0, 22.0)
        cx_new = (x1 + x2) // 2
        if bars and kind == "normal" and (cx_new - bars[-1]["cx"]) < min_bar_gap:
            continue
        bars.append({"x1": x1, "x2": x2, "cx": cx_new, "kind": kind})
    return bars


def align_system_bounds(sys_staves):
    top = sys_staves[0]
    d = top["d"]
    xs = []
    for b in top["bars"]:
        if not xs or b["cx"] - xs[-1] > max(d * 3.0, 22.0):
            xs.append(b["cx"])
    if not xs or xs[0] - top["left_x"] > d * 5.0:
        xs.insert(0, top["left_x"])
    if top["right_x"] - xs[-1] > d * 3.5:
        xs.append(top["right_x"])
    return [(xs[i], xs[i + 1]) for i in range(len(xs) - 1) if xs[i + 1] - xs[i] >= max(d * 3.0, 22.0)]


def detect_header(probs, st, m0_right, is_first_sys, staff_idx, total_staves, active_fifths, active_beats, active_bt):
    d = st["d"]
    h, w = probs.shape[1], probs.shape[2]
    y0 = max(0, int(round(st["lines"][0] - d * 1.8)))
    y1 = min(h, int(round(st["lines"][4] + d * 1.8)))
    x0 = st["left_x"]
    x_lim = min(m0_right - int(d * 0.8), x0 + int(d * 15))

    # 1. Clef from U-Net (with vertical-extent & grand-staff sanity check)
    cx1 = min(x_lim, x0 + int(d * 4.5))
    s_g = float(probs[CID["clef_G"], y0:y1, x0:cx1].sum())
    s_f = float(probs[CID["clef_F"], y0:y1, x0:cx1].sum())
    s_c = float(probs[CID["clef_C"], y0:y1, x0:cx1].sum())
    # In a 2-staff grand staff, staff 0 is normally Treble (G) and staff 1 is Bass (F)
    if total_staves >= 2 and staff_idx == 0:
        s_g *= 1.8
    elif total_staves >= 2 and staff_idx == 1:
        s_f *= 1.8
    if max(s_g, s_f, s_c) > 12.0:
        if s_f > s_g and s_f >= s_c:
            clef = "F"
            clef_mask = probs[CID["clef_F"], y0:y1, x0:cx1] > 0.25
        elif s_c > s_g and s_c > s_f:
            clef = "C3"
            clef_mask = probs[CID["clef_C"], y0:y1, x0:cx1] > 0.25
        else:
            clef = "G"
            clef_mask = probs[CID["clef_G"], y0:y1, x0:cx1] > 0.25
        xs = np.where(clef_mask.any(axis=0))[0]
        clef_right = x0 + int(xs[-1]) if len(xs) else x0 + int(d * 3.2)
    else:
        clef = "F" if (total_staves >= 2 and staff_idx == 1) else "G"
        clef_right = x0 + int(d * 3.2)

    header_end = clef_right

    # 2. Key signature (sharps / flats right after clef, before time sig or noteheads)
    kx1 = clef_right + 1
    kx2 = min(x_lim, kx1 + int(d * 8.5))
    # Stop key search before first time-sig digit or notehead
    nh_any = (probs[CID["nh_filled"], y0:y1, kx1:kx2] + probs[CID["nh_half"], y0:y1, kx1:kx2] + probs[CID["nh_whole"], y0:y1, kx1:kx2]) > 0.35
    ts_any = probs[CID["digit0"]:CID["time_common"] + 1, y0:y1, kx1:kx2].sum(axis=0) > 0.35
    stop_cols = np.where((nh_any | ts_any).any(axis=0))[0]
    key_scan_end = kx1 + int(stop_cols[0]) if len(stop_cols) else kx2

    fifths = active_fifths
    key_right = clef_right
    if key_scan_end > kx1 + 3:
        sh_mask = (probs[CID["sharp"], y0:y1, kx1:key_scan_end] > 0.32).astype(np.uint8)
        fl_mask = (probs[CID["flat"], y0:y1, kx1:key_scan_end] > 0.32).astype(np.uint8)
        n_sh, _, st_sh, _ = cv2.connectedComponentsWithStats(sh_mask)
        n_fl, _, st_fl, _ = cv2.connectedComponentsWithStats(fl_mask)
        sh_cnt = sum(1 for k in range(1, n_sh) if st_sh[k, cv2.CC_STAT_AREA] >= 12)
        fl_cnt = sum(1 for k in range(1, n_fl) if st_fl[k, cv2.CC_STAT_AREA] >= 12)
        if sh_cnt > 0 or fl_cnt > 0:
            fifths = min(7, sh_cnt) if sh_cnt >= fl_cnt else -min(7, fl_cnt)
            xs_k = np.where((sh_mask | fl_mask).any(axis=0))[0]
            if len(xs_k):
                key_right = kx1 + int(xs_k[-1])
                header_end = max(header_end, key_right)
        elif is_first_sys:
            fifths = 0

    # 3. Time signature (digits 0..9 + time_common in [key_right .. key_right + 4.5*d])
    beats, bt = active_beats, active_bt
    ts_detected = False
    if is_first_sys:
        tx1 = key_right + 1
        tx2 = min(x_lim, tx1 + int(d * 4.5))
        if tx2 > tx1 + 6:
            ymid = int(round(st["lines"][2]))
            ty0 = max(0, int(round(st["lines"][0] - d * 0.4)))
            ty1 = min(h, int(round(st["lines"][4] + d * 0.4)))
            # Check common time 'C'
            c_mass = probs[CID["time_common"], ty0:ty1, tx1:tx2].sum()
            # Check top digits & bottom digits
            top_scores = {dig: float(probs[CID["digit%d" % dig], ty0:ymid + 2, tx1:tx2].sum()) for dig in range(1, 10)}
            bot_scores = {dig: float(probs[CID["digit%d" % dig], ymid - 2:ty1, tx1:tx2].sum()) for dig in (2, 4, 8)}
            best_top = max(top_scores, key=top_scores.get)
            best_bot = max(bot_scores, key=bot_scores.get)

            valid_top = {2, 3, 4, 5, 6} if best_bot == 4 else ({3, 6, 9} if best_bot == 8 else {2, 3, 4})
            best_top = max(valid_top, key=lambda d_k: top_scores[d_k])

            if c_mass > 32.0 and c_mass > top_scores[best_top] * 1.3:
                # Distinguish Cut Time '₵' (2/2) from Common Time 'C' (4/4) via vertical center slash
                beats, bt = 4, 4
                try:
                    import music_mark_detectors as _mmd
                    cc_ts = _mmd.detect_common_or_cut_time(gray, st, tx1, tx2)
                    if cc_ts is not None:
                        beats, bt = cc_ts
                except Exception:
                    pass
                ts_detected = True
                xs_t = np.where((probs[CID["time_common"], ty0:ty1, tx1:tx2] > 0.25).any(axis=0))[0]
                if len(xs_t):
                    header_end = max(header_end, tx1 + int(xs_t[-1]))
            elif top_scores[best_top] >= 6.0 and bot_scores[best_bot] >= 6.0:
                beats, bt = best_top, best_bot
                ts_detected = True
                ts_m = probs[CID["digit0"]:CID["digit9"] + 1, ty0:ty1, tx1:tx2].sum(axis=0) > 0.22
                xs_t = np.where(ts_m.any(axis=0))[0]
                if len(xs_t):
                    header_end = max(header_end, tx1 + int(xs_t[-1]))

    return clef, fifths, beats, bt, ts_detected, header_end + int(d * 0.4)


def extract_peaks_from_prob(prob_crop, thresh=0.30, min_area=14, min_dist=5.5):
    """Find object centroids from probability map, splitting touching chord noteheads via distance transform."""
    mask = (prob_crop > thresh).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    pts = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, bw, bh = stats[k, 0], stats[k, 1], stats[k, 2], stats[k, 3]
        conf = float(prob_crop[labels == k].mean())
        # Split tall touching noteheads (chord seconds/thirds)
        if bh > 13 or bw > 17:
            sub = (labels[y:y + bh, x:x + bw] == k).astype(np.uint8)
            dist = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
            dil = cv2.dilate(dist, np.ones((5, 5), np.uint8))
            loc_max = (dist == dil) & (dist >= 2.2)
            my, mx = np.where(loc_max)
            sub_pts = []
            for py, px in zip(my, mx):
                cx, cy = float(x + px), float(y + py)
                if all(math.hypot(cx - ox, cy - oy) >= min_dist for ox, oy, _ in sub_pts):
                    sub_pts.append((cx, cy, conf))
            if sub_pts:
                pts.extend(sub_pts)
                continue
        pts.append((float(centroids[k][0]), float(centroids[k][1]), conf))
    return pts


def staff_step_to_pitch(clef, step_idx):
    steps = ["C", "D", "E", "F", "G", "A", "B"]
    if clef == "F":
        base = 2 * 7 + 4  # G2
    elif clef == "C3":
        base = 3 * 7 + 3  # F3
    else:
        base = 4 * 7 + 2  # E4
    tot = base + step_idx
    return steps[tot % 7], tot // 7


def decode_measure(probs, st, x1, x2, staff_num, meas_idx, next_id):
    d = st["d"]
    h, w = probs.shape[1], probs.shape[2]
    ix1 = max(0, x1 + 2)
    ix2 = min(w, x2 - 2)
    if ix2 - ix1 < 8:
        return [], "", next_id

    ny0 = max(0, int(round(st["lines"][0] - d * 2.8)))
    ny1 = min(h, int(round(st["lines"][4] + d * 2.8)))
    ay0 = max(0, int(round(st["lines"][0] - d * 4.5)))
    ay1 = min(h, int(round(st["lines"][4] + d * 4.5)))

    # 1. Noteheads from U-Net probability maps (lower threshold 0.24 for high recall)
    raw_nh = []
    for cls_name, kind in [("nh_filled", "filled"), ("nh_half", "half"), ("nh_whole", "whole")]:
        pts = extract_peaks_from_prob(probs[CID[cls_name], ny0:ny1, ix1:ix2], thresh=0.24, min_area=11, min_dist=5.5)
        for cx, cy, conf in pts:
            raw_nh.append({"cx": ix1 + cx, "cy": ny0 + cy, "kind": kind, "conf": conf})

    # Deduplicate overlapping detections across filled/half/whole
    raw_nh.sort(key=lambda r: -r["conf"])
    noteheads = []
    for cand in raw_nh:
        if all(math.hypot(cand["cx"] - ex["cx"], cand["cy"] - ex["cy"]) >= 6.0 for ex in noteheads):
            noteheads.append(cand)

    # 2. Stems from U-Net
    stem_mask = (probs[CID["stem"], ay0:ay1, ix1:ix2] > 0.28).astype(np.uint8)
    n_st, _, st_stats, _ = cv2.connectedComponentsWithStats(stem_mask)
    stems = []
    for k in range(1, n_st):
        sw, sh = st_stats[k, 2], st_stats[k, 3]
        if sh >= 14 and sw <= 8:
            stems.append({
                "x": ix1 + st_stats[k, 0] + sw * 0.5,
                "y0": ay0 + st_stats[k, 1],
                "y1": ay0 + st_stats[k, 1] + sh,
                "beams": 0,
                "flag": 0,
                "bg": 0,
            })

    # Attach noteheads to nearest stem & inspect free end for beams/flags
    beam_p = probs[CID["beam"]]
    f8_p = probs[CID["flag8"]]
    f16_p = probs[CID["flag16"]]
    f32_p = probs[CID["flag32"]]

    for nh in noteheads:
        best_sm, best_dist = None, 1e9
        for sm in stems:
            if abs(sm["x"] - nh["cx"]) <= d * 0.95 and (sm["y0"] - d) <= nh["cy"] <= (sm["y1"] + d):
                dist = min(abs(nh["cy"] - sm["y0"]), abs(nh["cy"] - sm["y1"]))
                if dist <= d * 1.4 and dist < best_dist:
                    best_dist = dist
                    best_sm = sm
        nh["stem"] = best_sm

    # Count beams / flags on free end of each stem
    for sm in stems:
        attached = [nh for nh in noteheads if nh["stem"] is sm]
        head_top = any(abs(nh["cy"] - sm["y0"]) < abs(nh["cy"] - sm["y1"]) for nh in attached)
        head_bot = any(abs(nh["cy"] - sm["y1"]) <= abs(nh["cy"] - sm["y0"]) for nh in attached)
        slen = max(10, sm["y1"] - sm["y0"])
        fzh = max(6, int(slen * 0.40))
        if head_top and not head_bot:
            fy0, fy1 = max(0, int(sm["y1"] - fzh)), min(h, int(sm["y1"] + 3))
        else:
            fy0, fy1 = max(0, int(sm["y0"] - 3)), min(h, int(sm["y0"] + fzh))

        # Count vertical runs of beam probability along left & right of stem free end
        max_runs = 0
        for dx in (-5, -3, 3, 5):
            cx = int(round(sm["x"] + dx))
            if 0 <= cx < w:
                col = beam_p[fy0:fy1, cx] > 0.30
                runs, in_r = 0, False
                for v in col:
                    if v and not in_r:
                        runs += 1
                        in_r = True
                    elif not v:
                        in_r = False
                if runs > max_runs:
                    max_runs = runs
        sm["beams"] = min(3, max_runs)
        if sm["beams"] == 0:
            fx0 = max(0, int(round(sm["x"] - 2)))
            fx1 = min(w, int(round(sm["x"] + 12)))
            if f32_p[fy0:fy1, fx0:fx1].sum() > 8.0:
                sm["flag"] = 3
            elif f16_p[fy0:fy1, fx0:fx1].sum() > 8.0:
                sm["flag"] = 2
            elif f8_p[fy0:fy1, fx0:fx1].sum() > 8.0:
                sm["flag"] = 1

    # Group stems connected by continuous beam ink
    stems.sort(key=lambda s: s["x"])
    bg_seq = (meas_idx + 1) * 1000 + staff_num * 100
    for i in range(len(stems) - 1):
        a, b = stems[i], stems[i + 1]
        if a["beams"] > 0 and b["beams"] > 0 and 6 <= (b["x"] - a["x"]) <= d * 6.0:
            bx0, bx1 = int(round(a["x"])) + 1, int(round(b["x"])) - 1
            by0 = max(0, min(int(a["y0"]), int(b["y0"])) - 4)
            by1 = min(h, max(int(a["y1"]), int(b["y1"])) + 4)
            if bx1 > bx0 and beam_p[by0:by1, bx0:bx1].max(axis=0).mean() > 0.25:
                if a["bg"] == 0:
                    bg_seq += 1
                    a["bg"] = bg_seq
                b["bg"] = a["bg"]

    # 3. Assign duration, dot, accidental, pitch, articulations, dynamics to each notehead
    dot_p = probs[CID["dot"]]
    sh_p, fl_p, nat_p = probs[CID["sharp"]], probs[CID["flat"]], probs[CID["natural"]]

    events = []
    noteheads.sort(key=lambda r: r["cx"])
    for idx_n, nh in enumerate(noteheads):
        cx, cy = nh["cx"], nh["cy"]
        sm = nh["stem"]
        if nh["kind"] == "whole" or (nh["kind"] == "half" and sm is None):
            ntype, dur = "whole", 4.0
        elif nh["kind"] == "half":
            ntype, dur = "half", 2.0
        else:
            b_lvl = max(sm["beams"], sm["flag"]) if sm is not None else 0
            if b_lvl == 0:
                ntype, dur = "quarter", 1.0
            elif b_lvl == 1:
                ntype, dur = "eighth", 0.5
            elif b_lvl == 2:
                ntype, dur = "16th", 0.25
            else:
                ntype, dur = "32nd", 0.125

        # Dot right of notehead
        dx0, dx1 = min(w, int(round(cx + 4))), min(w, int(round(cx + 16)))
        dy0, dy1 = max(0, int(round(cy - 7))), min(h, int(round(cy + 7)))
        dot_mass = float(dot_p[dy0:dy1, dx0:dx1].sum()) if dx1 > dx0 and dy1 > dy0 else 0.0
        dots = 1 if dot_mass >= 3.5 else 0
        if dots:
            dur *= 1.5

        # Accidental left of notehead
        ax0, ax1 = max(0, int(round(cx - 22))), max(0, int(round(cx - 4)))
        ay_0, ay_1 = max(0, int(round(cy - 10))), min(h, int(round(cy + 10)))
        alter = 99
        if ax1 > ax0 and ay_1 > ay_0:
            s_m = float(sh_p[ay_0:ay_1, ax0:ax1].sum())
            f_m = float(fl_p[ay_0:ay_1, ax0:ax1].sum())
            n_m = float(nat_p[ay_0:ay_1, ax0:ax1].sum())
            best_m = max(s_m, f_m, n_m)
            if best_m >= 10.0:
                alter = 1 if s_m == best_m else (-1 if f_m == best_m else 0)

        # Articulations / bowings / trills vertically aligned with notehead
        arts = []
        art_x0, art_x1 = max(0, int(round(cx - 8))), min(w, int(round(cx + 8)))
        for cls_name, art_tag in ART_CLASSES:
            if probs[CID[cls_name], ay0:ay1, art_x0:art_x1].sum() >= 4.5:
                if art_tag not in arts:
                    arts.append(art_tag)

        # Dynamics aligned with notehead
        dyn_val = ""
        best_dyn_m = 8.0
        for cls_name, dyn_tag in DYN_CLASSES:
            m_val = float(probs[CID[cls_name], ay0:ay1, max(0, int(round(cx - 14))):min(w, int(round(cx + 14)))].sum())
            if m_val > best_dyn_m:
                best_dyn_m = m_val
                dyn_val = dyn_tag

        staff_step = int(round((st["lines"][4] - cy) / (d * 0.5)))
        step, octave = staff_step_to_pitch(st["clef"], staff_step)

        is_chord = bool(idx_n > 0 and abs(cx - noteheads[idx_n - 1]["cx"]) <= d * 0.85 and
                        abs(dur - events[-1]["DurationBeats"]) < 0.05)

        ev = {
            "Id": next_id,
            "Staff": staff_num,
            "Voice": "1" if staff_num == 1 else "5",
            "StartBeat": float(cx),  # temp X for sorting & slur anchoring
            "DurationBeats": dur,
            "IsRest": False,
            "IsMeasureRest": False,
            "IsChord": is_chord,
            "IsGrace": False,
            "Step": step,
            "Alter": alter,
            "Octave": octave,
            "Midi": -1,
            "NoteType": ntype,
            "Dots": dots,
            "TupletActual": 0,
            "TupletNormal": 0,
            "TupletAction": "",
            "BeamGroupId": sm["bg"] if sm is not None else 0,
            "TieStart": False,
            "TieStop": False,
            "SlurStart": False,
            "SlurStop": False,
            "Articulations": ",".join(arts),
            "Lyric": "",
            "Dynamic": dyn_val,
            "ExpressionText": "",
            "_dot_mass": dot_mass,
            "_conf": nh["conf"],
        }
        next_id += 1
        events.append(ev)

    # 4. Rests from U-Net
    rest_defs = [
        ("rest_whole", "whole", 4.0, True),
        ("rest_half", "half", 2.0, False),
        ("rest_quarter", "quarter", 1.0, False),
        ("rest_8", "eighth", 0.5, False),
        ("rest_16", "16th", 0.25, False),
        ("rest_32", "32nd", 0.125, False),
    ]
    ry0, ry1 = max(0, int(round(st["lines"][0] - d * 0.5))), min(h, int(round(st["lines"][4] + d * 0.5)))
    for cls_name, ntype, dur, is_mr in rest_defs:
        pts = extract_peaks_from_prob(probs[CID[cls_name], ry0:ry1, ix1:ix2], thresh=0.35, min_area=12, min_dist=8.0)
        for cx, cy, conf in pts:
            gx = ix1 + cx
            if all(abs(gx - e["StartBeat"]) > d * 0.85 for e in events):
                events.append({
                    "Id": next_id, "Staff": staff_num, "Voice": "1" if staff_num == 1 else "5",
                    "StartBeat": float(gx), "DurationBeats": dur, "IsRest": True, "IsMeasureRest": is_mr,
                    "IsChord": False, "IsGrace": False, "Step": "", "Alter": 0, "Octave": 0, "Midi": -1,
                    "NoteType": ntype, "Dots": 0, "TupletActual": 0, "TupletNormal": 0, "TupletAction": "",
                    "BeamGroupId": 0, "TieStart": False, "TieStop": False, "SlurStart": False, "SlurStop": False,
                    "Articulations": "", "Lyric": "", "Dynamic": "", "ExpressionText": "",
                    "_dot_mass": 0.0, "_conf": conf,
                })
                next_id += 1

    # 5. Hairpin (< cresc / > dim) in measure
    hairpin = ""
    hp_mask = (probs[CID["hairpin"], ay0:ay1, ix1:ix2] > 0.28).astype(np.uint8)
    n_hp, _, hp_st, _ = cv2.connectedComponentsWithStats(hp_mask)
    for k in range(1, n_hp):
        hx, hy, hw, hh = hp_st[k, 0], hp_st[k, 1], hp_st[k, 2], hp_st[k, 3]
        if hw >= 20 and hh >= 4:
            sub = hp_mask[hy:hy + hh, hx:hx + hw]
            q = max(2, hw // 4)
            ly = np.where(sub[:, :q].any(axis=1))[0]
            ry = np.where(sub[:, -q:].any(axis=1))[0]
            l_span = (ly[-1] - ly[0]) if len(ly) else 0
            r_span = (ry[-1] - ry[0]) if len(ry) else 0
            if r_span > l_span + 1:
                hairpin = "cresc"
            elif l_span > r_span + 1:
                hairpin = "dim"
            break

    events.sort(key=lambda e: e["StartBeat"])
    return events, hairpin, next_id


def attach_slurs(probs, st, sys_measures, staff_num):
    d = st["d"]
    h, w = probs.shape[1], probs.shape[2]
    y0 = max(0, int(round(st["lines"][0] - d * 4.5)))
    y1 = min(h, int(round(st["lines"][4] + d * 4.5)))
    slur_mask = (probs[CID["slur_tie"], y0:y1, st["left_x"]:st["right_x"]] > 0.28).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(slur_mask)

    all_notes = []
    for m in sys_measures:
        for e in m["Events"]:
            if e["Staff"] == staff_num and not e["IsRest"] and not e["IsChord"]:
                all_notes.append(e)
    if len(all_notes) < 2:
        return

    for k in range(1, n):
        sx, sy, sw, sh = stats[k, 0], stats[k, 1], stats[k, 2], stats[k, 3]
        if sw < 16 or stats[k, cv2.CC_STAT_AREA] < 16:
            continue
        gx1 = st["left_x"] + sx
        gx2 = gx1 + sw
        n_start = min(all_notes, key=lambda e: abs(e["StartBeat"] - gx1))
        n_end = min(all_notes, key=lambda e: abs(e["StartBeat"] - gx2))
        if n_start is not n_end and abs(n_start["StartBeat"] - gx1) <= d * 2.2 and abs(n_end["StartBeat"] - gx2) <= d * 2.2:
            n_start["SlurStart"] = True
            n_end["SlurStop"] = True


def apply_music_theory(score, ts_confident):
    """Propagate accidentals, infer meter if uncertain, and strictly reconcile measure beat sums."""
    for part in score["Parts"]:
        measures = part["Measures"]
        if not measures:
            continue

        # Cross-check meter against median measure duration sum (fixes missed 3/4, 2/4, 6/8!)
        sums = []
        for m in measures:
            s = sum(e["DurationBeats"] for e in m["Events"] if e["Staff"] == 1 and not e["IsChord"])
            if 1.4 <= s <= 4.6:
                sums.append(round(s * 2) / 2.0)
        if sums:
            med = sorted(sums)[len(sums) // 2]
            cur_target = measures[0]["Beats"] * (4.0 / max(1, measures[0]["BeatType"]))
            if (not ts_confident) or abs(cur_target - med) >= 0.9:
                if abs(med - 3.0) < 0.15:
                    for m in measures:
                        m["Beats"], m["BeatType"] = 3, 4
                elif abs(med - 2.0) < 0.15:
                    for m in measures:
                        m["Beats"], m["BeatType"] = 2, 4
                elif abs(med - 4.0) < 0.15:
                    for m in measures:
                        m["Beats"], m["BeatType"] = 4, 4

        active_fifths = measures[0]["KeyFifths"]
        for m in measures:
            if m["HasKeyChange"]:
                active_fifths = m["KeyFifths"]
            else:
                m["KeyFifths"] = active_fifths

            # Key accidental table
            key_tbl = [0] * 7
            if active_fifths > 0:
                for i in range(min(7, active_fifths)):
                    key_tbl[STEP_TO_LETTER[SHARP_ORDER[i]]] = 1
            elif active_fifths < 0:
                for i in range(min(7, -active_fifths)):
                    key_tbl[STEP_TO_LETTER[FLAT_ORDER[i]]] = -1

            local_acc = {}
            for e in m["Events"]:
                if e["IsRest"] or not e["Step"]:
                    continue
                k = (e["Staff"], e["Step"], e["Octave"])
                if e["Alter"] != 99:
                    local_acc[k] = e["Alter"]
                else:
                    e["Alter"] = local_acc.get(k, key_tbl[STEP_TO_LETTER[e["Step"]]])
                e["Midi"] = (e["Octave"] + 1) * 12 + STEP_TO_SEMI[e["Step"]] + e["Alter"]

            # Reconcile measure beats per staff
            target = m["Beats"] * (4.0 / max(1, m["BeatType"]))
            staves_present = sorted(set(e["Staff"] for e in m["Events"])) or [1]
            for st_num in staves_present:
                line = [e for e in m["Events"] if e["Staff"] == st_num and not e["IsChord"]]
                if not line:
                    continue
                # Enforce music theory: a note cannot exceed the measure's total beats (e.g. no 4-beat whole note in 3/4 or 2/4!)
                for e in line:
                    if not e["IsRest"] and e["NoteType"] == "whole" and target < 3.9:
                        e["NoteType"] = "half"
                        if len(line) == 1 and abs(target - 3.0) < 0.05:
                            e["Dots"] = 1
                            e["DurationBeats"] = 3.0
                        else:
                            e["Dots"] = 0
                            e["DurationBeats"] = 2.0

                total = sum(e["DurationBeats"] for e in line)

                # Single hollow half note filling a 3/4 bar -> dotted half (3 beats)!
                if len(line) == 1 and not line[0]["IsRest"] and line[0]["NoteType"] == "half" and abs(target - 3.0) < 0.05:
                    line[0]["Dots"] = 1
                    line[0]["DurationBeats"] = 3.0
                    total = 3.0

                # Borderline dot correction if measure is short by 0.5 or 1.0 beat
                diff = target - total
                if abs(diff - 1.0) < 0.05:
                    cands = [e for e in line if not e["IsRest"] and e["NoteType"] == "half" and e["Dots"] == 0]
                    if cands:
                        best = max(cands, key=lambda x: x.get("_dot_mass", 0.0))
                        best["Dots"] = 1
                        best["DurationBeats"] = 3.0
                elif abs(diff - 0.5) < 0.05:
                    cands = [e for e in line if not e["IsRest"] and e["NoteType"] == "quarter" and e["Dots"] == 0]
                    if cands:
                        best = max(cands, key=lambda x: x.get("_dot_mass", 0.0))
                        if best.get("_dot_mass", 0.0) >= 1.2:
                            best["Dots"] = 1
                            best["DurationBeats"] = 1.5

                # Assign clean StartBeat sequentially & sync chords
                cur = 0.0
                for e in line:
                    e["StartBeat"] = cur
                    idx_m = m["Events"].index(e)
                    for c_idx in range(idx_m + 1, len(m["Events"])):
                        if not m["Events"][c_idx]["IsChord"]:
                            break
                        m["Events"][c_idx]["StartBeat"] = cur
                        m["Events"][c_idx]["DurationBeats"] = e["DurationBeats"]
                        m["Events"][c_idx]["NoteType"] = e["NoteType"]
                        m["Events"][c_idx]["Dots"] = e["Dots"]
                    cur += e["DurationBeats"]

            # Strip internal helper keys before JSON export
            for e in m["Events"]:
                e.pop("_dot_mass", None)
                e.pop("_conf", None)

        # Tie vs Slur across adjacent notes of identical pitch
        for st_num in range(1, part["StavesCount"] + 1):
            seq = [e for m in measures for e in m["Events"] if e["Staff"] == st_num and not e["IsRest"] and not e["IsChord"]]
            for i in range(len(seq) - 1):
                if seq[i]["SlurStart"] and seq[i + 1]["SlurStop"] and seq[i]["Midi"] == seq[i + 1]["Midi"] >= 0:
                    seq[i]["SlurStart"] = False
                    seq[i + 1]["SlurStop"] = False
                    seq[i]["TieStart"] = True
                    seq[i + 1]["TieStop"] = True


def recognize_to_score(input_path):
    model = TinyUNet(NCLS)
    ckpt = os.path.join(HERE, "omr_unet.pt")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    grays = load_pages_clean_gray(input_path)
    title = os.path.splitext(os.path.basename(input_path))[0]
    score = {
        "Title": title, "Subtitle": "", "Composer": "", "Instrument": "",
        "TempoText": "", "TempoBpm": 0.0, "Software": "NeuralOMR U-Net v3.0",
        "Parts": [],
    }
    part = {"Id": "P1", "Name": "Part 1", "StavesCount": 1, "Measures": []}

    g_meas = 0
    next_id = 1
    active_fifths, active_beats, active_bt = 0, 4, 4
    any_ts_confident = False

    for p_idx, gray in enumerate(grays):
        print(f"NeuralOMR: processing page {p_idx + 1}/{len(grays)}...", flush=True)
        raw_staves, d_est = detect_staves_raw(gray)
        if not raw_staves:
            continue
        d_raw = float(np.median([s["d"] for s in raw_staves]))
        resized, probs, sc_factor = run_unet_tiled(gray, model, d_raw)
        staves = []
        for rs in raw_staves:
            staves.append({
                "lines": [ly * sc_factor for ly in rs["lines"]],
                "d": rs["d"] * sc_factor,
                "left_x": int(round(rs["left_x"] * sc_factor)),
                "right_x": int(round(rs["right_x"] * sc_factor)),
            })
        systems = group_into_systems(resized, staves)
        for sys_staves in systems:
            if len(sys_staves) > part["StavesCount"]:
                part["StavesCount"] = len(sys_staves)

        for s_idx, sys_staves in enumerate(systems):
            for st in sys_staves:
                st["bars"] = detect_barlines(resized, probs, st)
            bounds = align_system_bounds(sys_staves)
            if not bounds:
                continue

            for k, st in enumerate(sys_staves):
                clef, fifths, beats, bt, ts_ok, hdr_end = detect_header(
                    probs, st, bounds[0][1], (s_idx == 0), k, len(sys_staves),
                    active_fifths, active_beats, active_bt)
                st["clef"] = clef
                st["fifths"] = fifths
                st["beats"] = beats
                st["bt"] = bt
                if ts_ok:
                    any_ts_confident = True
                if bounds[0][0] < hdr_end < bounds[0][1] - st["d"]:
                    st["left_x"] = hdr_end

            sys_measures = []
            for m_i, (bx1, bx2) in enumerate(bounds):
                top = sys_staves[0]
                mm = {
                    "Index": g_meas,
                    "Number": str(g_meas + 1),
                    "NewSystem": (m_i == 0 and s_idx > 0),
                    "NewPage": (m_i == 0 and s_idx == 0 and p_idx > 0),
                    "HasKeyChange": (g_meas == 0) or (top["fifths"] != active_fifths),
                    "KeyFifths": top["fifths"],
                    "KeyMode": "major",
                    "HasTimeChange": (g_meas == 0) or (top["beats"] != active_beats or top["bt"] != active_bt),
                    "Beats": top["beats"],
                    "BeatType": top["bt"],
                    "Divisions": 1,
                    "TempoBpm": 0.0,
                    "TempoText": "",
                    "RehearsalMark": "",
                    "Volta": "",
                    "Clef": top["clef"],
                    "Hairpin": "",
                    "LeftBarline": "",
                    "RightBarline": "",
                    "Events": [],
                }
                g_meas += 1
                active_fifths, active_beats, active_bt = top["fifths"], top["beats"], top["bt"]

                for b in top["bars"]:
                    if abs(b["cx"] - bx1) <= top["d"] * 1.5 and b["kind"] == "repeat-start":
                        mm["LeftBarline"] = "repeat-start"
                    if abs(b["cx"] - bx2) <= top["d"] * 1.5 and b["kind"] != "normal":
                        mm["RightBarline"] = b["kind"]
                sys_measures.append(mm)

            for k, st in enumerate(sys_staves):
                for m_i, (bx1, bx2) in enumerate(bounds):
                    sx1 = max(bx1, st["left_x"]) if m_i == 0 else bx1
                    evs, hp, next_id = decode_measure(probs, st, sx1, bx2, k + 1, sys_measures[m_i]["Index"], next_id)
                    sys_measures[m_i]["Events"].extend(evs)
                    if hp and not sys_measures[m_i]["Hairpin"]:
                        sys_measures[m_i]["Hairpin"] = hp
                attach_slurs(probs, st, sys_measures, k + 1)

            part["Measures"].extend(sys_measures)

    score["Parts"].append(part)
    apply_music_theory(score, any_ts_confident)
    return score


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: neural_omr.py <input_pdf_or_img> <output_score_json>")
        sys.exit(1)
    sc = recognize_to_score(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(sc, f, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, np.bool_) else int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o))
    print("NeuralOMR done: measures =", len(sc["Parts"][0]["Measures"]) if sc["Parts"] else 0)
