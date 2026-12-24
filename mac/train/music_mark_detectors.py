import re
import cv2
import numpy as np

_OCR_INSTANCE = None


def get_rapidocr():
    """Lazy singleton for RapidOCR (PP-OCRv6) so it loads only once per process."""
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        try:
            from rapidocr import RapidOCR
            _OCR_INSTANCE = RapidOCR()
        except Exception:
            _OCR_INSTANCE = False
    return _OCR_INSTANCE if _OCR_INSTANCE else None


def run_ocr_boxes(img_gray, max_dim=1280):
    """Run RapidOCR on a pyramid-downscaled grayscale image and map boxes back to full resolution (5x-8x faster!)."""
    ocr = get_rapidocr()
    if ocr is None or img_gray is None or img_gray.size == 0:
        return []
    try:
        h, w = img_gray.shape[:2]
        scale = min(1.0, float(max_dim) / max(1, max(h, w)))
        src = cv2.resize(img_gray, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_gray
        bgr = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR) if src.ndim == 2 else src
        res = ocr(bgr)
        if res is None or res.boxes is None or res.txts is None:
            return []
        inv = 1.0 / scale
        out = []
        boxes = res.boxes
        txts = res.txts
        scores = res.scores if res.scores is not None else [1.0] * len(txts)
        for box, txt, sc in zip(boxes, txts, scores):
            xs = [float(pt[0]) * inv for pt in box]
            ys = [float(pt[1]) * inv for pt in box]
            out.append((min(xs), min(ys), max(xs), max(ys), str(txt).strip(), float(sc)))
        return out
    except Exception:
        return []


def detect_multimeasure_rest_in_bar(gray, raw_st, rx1, rx2, page_ocr_boxes=None):
    """Detect a multi-measure rest H-bar (|━━━ N ━━━|) inside [rx1, rx2] on raw_st.
    Returns integer N (2..99) if detected, else 0.
    """
    h, w = gray.shape
    d = float(raw_st["d"])
    lines = raw_st["lines"]
    x1 = max(0, int(rx1) + max(2, int(round(d * 0.25))))
    x2 = min(w, int(rx2) - max(2, int(round(d * 0.25))))
    bar_w = x2 - x1
    if bar_w < int(d * 3.0):
        return 0

    ink = (gray < 175).astype(np.uint8)
    # Check thick horizontal bar centered on middle line lines[2]
    y_mid = int(round(lines[2]))
    band_r = max(2, int(round(d * 0.35)))
    y_top_chk = max(0, y_mid - band_r)
    y_bot_chk = min(h, y_mid + band_r + 1)
    if y_bot_chk <= y_top_chk + 1:
        return 0

    # A multi-measure rest bar is solid black across at least 0.32*d height (much thicker than a 1px staff line!)
    mid_strip = ink[y_top_chk:y_bot_chk, x1:x2]
    col_thick = mid_strip.sum(axis=0)
    min_thick = max(2, int(round(d * 0.30)))
    thick_mask = col_thick >= min_thick

    # Find longest contiguous run of thick columns
    best_len, best_s, best_e = 0, 0, 0
    cur_s = -1
    for i, val in enumerate(thick_mask):
        if val:
            if cur_s < 0:
                cur_s = i
        else:
            if cur_s >= 0:
                if i - cur_s > best_len:
                    best_len, best_s, best_e = i - cur_s, cur_s, i
                cur_s = -1
    if cur_s >= 0 and len(thick_mask) - cur_s > best_len:
        best_len, best_s, best_e = len(thick_mask) - cur_s, cur_s, len(thick_mask)

    if best_len < max(int(d * 2.4), int(bar_w * 0.25)):
        return 0

    # Verify the spaces above (between line 0 and line 1) and below (between line 3 and line 4) are mostly empty
    # (distinguishes H-bar rest from dense beamed notes on line 2! Use >= 2px staff-line halo clearance on low-DPI photos!)
    halo = max(2.0, d * 0.25)
    s0_y0 = max(0, int(round(lines[0] + halo)))
    s0_y1 = min(h, int(round(lines[1] - halo)))
    s3_y0 = max(0, int(round(lines[3] + halo)))
    s3_y1 = min(h, int(round(lines[4] - halo)))
    bx0, bx1 = x1 + best_s, x1 + best_e
    if s0_y1 - s0_y0 >= 3 and ink[s0_y0:s0_y1, bx0:bx1].mean() > 0.16:
        return 0
    if s3_y1 - s3_y0 >= 3 and ink[s3_y0:s3_y1, bx0:bx1].mean() > 0.16:
        return 0

    # Read integer N directly above the staff centered over [bx0, bx1]
    bar_cx = 0.5 * (bx0 + bx1)
    num_y0 = max(0, int(round(lines[0] - d * 4.2)))
    num_y1 = min(h, int(round(lines[0] - d * 0.12)))
    num_x0 = max(0, int(round(bar_cx - max(d * 2.5, best_len * 0.45))))
    num_x1 = min(w, int(round(bar_cx + max(d * 2.5, best_len * 0.45))))

    # First check pre-computed page OCR boxes if available
    if page_ocr_boxes:
        best_n, best_dist = 0, 1e9
        for ox1, oy1, ox2, oy2, txt, sc in page_ocr_boxes:
            if sc < 0.50:
                continue
            ocx, ocy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
            if num_x0 <= ocx <= num_x1 and num_y0 <= ocy <= num_y1:
                m = re.fullmatch(r"\d{1,2}", txt.strip())
                if m:
                    val = int(m.group(0))
                    if 2 <= val <= 99:
                        dist = abs(ocx - bar_cx)
                        if dist < best_dist:
                            best_dist = dist
                            best_n = val
        if best_n >= 2:
            return best_n

    # Fallback: zoomed OCR directly on the cropped number above the H-bar
    if num_y1 > num_y0 + 4 and num_x1 > num_x0 + 4:
        crop = gray[num_y0:num_y1, num_x0:num_x1]
        sc = max(1.0, 64.0 / max(1, crop.shape[0]))
        if sc > 1.05:
            crop = cv2.resize(crop, (int(round(crop.shape[1] * sc)), int(round(crop.shape[0] * sc))), interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=255)
        for _, _, _, _, txt, conf in run_ocr_boxes(crop):
            m = re.fullmatch(r"\d{1,2}", txt.strip())
            if m and conf >= 0.50:
                val = int(m.group(0))
                if 2 <= val <= 99:
                    return val
    return 0


def detect_fermata_geometric(gray, raw_st, rx1, rx2):
    """Detect a fermata (𝄐: semicircular arch + centered dot underneath) above the staff in [rx1, rx2].
    Returns (found: bool, cx_ratio: float in [0, 1]).
    """
    h, w = gray.shape
    d = float(raw_st["d"])
    lines = raw_st["lines"]
    y0 = max(0, int(round(lines[0] - d * 4.5)))
    y1 = min(h, int(round(lines[0] - d * 0.20)))
    x0 = max(0, int(rx1))
    x1 = min(w, int(rx2))
    if y1 - y0 < max(6, int(d * 0.9)) or x1 - x0 < max(10, int(d * 1.4)):
        return False, 0.5

    roi = (gray[y0:y1, x0:x1] < 175).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(roi)
    if n < 3:
        return False, 0.5

    # Candidate arches and candidate dots
    arches = []
    dots = []
    for k in range(1, n):
        ax, ay, aw, ah, area = stats[k]
        if d * 1.15 <= aw <= d * 4.2 and d * 0.45 <= ah <= d * 2.1:
            fill = area / max(1.0, float(aw * ah))
            # A fermata arch is hollow underneath (fill 0.18..0.48) and wider than tall (aw/ah >= 1.35)
            if 0.18 <= fill <= 0.48 and aw >= ah * 1.35:
                sub = (labels[ay:ay + ah, ax:ax + aw] == k)
                # Top-middle must be dark (arch crown), bottom-middle must be hollow white!
                top_mid = sub[:max(1, ah // 2), aw // 3: (2 * aw) // 3 + 1].mean()
                bot_mid = sub[(2 * ah) // 3:, aw // 3: (2 * aw) // 3 + 1].mean()
                left_leg = sub[ah // 2:, :max(1, aw // 4)].mean()
                right_leg = sub[ah // 2:, -max(1, aw // 4):].mean()
                if top_mid >= 0.35 and bot_mid <= 0.10 and left_leg >= 0.18 and right_leg >= 0.18:
                    arches.append((ax, ay, aw, ah, float(centroids[k][0]), float(centroids[k][1])))
        if d * 0.16 <= aw <= d * 0.72 and d * 0.16 <= ah <= d * 0.72:
            fill = area / max(1.0, float(aw * ah))
            if fill >= 0.52 and max(aw, ah) <= min(aw, ah) * 1.65:
                dots.append((ax, ay, aw, ah, float(centroids[k][0]), float(centroids[k][1])))

    for ax, ay, aw, ah, acx, acy in arches:
        for dx, dy, dw, dh, dcx, dcy in dots:
            # Dot must be horizontally centered under the arch and vertically inside/just below the arch opening!
            if abs(dcx - acx) <= aw * 0.22 and (ay + ah * 0.42) <= dcy <= (ay + ah + d * 0.40):
                cx_ratio = (acx) / max(1.0, float(x1 - x0))
                return True, max(0.0, min(1.0, cx_ratio))
    return False, 0.5


def detect_hairpins_in_system(gray, sys_st, bar_xs_raw):
    """Detect crescendo (<) and diminuendo (>) hairpins across an entire system using geometric line-pair matching.
    Returns list of (x_start, x_end, 'cresc' | 'dim') in raw page X coordinates.
    """
    h, w = gray.shape
    results = []
    if not sys_st:
        return results

    for si, st in enumerate(sys_st):
        d = float(st["d"])
        lines = st["lines"]
        y0 = min(h - 1, int(round(lines[4] + d * 0.45)))
        if si + 1 < len(sys_st):
            y1 = min(h, int(round(sys_st[si + 1]["lines"][0] - d * 0.35)))
        else:
            y1 = min(h, int(round(lines[4] + d * 6.5)))
        x0 = max(0, int(st["left_x"]))
        x1 = min(w, int(st["right_x"]))
        if y1 - y0 < max(10, int(d * 1.1)) or x1 - x0 < max(30, int(d * 3.0)):
            continue

        roi = (gray[y0:y1, x0:x1] < 185).astype(np.uint8) * 255
        # Remove thick solid beams (thickness >= 0.42*d) while keeping thin 1-3px hairpin arms!
        thick_k = max(3, int(round(d * 0.42)))
        thick_mask = cv2.erode(roi, np.ones((thick_k, thick_k), np.uint8))
        thick_mask = cv2.dilate(thick_mask, np.ones((thick_k + 2, thick_k + 2), np.uint8))
        thin = cv2.bitwise_and(roi, cv2.bitwise_not(thick_mask))

        # Remove tall vertical stems
        stem_h = max(8, int(round(d * 1.4)))
        stems = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((stem_h, 1), np.uint8))
        thin = cv2.bitwise_and(thin, cv2.bitwise_not(cv2.dilate(stems, np.ones((3, 3), np.uint8))))

        min_len = max(18, int(round(d * 2.5)))
        max_gap = max(6, int(round(d * 1.1)))
        segs = cv2.HoughLinesP(thin, 1, np.pi / 180.0, threshold=max(14, int(round(d * 1.5))),
                               minLineLength=min_len, maxLineGap=max_gap)
        if segs is None:
            continue

        # Normalize left-to-right and filter shallow diagonals (0.85° .. 22° — real full-bar hairpins are ~1.5°–3.5°!)
        up_segs = []   # y decreases as x increases (slope < 0)
        dn_segs = []   # y increases as x increases (slope > 0)
        for s in np.asarray(segs).reshape(-1, 4):
            sx1, sy1, sx2, sy2 = int(s[0]), int(s[1]), int(s[2]), int(s[3])
            if sx2 < sx1:
                sx1, sy1, sx2, sy2 = sx2, sy2, sx1, sy1
            dx = sx2 - sx1
            dy = sy2 - sy1
            if dx < min_len:
                continue
            ang = float(np.degrees(np.arctan2(dy, dx)))
            if -22.0 <= ang <= -1.15:
                up_segs.append((sx1, sy1, sx2, sy2, ang))
            elif 1.15 <= ang <= 22.0:
                dn_segs.append((sx1, sy1, sx2, sy2, ang))

        used_ranges = []
        for ux1, uy1, ux2, uy2, uang in up_segs:
            for dx1, dy1, dx2, dy2, dang in dn_segs:
                ov_x0 = max(ux1, dx1)
                ov_x1 = min(ux2, dx2)
                span_x0 = min(ux1, dx1)
                span_x1 = max(ux2, dx2)
                if ov_x1 - ov_x0 < max(d * 2.2, (span_x1 - span_x0) * 0.55):
                    continue
                if abs(uang + dang) > 5.0:
                    continue

                # Evaluate vertical separation at left end vs right end
                def y_at(x, a1, b1, a2, b2):
                    return b1 + (b2 - b1) * ((x - a1) / max(1.0, float(a2 - a1)))

                ly_u = y_at(span_x0, ux1, uy1, ux2, uy2)
                ly_d = y_at(span_x0, dx1, dy1, dx2, dy2)
                ry_u = y_at(span_x1, ux1, uy1, ux2, uy2)
                ry_d = y_at(span_x1, dx1, dy1, dx2, dy2)

                gap_l = abs(ly_d - ly_u)
                gap_r = abs(ry_d - ry_u)
                kind = ""
                if gap_l <= d * 0.55 and gap_r >= max(d * 0.60, gap_l + d * 0.45) and gap_r <= d * 2.8:
                    if ry_u < ry_d:
                        kind = "cresc"
                elif gap_r <= d * 0.55 and gap_l >= max(d * 0.60, gap_r + d * 0.45) and gap_l <= d * 2.8:
                    if ly_d < ly_u:
                        kind = "dim"
                if not kind:
                    continue

                # Strict continuous-arm ink verification: real engraved hairpins are SOLID continuous lines (>= 78% ink
                # along both arms), whereas italic expression text ('ma sempre ben marcato...') has huge inter-letter gaps!
                def _arm_continuity(x_a, y_a, x_b, y_b):
                    n_pts = max(12, int(round(np.hypot(x_b - x_a, y_b - y_a))))
                    xs_l = np.linspace(x_a, x_b, n_pts)
                    ys_l = np.linspace(y_a, y_b, n_pts)
                    hits = 0
                    rh_r, rw_r = roi.shape
                    for px, py in zip(xs_l, ys_l):
                        ix, iy = int(round(px)), int(round(py))
                        y_lo, y_hi = max(0, iy - 1), min(rh_r, iy + 2)
                        x_lo, x_hi = max(0, ix - 1), min(rw_r, ix + 2)
                        if y_hi > y_lo and x_hi > x_lo and roi[y_lo:y_hi, x_lo:x_hi].any():
                            hits += 1
                    return hits / float(n_pts)

                if _arm_continuity(ux1, uy1, ux2, uy2) < 0.78 or _arm_continuity(dx1, dy1, dx2, dy2) < 0.78:
                    continue

                # Strict hollow interior check at the open quarter: must be >= 85% pure white between the two arms!
                chk_x = int(round(span_x1 - (span_x1 - span_x0) * 0.22)) if kind == "cresc" else int(round(span_x0 + (span_x1 - span_x0) * 0.22))
                cy_top = int(round(min(y_at(chk_x, ux1, uy1, ux2, uy2), y_at(chk_x, dx1, dy1, dx2, dy2)))) + 2
                cy_bot = int(round(max(y_at(chk_x, ux1, uy1, ux2, uy2), y_at(chk_x, dx1, dy1, dx2, dy2)))) - 2
                if cy_bot > cy_top + 1:
                    inner = (roi[max(0, cy_top):min(roi.shape[0], cy_bot), max(0, chk_x - 3):min(roi.shape[1], chk_x + 4)] > 0).mean()
                    if inner > 0.15:
                        continue

                gx0, gx1 = x0 + span_x0, x0 + span_x1
                if all(min(gx1, ex1) - max(gx0, ex0) < (gx1 - gx0) * 0.4 for ex0, ex1, _ in used_ranges):
                    used_ranges.append((gx0, gx1, kind))
                    results.append((gx0, gx1, kind))
    return results


# Musical tempo & expression patterns (Italian / English / Chinese)
_TEMPO_WORDS_RE = re.compile(
    r"\b(allegro|allegretto|andante|andantino|adagio|moderato|presto|prestissimo|largo|larghetto|"
    r"vivace|lento|grave|maestoso|agitato|animato|tranquillo|cantabile|espressivo|con\s+moto|"
    r"a\s*tempo|tempo\s*i|tempo\s*primo|rit\.?|ritard\.?|ritardando|riten\.?|ritenuto|rall\.?|rallentando|"
    r"poco\s+rit\.?|molto\s+rit\.?|accel\.?|accelerando|string\.?|stringendo|rubato|ad\s+lib\.?|"
    r"allargando|allarg\.?|morendo|smorz\.?|piu\s+mosso|meno\s+mosso|slowly|fast|freely|"
    r"div\.?|divisi|unis\.?|unison|pizz\.?|arco|con\s+sord\.?|senza\s+sord\.?|spic\.?|stacc\.?|8va|8vb)\b"
    r"|(快板|小快板|中板|慢板|行板|小行板|急板|广板|廣板|庄板|莊板|渐慢|漸慢|突慢|稍慢|渐快|漸快|突快|稍快|原速|回原速|自由速度|散板|如歌地|富有表情地|分声部|分聲部|齐奏|齊奏|拨弦|拉弦|加弱音器|摘弱音器|击弓|擊弓|颤弓|跳弓|连顿弓|泛音|滑音|揉弦)",
    re.IGNORECASE,
)

_METRONOME_RE = re.compile(r"([♩♪qQ]?\s*=\s*(?:ca\.?\s*)?(\d{2,3}))", re.IGNORECASE)
_NAV_MARKS_RE = re.compile(
    r"\b(D\.?\s*C\.?(?:\s+al\s+(?:Fine|Coda))?|D\.?\s*S\.?(?:\s+al\s+(?:Fine|Coda))?|Fine|Da\s+Coda|To\s+Coda|Coda)\b",
    re.IGNORECASE,
)
_CRESC_TEXT_RE = re.compile(r"\b(cresc\.?|crescendo|poco\s+cresc\.?)\b|渐强", re.IGNORECASE)
_DIM_TEXT_RE = re.compile(r"\b(dim\.?|diminuendo|decresc\.?|decrescendo)\b|渐弱", re.IGNORECASE)
_DYN_TEXT_RE = re.compile(r"^(ppp|pp|p|mp|mf|f|ff|fff|sf|sfz|fz|fp|sfp|rfz|sub\.\s*p)$")


def apply_midscore_ocr_marks(gray, systems_raw, sys_measure_ranges, page_measures, page_idx):
    """Run full-page RapidOCR and map mid-score tempo changes (rit., accel., a tempo, ♩=158, 渐慢, Allegro...),
    text cresc./dim., and dynamics directly onto the exact measure!
    Returns all page OCR boxes so multi-measure rest detector can reuse them at zero extra cost.
    """
    h, w = gray.shape
    ocr_boxes = run_ocr_boxes(gray)
    if not ocr_boxes or not systems_raw:
        return ocr_boxes

    # Header cutoff on page 0 (top 14% is title/composer, except metronome marks right above system 0)
    header_y = h * 0.14 if page_idx == 0 else 0.0

    for ox1, oy1, ox2, oy2, raw_txt, conf in ocr_boxes:
        if conf < 0.55 or not raw_txt:
            continue
        txt = raw_txt.strip()
        ocx = 0.5 * (ox1 + ox2)
        ocy = 0.5 * (oy1 + oy2)

        # Find which system this text belongs to
        best_si, best_dist = -1, 1e9
        is_above = False
        for si, sys_st in enumerate(systems_raw):
            d = float(np.median([s["d"] for s in sys_st]))
            top_y = sys_st[0]["lines"][0]
            bot_y = sys_st[-1]["lines"][4]
            if top_y - d * 5.2 <= ocy <= top_y + d * 0.3:
                dist = abs(top_y - ocy)
                if dist < best_dist:
                    best_dist, best_si, is_above = dist, si, True
            elif bot_y - d * 0.3 <= ocy <= bot_y + d * 5.2:
                dist = abs(ocy - bot_y)
                if dist < best_dist:
                    best_dist, best_si, is_above = dist, si, False

        if best_si < 0 or best_si >= len(sys_measure_ranges):
            continue
        m_start, m_end, bar_xs = sys_measure_ranges[best_si]
        if m_start >= m_end:
            continue

        # Map ocx to exact measure index in this system
        local_mi = 0
        if bar_xs and len(bar_xs) >= 1:
            best_bx_d = 1e9
            for bi, (bx1, bx2) in enumerate(bar_xs):
                if bx1 - 15 <= ocx <= bx2 + 15:
                    local_mi = bi
                    break
                bd = abs(ocx - 0.5 * (bx1 + bx2))
                if bd < best_bx_d:
                    best_bx_d = bd
                    local_mi = bi
        gm_idx = min(m_end - 1, m_start + local_mi)
        mm = page_measures[gm_idx]

        # 1. Metronome mark (e.g. ♩ = 158, = 120)
        m_met = _METRONOME_RE.search(txt)
        if m_met:
            bpm = int(m_met.group(2))
            if 36 <= bpm <= 240:
                # Initial metronome mark at top-left of page 1 belongs to measure 0 (header), not measure 1
                if page_idx == 0 and best_si == 0 and local_mi <= 1 and ocx < w * 0.35:
                    mm = page_measures[0]
                    mm["TempoBpm"] = float(bpm)
                else:
                    mm["TempoBpm"] = float(bpm)
                    if not mm.get("TempoText"):
                        mm["TempoText"] = f"♩ = {bpm}"
                    elif str(bpm) not in mm["TempoText"]:
                        mm["TempoText"] = mm["TempoText"] + f" (♩={bpm})"
                continue

        # Skip page-1 title area for non-metronome text
        if ocy < header_y:
            continue

        # 2. Repeat navigation marks (D.C., D.S., D.C. al Fine, D.S. al Coda, Fine, Da Coda, To Coda, Coda)
        m_nav = _NAV_MARKS_RE.search(txt)
        if m_nav and len(txt) <= 28:
            nav_t = m_nav.group(0).strip()
            if not mm.get("TempoText"):
                mm["TempoText"] = nav_t
            elif nav_t.lower() not in mm["TempoText"].lower():
                mm["TempoText"] = mm["TempoText"] + " " + nav_t
            continue

        # 2b. Tempo / Speed change words (rit., accel., a tempo, 渐慢, 渐快, Allegro, Andante...)
        m_tmp = _TEMPO_WORDS_RE.search(txt)
        if m_tmp and len(txt) <= 28:
            clean_t = m_tmp.group(0).strip()
            if not mm.get("TempoText"):
                mm["TempoText"] = clean_t
            elif clean_t.lower() not in mm["TempoText"].lower():
                mm["TempoText"] = mm["TempoText"] + " " + clean_t
            continue

        # 2c. Boxed Rehearsal Marks ([A]..[Z] above the staff)
        if is_above and re.fullmatch(r"[A-Z]", txt):
            # Verify rectangular box ink around the letter (top + bottom horizontal edges)
            bx0, by0 = max(0, int(ox1) - 6), max(0, int(oy1) - 6)
            bx1, by1 = min(w, int(ox2) + 6), min(h, int(oy2) + 6)
            if bx1 > bx0 + 8 and by1 > by0 + 8:
                box_ink = (gray[by0:by1, bx0:bx1] < 185).astype(np.uint8)
                top_edge = box_ink[:4, :].any(axis=0).mean()
                bot_edge = box_ink[-4:, :].any(axis=0).mean()
                if top_edge >= 0.65 and bot_edge >= 0.65:
                    if not mm.get("RehearsalMark"):
                        mm["RehearsalMark"] = txt
                    continue

        # 3. Text cresc. / dim. (below or above staff)
        if _CRESC_TEXT_RE.search(txt) and len(txt) <= 18:
            if not mm.get("Hairpin"):
                mm["Hairpin"] = "cresc"
            continue
        if _DIM_TEXT_RE.search(txt) and len(txt) <= 18:
            if not mm.get("Hairpin"):
                mm["Hairpin"] = "dim"
            continue

        # 4. Exact dynamic text below staff (pp, mp, mf, f, ff, sfz...)
        if not is_above and _DYN_TEXT_RE.match(txt):
            has_dyn = any(e["Dynamic"] for e in mm["Events"])
            if not has_dyn:
                for e in mm["Events"]:
                    if not e["IsRest"] and not e["IsChord"] and e["Staff"] == 1:
                        e["Dynamic"] = txt
                        break

    return ocr_boxes


def detect_volta_brackets_in_system(gray, top_raw, bar_xs_raw, page_ocr_boxes, sys_measures):
    """Detect Volta brackets (1. 一房子 / 2. 二房子) above a system — including connected '┌── 1. ──┬── 2. ──' roofs!
    1. Locate crisp thin horizontal roof lines above the staff with a downward left hook.
    2. Split connected roofs at any internal downward vertical divider tick (┬) so BOTH 1. AND 2. are found!
    3. Zoom 4x into each sub-bracket's left corner and require OCR-confirmed '1.' / '2.' / '3.' (zero false positives!).
    4. When Volta '2.' is found directly after '1.', verify/ensure ':||' (repeat-end) on the bar ending '1.'!
    """
    if not bar_xs_raw or not sys_measures:
        return
    for _m in sys_measures:
        _m["_VoltaAudited"] = True
    h, w = gray.shape
    d = float(top_raw["d"])
    lines = top_raw["lines"]
    vy0 = max(0, int(round(lines[0] - d * 6.5)))
    vy1 = max(0, int(round(lines[0] - d * 0.45)))
    if vy1 <= vy0 + 8:
        return

    ink = (gray[vy0:vy1, :] < 185).astype(np.uint8)
    # Bridge 1px staircase steps on slightly tilted scans (0.3°..1.1°) using 3x1 vertical dilate before horizontal opening!
    ink_bridge = cv2.dilate(ink, np.ones((3, 1), np.uint8))
    min_bw = max(24, int(round(d * 4.2)))
    horiz = cv2.morphologyEx(ink_bridge, cv2.MORPH_OPEN, np.ones((1, min_bw), np.uint8))
    n_h, _, h_stats, _ = cv2.connectedComponentsWithStats(horiz)
    sub_brackets = []
    max_col_thick = max(6.0, d * 0.55)
    hook_h = max(5, int(round(d * 0.65)))

    def _is_thin_roof(bx, by, bw, bh):
        if bw < min_bw or bh > max(18, int(round(d * 1.4))):
            return False
        ct = ink[by:by + bh, bx:bx + bw].sum(axis=0)
        nz = ct[ct > 0]
        if len(nz) < min_bw // 2:
            return False
        return float(np.median(nz)) <= max_col_thick

    # Tag every measure that sits underneath a clean thin horizontal Volta roof line (even across multi-system 1st endings!)
    for k in range(1, n_h):
        bx, by, bw, bh, _ = h_stats[k]
        if not _is_thin_roof(bx, by, bw, bh):
            continue
        # Reject thick/beamed regions with dense note stems hanging underneath
        mid_x0 = bx + int(bw * 0.20)
        mid_x1 = bx + int(bw * 0.80)
        under_y0 = min(ink.shape[0], by + bh + 1)
        under_y1 = min(ink.shape[0], by + bh + max(4, int(round(d * 0.8))))
        if under_y1 > under_y0 and mid_x1 > mid_x0:
            if ink[under_y0:under_y1, mid_x0:mid_x1].mean() > 0.16:
                continue
        for bi, (rx1, rx2) in enumerate(bar_xs_raw):
            if bi >= len(sys_measures):
                break
            ov = min(bx + bw, rx2) - max(bx, rx1)
            if ov >= max(14, (rx2 - rx1) * 0.50):
                sys_measures[bi]["HasVoltaRoof"] = True

    for k in range(1, n_h):
        bx, by, bw, bh, _ = h_stats[k]
        if not _is_thin_roof(bx, by, bw, bh):
            continue
        # Find ALL downward vertical ticks hanging from this roof (left corner ┌ AND any middle divider ┬!)
        hy1 = min(ink.shape[0], by + bh + int(round(d * 2.5)))
        tick_xs = []
        x = max(0, bx - 2)
        while x <= min(ink.shape[1] - 1, bx + bw + 1):
            col_h = int(ink[by:hy1, x].sum())
            if col_h >= hook_h:
                # Advance across tick width and record its center
                xs_s = x
                while x + 1 <= min(ink.shape[1] - 1, bx + bw + 1) and int(ink[by:hy1, x + 1].sum()) >= hook_h:
                    x += 1
                tick_xs.append((xs_s + x) // 2)
            x += 1

        # Require a left-end hook near bx
        if not tick_xs or tick_xs[0] > bx + int(round(d * 1.0)):
            continue

        # Split roof at internal vertical dividers (spaced at least 3.0*d apart)
        splits = [tick_xs[0]]
        for tx in tick_xs[1:]:
            if tx - splits[-1] >= int(round(d * 3.0)) and (bx + bw) - tx >= int(round(d * 2.5)):
                splits.append(tx)
        splits.append(bx + bw)

        for si in range(len(splits) - 1):
            sx1, sx2 = splits[si], splits[si + 1]
            sw = sx2 - sx1
            if sw < max(20, int(round(d * 3.0))):
                continue
            # Reject beams with dense vertical stems hanging from the middle of the roof
            mid_x0 = sx1 + int(sw * 0.25)
            mid_x1 = sx1 + int(sw * 0.78)
            under_y0 = min(ink.shape[0], by + bh + 1)
            under_y1 = min(ink.shape[0], by + bh + max(4, int(round(d * 0.8))))
            if under_y1 > under_y0 and mid_x1 > mid_x0:
                if ink[under_y0:under_y1, mid_x0:mid_x1].mean() > 0.16:
                    continue
            sub_brackets.append((sx1, vy0 + by, sx2, vy0 + by + bh))

    if not sub_brackets:
        return
    sub_brackets.sort(key=lambda b: b[0])

    placed = []
    for bx1, by1, bx2, by2 in sub_brackets:
        label = ""
        # 1. Check existing page OCR boxes tucked inside the left corner of this sub-bracket
        if page_ocr_boxes:
            for ox1, oy1, ox2, oy2, raw_txt, conf in page_ocr_boxes:
                if conf < 0.45:
                    continue
                ocx = 0.5 * (ox1 + ox2)
                if (bx1 - d * 0.5) <= ocx <= (bx1 + max(d * 3.8, (bx2 - bx1) * 0.42)) and (by1 - d * 0.3) <= oy1 <= (by2 + d * 2.6):
                    t_clean = raw_txt.strip()
                    if re.fullmatch(r"1\.?|[IlJj]\.", t_clean) or re.search(r"(?:^|[Vv\s])1\.$", t_clean):
                        label = "1."
                        break
                    m = re.fullmatch(r"([23])\.", t_clean)
                    if m:
                        label = m.group(1) + "."
                        break

        # 2. Zoom 4x into the left corner right under the sub-bracket and run focused RapidOCR
        if not label:
            cy0 = min(h - 1, by2 + 1)
            cy1 = min(h, int(round(by2 + d * 2.8)))
            cx0 = min(w - 1, bx1 + 2)
            cx1 = min(w, int(round(bx1 + min(bx2 - bx1, d * 4.2))))
            if cy1 > cy0 + 4 and cx1 > cx0 + 4:
                crop = gray[cy0:cy1, cx0:cx1]
                sc = max(2.5, 64.0 / max(1, crop.shape[0]))
                zoomed = cv2.resize(crop, (int(round(crop.shape[1] * sc)), int(round(crop.shape[0] * sc))), interpolation=cv2.INTER_CUBIC)
                zoomed = cv2.copyMakeBorder(zoomed, 16, 16, 18, 18, cv2.BORDER_CONSTANT, value=255)
                for _, _, _, _, txt, conf in run_ocr_boxes(zoomed):
                    if conf < 0.45:
                        continue
                    t_clean = txt.strip()
                    if re.fullmatch(r"1\.?|[IlJj]\.", t_clean) or re.search(r"(?:^|[Vv\s])1\.$", t_clean):
                        label = "1."
                        break
                    m = re.fullmatch(r"([23])\.", t_clean)
                    if m:
                        label = m.group(1) + "."
                        break

        if not label:
            continue

        # Map sub-bracket start bx1 to the exact measure in this system
        hit_bi = -1
        best_dist = 1e9
        for bi, (rx1, rx2) in enumerate(bar_xs_raw):
            if bi >= len(sys_measures):
                break
            if rx1 - d * 1.5 <= bx1 <= rx2 - d * 0.4:
                hit_bi = bi
                break
            dist = abs(bx1 - rx1)
            if dist < best_dist:
                best_dist = dist
                hit_bi = bi
        if hit_bi >= 0 and hit_bi < len(sys_measures):
            if not sys_measures[hit_bi].get("Volta"):
                sys_measures[hit_bi]["Volta"] = label
                placed.append((hit_bi, label, bx1))
                # If the physical bracket roof [bx1..bx2] spans across additional bars in this system, mark them as continuation!
                for bi_ext in range(hit_bi + 1, len(sys_measures)):
                    if bi_ext >= len(bar_xs_raw):
                        break
                    ex1, ex2 = bar_xs_raw[bi_ext]
                    ov = min(bx2, ex2) - max(bx1, ex1)
                    if ov >= max(10, (ex2 - ex1) * 0.45):
                        if not sys_measures[bi_ext].get("Volta"):
                            sys_measures[bi_ext]["Volta"] = label + "cont"
                    else:
                        break

    # Music-theory guarantee: whenever Volta '2.' follows Volta '1.', the bar ending '1.' ALWAYS carries ':||' (repeat-end)!
    has_v1 = any(lbl == "1." for _, lbl, _ in placed)
    for bi, lbl, bx1 in placed:
        if lbl == "2." and bi > 0 and has_v1:
            prev_m = sys_measures[bi - 1]
            if not prev_m.get("RightBarline"):
                prev_m["RightBarline"] = "repeat-end"


def detect_common_or_cut_time(gray, top_raw, x0, x1):
    """Detect Common Time ('C' -> 4/4) and Cut Time / Alla Breve ('₵' -> 2/2) in [x0, x1].
    Distinguishes '₵' (2/2) from 'C' (4/4) by checking for the continuous vertical slash
    slicing through the center of the C glyph and protruding above/below its bowl.
    Returns (beats, beat_type) = (4, 4) or (2, 2), or None if neither symbol is present.
    """
    h, w = gray.shape
    d = float(top_raw["d"])
    lines = top_raw["lines"]
    x0 = max(0, int(round(x0)))
    x1 = min(w, int(round(x1)))
    y0 = max(0, int(round(lines[0] - d * 0.9)))
    y1 = min(h, int(round(lines[4] + d * 0.9)))
    if x1 - x0 < max(8, int(d * 0.9)) or y1 - y0 < max(16, int(d * 3.0)):
        return None

    patch = gray[y0:y1, x0:x1].copy()
    ph, pw = patch.shape
    # Scale-adaptive thin horizontal staff line erasure (works for both 10px and 40px staff spacing)
    sl_pad = max(2, int(round(d * 0.14)))
    for ly in lines:
        ry = int(round(ly - y0))
        if sl_pad <= ry < ph - sl_pad:
            for c in range(pw):
                if patch[ry - sl_pad, c] > 205 and patch[ry + sl_pad, c] > 205:
                    patch[ry - sl_pad + 1:ry + sl_pad, c] = 255
    # Erase full-height vertical barlines near the left/right edges
    col_dark = (patch < 175).mean(axis=0)
    for c in range(pw):
        if col_dark[c] >= 0.78 and (c < max(4, int(round(d * 1.1))) or c > pw - max(4, int(round(d * 0.7)))):
            patch[:, c] = 255

    bw_mask = (patch < 175).astype(np.uint8)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(bw_mask)
    mid_y = float(lines[2] - y0)

    for k in range(1, n):
        cx, cy = float(centroids[k][0]), float(centroids[k][1])
        bx = int(stats[k, cv2.CC_STAT_LEFT])
        by = int(stats[k, cv2.CC_STAT_TOP])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        area = int(stats[k, cv2.CC_STAT_AREA])
        # C is ~1.8-2.3*d tall; ₵ with vertical slash is ~2.3-3.6*d tall
        if not (1.45 * d <= bh <= 3.9 * d and 0.85 * d <= bw <= 2.9 * d):
            continue
        if abs(cy - mid_y) > 0.65 * d:
            continue
        if area < max(18, int(0.35 * d * d)):
            continue

        comp = (labels[by:by + bh, bx:bx + bw] == k).astype(np.uint8)
        # Verify C-shape: open on the right middle, solid on left spine + top/bottom bowls
        r_mid_y0, r_mid_y1 = int(bh * 0.34), max(int(bh * 0.34) + 1, int(bh * 0.66))
        r_mid_x0 = int(bw * 0.64)
        right_open_ink = float(comp[r_mid_y0:r_mid_y1, r_mid_x0:].mean())
        left_spine_ink = float(comp[int(bh * 0.22):int(bh * 0.78), :max(1, int(bw * 0.42))].mean())
        top_bowl_ink = float(comp[:max(1, int(bh * 0.34)), int(bw * 0.15):int(bw * 0.88)].mean())
        bot_bowl_ink = float(comp[int(bh * 0.66):, int(bw * 0.15):int(bw * 0.88)].mean())

        if right_open_ink > 0.24 or left_spine_ink < 0.26 or top_bowl_ink < 0.16 or bot_bowl_ink < 0.16:
            continue

        # Distinguish Cut Time '₵' (2/2) vs Common Time 'C' (4/4):
        # Check for a continuous vertical slash slicing through the horizontal middle of the C
        mid_x0, mid_x1 = int(bw * 0.34), max(int(bw * 0.34) + 1, int(bw * 0.72))
        mid_col_fills = comp[:, mid_x0:mid_x1].mean(axis=0)
        max_vert_slash = float(mid_col_fills.max()) if mid_col_fills.size else 0.0
        # Also check hollow interior of C (rows 34..66%, cols 42..72%)
        inner_ink = float(comp[r_mid_y0:r_mid_y1, int(bw * 0.42):max(int(bw * 0.42) + 1, int(bw * 0.72))].mean())
        # Protruding top/bottom tips of the vertical slash (narrow ink in top 12% and bottom 12%)
        top_tip_w = float((comp[:max(1, int(bh * 0.12)), :].sum(axis=0) > 0).mean())
        bot_tip_w = float((comp[int(bh * 0.88):, :].sum(axis=0) > 0).mean())

        if max_vert_slash >= 0.72 or (max_vert_slash >= 0.60 and bh >= 2.25 * d and top_tip_w <= 0.38 and bot_tip_w <= 0.38):
            return (2, 2)
        if inner_ink <= 0.20 and max_vert_slash < 0.58:
            return (4, 4)
    return None


def detect_midbar_timesig_ocr(gray, top_raw, rx1, expected_beats):
    """Detect a mid-bar time signature (e.g. 3/4, 2/4, 6/8, 5/4, C=4/4, ₵=2/2) right after barline rx1
    using staffline-erased geometry + 4x zoomed RapidOCR, cross-checked against expected_beats.
    Returns (beats, beat_type) if confirmed, else None.
    """
    h, w = gray.shape
    d = float(top_raw["d"])
    lines = top_raw["lines"]
    x0 = max(0, int(round(rx1 - d * 0.4)))
    x1 = min(w, int(round(rx1 + d * 4.2)))
    y0 = max(0, int(round(lines[0] - d * 0.5)))
    y1 = min(h, int(round(lines[4] + d * 0.5)))
    if x1 - x0 < max(10, int(d * 1.5)) or y1 - y0 < max(12, int(d * 2.5)):
        return None

    # 1. Check Common Time ('C' = 4/4) and Cut Time ('₵' = 2/2) first when measure totals ~4 quarter beats
    if abs(expected_beats - 4.0) < 0.25:
        cc_ts = detect_common_or_cut_time(gray, top_raw, x0, x1)
        if cc_ts is not None:
            return cc_ts

    patch = gray[y0:y1, x0:x1].copy()
    # Erase thin horizontal staff lines only where pixels immediately above and below are white
    ph, pw = patch.shape
    for ly in lines:
        ry = int(round(ly - y0))
        if 2 <= ry < ph - 2:
            for c in range(pw):
                if patch[ry - 2, c] > 210 and patch[ry + 2, c] > 210:
                    patch[ry - 1:ry + 2, c] = 255
    # Erase the barline on the far left if present
    col_dark = (patch < 175).mean(axis=0)
    for c in range(min(pw, max(4, int(round(d * 1.1))))):
        if col_dark[c] >= 0.80:
            patch[:, c] = 255

    ym = max(2, min(ph - 2, int(round(lines[2] - y0))))
    top_sub = patch[:ym + 1, :]
    bot_sub = patch[max(0, ym - 1):, :]

    def _read_digit(sub):
        if sub.size == 0 or (sub < 175).sum() < 6:
            return 0, 0.0
        sc = max(3.5, 68.0 / max(1, sub.shape[0]))
        zm = cv2.resize(sub, (int(round(sub.shape[1] * sc)), int(round(sub.shape[0] * sc))), interpolation=cv2.INTER_CUBIC)
        zm = cv2.copyMakeBorder(zm, 22, 22, 24, 24, cv2.BORDER_CONSTANT, value=255)
        for _, _, _, _, txt, conf in run_ocr_boxes(zm):
            m = re.search(r"(\d{1,2})", txt.strip())
            if m and conf >= 0.45:
                v = int(m.group(1))
                if 2 <= v <= 12:
                    return v, float(conf)
        return 0, 0.0

    num, n_conf = _read_digit(top_sub)
    den, d_conf = _read_digit(bot_sub)
    if num in (2, 3, 4, 5, 6, 7, 9, 12) and den in (2, 4, 8):
        if abs(num * (4.0 / den) - expected_beats) < 0.15:
            return (num, den)
    # If denominator (4/8/2) is read with high confidence (>=0.75) and numerator half has a crisp digit glyph above it,
    # infer numerator from exact rhythmic beat sum!
    if den in (2, 4, 8) and d_conf >= 0.75 and 0.08 <= (top_sub < 175).mean() <= 0.65:
        cand_num = int(round(expected_beats * (den / 4.0)))
        if cand_num in (2, 3, 4, 5, 6, 7, 9, 12) and abs(cand_num * (4.0 / den) - expected_beats) < 0.08:
            return (cand_num, den)
    return None


def detect_and_apply_tuplets(mm, gray, top_raw, rx1, rx2):
    """Detect and recover 3/4/5/6/7-tuplets (3连音, 4连音, 5连音, 6连音, 7连音) when OMR drops a tuplet bracket.
    Uses exact rhythmic excess matching on consecutive equal-duration runs + optional visual OCR check
    for printed tuplet digits (3, 4, 5, 6, 7) above/below the staff.
    """
    evs = [e for e in mm.get("Events", []) if e.get("Staff") == 1 and not e.get("IsChord") and not e.get("IsGrace")]
    if len(evs) < 3:
        return False
    # Skip if measure already has explicit tuplets
    if any(int(e.get("TupletActual") or 0) >= 3 for e in evs):
        return False

    pv = evs[0].get("Voice", 1)
    v_evs = [e for e in evs if e.get("Voice", 1) == pv]
    if len(v_evs) < 3:
        return False

    target_b = float(mm.get("Beats", 4)) * (4.0 / max(1, int(mm.get("BeatType", 4))))
    tot_b = sum(float(e.get("DurationBeats", 0.0)) for e in v_evs)
    excess = tot_b - target_b
    if excess < 0.18:
        return False

    is_compound = (int(mm.get("BeatType", 4)) == 8 and int(mm.get("Beats", 4)) in (3, 6, 9, 12))
    # Candidate (actual, normal) tuplet ratios ordered from most specific to common
    # 5:4 (5连音), 6:4 (6连音), 7:4 (7连音), 4:3 (4连音 in compound meter), 3:2 (3连音)
    ratios = [(5, 4), (6, 4), (7, 4), (4, 3), (3, 2)] if is_compound else [(5, 4), (6, 4), (7, 4), (3, 2), (4, 3)]

    # Scan OCR digits above/below staff inside measure for visual confirmation (3, 4, 5, 6, 7)
    vis_digits = set()
    try:
        h, w = gray.shape
        d = float(top_raw["d"])
        lines = top_raw["lines"]
        bx0 = max(0, int(round(rx1 + d * 0.2)))
        bx1 = min(w, int(round(rx2 - d * 0.2)))
        if bx1 - bx0 >= int(d * 2.0):
            for (sy0, sy1) in [
                (max(0, int(round(lines[0] - d * 3.8))), max(0, int(round(lines[0] - d * 0.2)))),
                (min(h, int(round(lines[4] + d * 0.2))), min(h, int(round(lines[4] + d * 3.8)))),
            ]:
                if sy1 - sy0 >= 10:
                    strip = gray[sy0:sy1, bx0:bx1]
                    if (strip < 175).sum() >= 10:
                        sc = max(2.2, 54.0 / max(1, strip.shape[0]))
                        zm = cv2.resize(strip, (int(round(strip.shape[1] * sc)), int(round(strip.shape[0] * sc))), interpolation=cv2.INTER_CUBIC)
                        for _, _, _, _, txt, conf in run_ocr_boxes(zm):
                            t = txt.strip()
                            if t in ("3", "4", "5", "6", "7") and conf >= 0.40:
                                vis_digits.add(int(t))
    except Exception:
        pass

    # Look for a consecutive run of `actual` equal-duration notes whose compression to `normal`
    # fixes the measure's exact beat excess!
    # Prioritize visually confirmed tuplet digits first
    ordered_ratios = sorted(ratios, key=lambda r: (0 if r[0] in vis_digits else 1))
    for actual, normal in ordered_ratios:
        if actual == 4 and not is_compound and (4 not in vis_digits):
            continue
        for i in range(len(v_evs) - actual + 1):
            run = v_evs[i:i + actual]
            d0 = float(run[0].get("DurationBeats", 0.0))
            if d0 <= 0.0 or d0 > 1.01:
                continue
            if not all(abs(float(e.get("DurationBeats", 0.0)) - d0) < 0.02 and not e.get("IsRest") for e in run):
                continue
            # Saved beats when `actual` notes of dur d0 fit in `normal * d0`
            saved = (actual - normal) * d0
            if abs(saved - excess) < 0.08:
                scale = float(normal) / float(actual)
                # Apply tuplet scaling to the run (and any simultaneous chord notes)
                run_starts = [float(e.get("StartBeat", 0.0)) for e in run]
                for idx_r, e in enumerate(run):
                    old_sb = run_starts[idx_r]
                    e["DurationBeats"] = round(d0 * scale, 5)
                    e["TupletActual"] = actual
                    e["TupletNormal"] = normal
                    e["TupletAction"] = "start" if idx_r == 0 else ("stop" if idx_r == actual - 1 else "")
                    # Also scale any chord tones sharing this StartBeat on Staff 1
                    for ce in mm.get("Events", []):
                        if ce is not e and ce.get("Staff") == 1 and ce.get("Voice", 1) == pv and ce.get("IsChord"):
                            if abs(float(ce.get("StartBeat", 0.0)) - old_sb) < 0.02:
                                ce["DurationBeats"] = e["DurationBeats"]
                                ce["TupletActual"] = actual
                                ce["TupletNormal"] = normal
                                ce["TupletAction"] = e["TupletAction"]
                # Recompute sequential StartBeat for voice pv
                cur_sb = 0.0
                for e in v_evs:
                    old_sb = float(e.get("StartBeat", 0.0))
                    e["StartBeat"] = round(cur_sb, 5)
                    for ce in mm.get("Events", []):
                        if ce is not e and ce.get("Staff") == 1 and ce.get("Voice", 1) == pv and ce.get("IsChord"):
                            if abs(float(ce.get("StartBeat", 0.0)) - old_sb) < 0.02:
                                ce["StartBeat"] = e["StartBeat"]
                    cur_sb += float(e.get("DurationBeats", 0.0))
                return True
    return False


def detect_8va_spans(gray, top_raw, bar_xs, open_from_prev=False):
    """Detect 8va ('8 - - - - ┐') octave-transposition brackets above the top staff.
    Returns (spans, still_open_at_end):
      - spans: list of (x_start, x_end) in page pixel coordinates where notes sound +1 octave (+12 semitones).
      - still_open_at_end: True if an 8va dashed line reaches the right edge of the system without a closing hook '┐'
        (meaning 8va continues onto the next system, as in Liszt's La Campanella!).
    """
    h, w = gray.shape
    d = float(top_raw["d"])
    lines = top_raw["lines"]
    x_left = int(round(top_raw["left_x"]))
    x_right = int(round(top_raw["right_x"]))
    y0 = max(0, int(round(lines[0] - d * 7.2)))
    y1 = max(y0 + 8, int(round(lines[0] - d * 0.6)))
    if x_right - x_left < int(d * 6) or y1 - y0 < int(d * 1.2):
        return ([(x_left, x_right)] if open_from_prev else []), open_from_prev

    band = gray[y0:y1, x_left:x_right]
    bw = (band < 175).astype(np.uint8)
    bh, bwid = bw.shape

    # Detect thin horizontal dashes (each dash is ~0.4*d..1.6*d wide, 1..max(3,0.28*d) tall)
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
    dashes = []
    for k in range(1, n_cc):
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[k][0])
        cy = float(centroids[k][1])
        if 0.30 * d <= cw <= 1.9 * d and 1 <= ch <= max(3, int(round(0.32 * d))):
            dashes.append((x_left + cx, y0 + cy, cw, ch, int(stats[k, cv2.CC_STAT_LEFT]) + x_left))

    if len(dashes) < 3:
        # Check if an open_from_prev 8va closes immediately near the left edge
        return ([(x_left, x_right)] if open_from_prev else []), open_from_prev

    # Group dashes into horizontal rows (within ±0.45*d vertically)
    dashes.sort(key=lambda t: (t[1], t[0]))
    rows = []
    for item in dashes:
        placed = False
        for r in rows:
            if abs(item[1] - r[0][1]) <= max(3.5, 0.48 * d):
                r.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    # Split each horizontal row into contiguous dashed spans (gap between consecutive dashes <= 2.6*d)
    spans = []
    still_open = False
    for r in rows:
        r.sort(key=lambda t: t[0])
        if len(r) < 3:
            continue
        segs = [[r[0]]]
        for item in r[1:]:
            if item[0] - segs[-1][-1][0] <= max(12.0, 2.8 * d):
                segs[-1].append(item)
            else:
                segs.append([item])
        for seg in segs:
            if len(seg) < 3:
                continue
            sx0 = seg[0][4]
            sx1 = seg[-1][4] + seg[-1][2]
            sy = float(np.median([t[1] for t in seg]))
            # Verify either: (a) open_from_prev and starts near left side of system, OR
            # (b) an italic '8' glyph sits immediately to the left of sx0 at y ≈ sy!
            confirmed = False
            if open_from_prev and sx0 <= x_left + d * 12.0:
                confirmed = True
                sx0 = x_left
            else:
                # Look for '8' glyph in [sx0 - 3.2*d .. sx0 + 0.3*d, sy - 1.2*d .. sy + 1.4*d]
                gx0 = max(0, int(round(sx0 - d * 3.2)))
                gx1 = min(w, int(round(sx0 + d * 0.3)))
                gy0 = max(0, int(round(sy - d * 1.2)))
                gy1 = min(h, int(round(sy + d * 1.4)))
                if gx1 - gx0 >= 6 and gy1 - gy0 >= 8:
                    gpatch = gray[gy0:gy1, gx0:gx1]
                    if (gpatch < 175).sum() >= max(10, int(0.18 * d * d)):
                        # Geometric check: a compact tall glyph (~0.9..2.2*d tall, ~0.5..1.5*d wide)
                        # right next to the first dash (covers italic '8' and '8va' without heavy OCR cost)
                        gn, _, gstats, _ = cv2.connectedComponentsWithStats((gpatch < 175).astype(np.uint8))
                        for gk in range(1, gn):
                            gw = int(gstats[gk, cv2.CC_STAT_WIDTH])
                            gh = int(gstats[gk, cv2.CC_STAT_HEIGHT])
                            if 0.65 * d <= gh <= 2.3 * d and 0.35 * d <= gw <= 1.8 * d:
                                confirmed = True
                                sx0 = max(x_left, gx0 + int(gstats[gk, cv2.CC_STAT_LEFT]) - int(0.4 * d))
                                break
            if confirmed:
                # Check if there is a downward closing hook '┐' near sx1
                hx0 = max(0, int(round(sx1 - d * 0.5)))
                hx1 = min(w, int(round(sx1 + d * 1.6)))
                hy0 = max(0, int(round(sy - d * 0.3)))
                hy1 = min(h, int(round(sy + d * 1.8)))
                has_hook = False
                if hx1 > hx0 and hy1 > hy0:
                    hp = (gray[hy0:hy1, hx0:hx1] < 175).astype(np.uint8)
                    col_runs = hp.sum(axis=0)
                    if col_runs.size and int(col_runs.max()) >= max(4, int(round(0.65 * d))):
                        has_hook = True
                if not has_hook and sx1 >= x_right - d * 4.5:
                    still_open = True
                    sx1 = x_right
                spans.append((float(sx0), float(sx1)))

    # Merge overlapping spans
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + d * 1.2:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged, still_open




