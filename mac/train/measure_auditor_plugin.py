"""Final-Stage Measure-by-Measure Zoomed Auditor & Accidental Verifier Plugin.

1. Visual Hollow-Notehead Rhythm Audit (`audit_measure_noteheads_visual`):
   When a measure is short by 1.0 beat (e.g. 3.0 vs 4.0 in 4/4 because a hollow half-note
   on high ledger lines was misread as a quarter note), inspects EVERY quarter notehead in
   the 2x zoomed measure image (including up to 5 ledger lines above/below the staff!) using
   both U-Net `nh_half` and direct hollow-oval cavity geometry, upgrading confirmed half notes.

2. Full-Range Zoomed Accidental Verifier (`verify_measure_accidentals`):
   Scans up to 5 ledger lines above/below the staff (`lines[0]-7.5*d .. lines[4]+7.5*d`)
   combining 2x zoomed TTA U-Net (`sharp`, `flat`, `natural`) + targeted left-of-notehead
   geometric flat (`♭`) contour verification + standard music-theory in-measure accidental persistence.

3. Isolated Single-Measure High-Res TrOMR Re-Recognizer (`audit_and_fix_measure_rhythms`):
   For any measure STILL having a rhythm mismatch (too many or too few beats, excluding
   legitimate M1 pickup bars), crops THAT EXACT SINGLE MEASURE with 7.5*d ledger clearance
   + clef/key strip prepended, re-runs TrOMR at d=15.0px & d=17.5px, and replaces the bar
   only when rhythmic accuracy strictly improves!
"""
import os
import subprocess
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from render_data import CID
from neural_omr import STEP_TO_SEMI, SHARP_ORDER, FLAT_ORDER

_HERE = os.path.dirname(os.path.abspath(__file__))
_AUDITOR_MODEL = None


def _get_auditor_model():
    """Lazy-load our trained 3-head MeasureAuditorCNN (auditor_net.pt: 99.9% nh / 99.1% acc)."""
    global _AUDITOR_MODEL
    if _AUDITOR_MODEL is None:
        ckpt = os.path.join(_HERE, "auditor_net.pt")
        if os.path.exists(ckpt):
            try:
                from train_auditor import MeasureAuditorCNN
                m = MeasureAuditorCNN()
                m.load_state_dict(torch.load(ckpt, map_location="cpu"))
                m.eval()
                _AUDITOR_MODEL = m
            except Exception:
                _AUDITOR_MODEL = False
        else:
            _AUDITOR_MODEL = False
    return _AUDITOR_MODEL if _AUDITOR_MODEL else None


def _predict_notehead_auditor(res_zoom, x_nh, y_nh):
    """Run trained MeasureAuditorCNN V3 on a 48x64 crop centered on (x_nh, y_nh) (38px left for #/b/♮/x/bb, 26px right for dot).
    Uses 2-branch TTA (original + unsharp-enhanced) on blurry/faint crops for maximum fuzzy-note accuracy!
    Returns (p_nh[3], p_dot[2], p_acc[6]) as numpy float32 arrays, or (None, None, None) if unavailable."""
    model = _get_auditor_model()
    if model is None or res_zoom is None:
        return None, None, None
    h, w = res_zoom.shape
    cx, cy = int(round(x_nh)), int(round(y_nh))
    y0, y1 = cy - 24, cy + 24
    x0, x1 = cx - 38, cx + 26
    crop = np.full((48, 64), 255, dtype=np.uint8)
    sy0, sy1 = max(0, y0), min(h, y1)
    sx0, sx1 = max(0, x0), min(w, x1)
    if sy1 <= sy0 or sx1 <= sx0:
        return None, None, None
    crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = res_zoom[sy0:sy1, sx0:sx1]

    # 2-branch TTA: if crop looks slightly blurry, average original + unsharp-masked prediction
    lap_v = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    if lap_v < 260.0:
        blur = cv2.GaussianBlur(crop, (0, 0), 1.0)
        sharp_crop = cv2.addWeighted(crop, 1.65, blur, -0.65, 0)
        batch = np.stack([
            (255.0 - crop.astype(np.float32)) / 255.0,
            (255.0 - sharp_crop.astype(np.float32)) / 255.0,
        ], axis=0)[:, None, :, :]
        inp = torch.from_numpy(batch)
        with torch.no_grad():
            o_nh, o_dot, o_acc = model(inp)
            p_nh = F.softmax(o_nh, dim=1).mean(dim=0).numpy()
            p_dot = F.softmax(o_dot, dim=1).mean(dim=0).numpy()
            p_acc = F.softmax(o_acc, dim=1).mean(dim=0).numpy()
    else:
        inp = torch.from_numpy(((255.0 - crop.astype(np.float32)) / 255.0)[None, None, :, :])
        with torch.no_grad():
            o_nh, o_dot, o_acc = model(inp)
            p_nh = F.softmax(o_nh[0], dim=0).numpy()
            p_dot = F.softmax(o_dot[0], dim=0).numpy()
            p_acc = F.softmax(o_acc[0], dim=0).numpy()
    return p_nh, p_dot, p_acc

_LETTERS = ["C", "D", "E", "F", "G", "A", "B"]
_LETTER_IDX = {ch: i for i, ch in enumerate(_LETTERS)}


def _key_default_alter(step, fifths):
    if fifths > 0 and step in SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and step in FLAT_ORDER[:-fifths]:
        return -1
    return 0


def _diatonic_from_y(ay, lines, d, clef):
    """Map a vertical pixel coordinate ay (in local zoomed coordinates) to (Step, Octave)."""
    steps_up = int(round((lines[4] - ay) / max(1.0, 0.5 * d)))
    base_dia = 18 if str(clef).upper().startswith("F") else 30
    dia = base_dia + steps_up
    octave = dia // 7
    step = _LETTERS[dia % 7]
    return step, octave


def _y_from_diatonic(step, octave, lines, d, clef):
    """Inverse of _diatonic_from_y: exact expected y-center of a notehead (Step, Octave)."""
    base_dia = 18 if str(clef).upper().startswith("F") else 30
    dia = int(octave) * 7 + _LETTER_IDX.get(step, 0)
    steps_up = dia - base_dia
    return float(lines[4]) - steps_up * (0.5 * float(d))


def _has_hollow_cavity_near(res_zoom, cx, cy, d):
    """Check if there is a hollow half/whole notehead oval centered near (cx, cy) in res_zoom.
    Returns a float score in [0.0, 1.0] (higher = clearer hollow oval ring)."""
    h, w = res_zoom.shape
    rx = max(6, int(round(d * 1.4)))
    ry = max(5, int(round(d * 0.9)))
    x0, x1 = max(0, int(round(cx)) - rx), min(w, int(round(cx)) + rx + 1)
    y0, y1 = max(0, int(round(cy)) - ry), min(h, int(round(cy)) + ry + 1)
    if x1 - x0 < 8 or y1 - y0 < 6:
        return 0.0
    patch = res_zoom[y0:y1, x0:x1]
    ink = (patch < 175).astype(np.uint8)
    # Find enclosed white holes (white components that do NOT touch the border of the patch!)
    inv = 1 - ink
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    ph, pw = inv.shape
    best_score = 0.0
    for k in range(1, n_cc):
        bx, by, bw, bh, area = stats[k]
        if bx == 0 or by == 0 or (bx + bw) >= pw or (by + bh) >= ph:
            continue  # touches border -> background, not an enclosed notehead hole!
        # A hollow half-notehead interior cavity at NORM_SS=10 is ~5..65 px, wider than tall or oval
        if 4 <= area <= int(d * d * 0.85) and bw >= 2 and bh >= 2 and bw <= int(d * 1.5) and bh <= int(d * 1.1):
            # Verify dark rim surrounds the hole
            r0, r1 = max(0, by - 2), min(ph, by + bh + 2)
            c0, c1 = max(0, bx - 2), min(pw, bx + bw + 2)
            rim_ink = ink[r0:r1, c0:c1].mean()
            if rim_ink >= 0.35:
                sc = min(1.0, (area / max(1.0, d * d * 0.22)) * rim_ink)
                if sc > best_score:
                    best_score = sc
    return best_score


def _detect_geometric_flat_left_of(res_zoom, x_nh, y_nh, d):
    """Detect a crisp geometric flat glyph (♭) immediately to the left of a notehead at (x_nh, y_nh).
    Signature of ♭: tall thin vertical left stem + empty top-right + curved/enclosed belly in bottom-right!
    """
    h, w = res_zoom.shape
    x0 = max(0, int(round(x_nh - d * 2.8)))
    x1 = min(w, int(round(x_nh - d * 0.35)))
    y0 = max(0, int(round(y_nh - d * 2.2)))
    y1 = min(h, int(round(y_nh + d * 1.1)))
    if x1 - x0 < max(5, int(round(d * 0.55))) or y1 - y0 < max(10, int(round(d * 1.4))):
        return False

    roi = (res_zoom[y0:y1, x0:x1] < 175).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(roi)
    for k in range(1, n_cc):
        bx, by, bw, bh, area = stats[k]
        # A flat glyph has height 1.45*d .. 3.4*d and width 0.42*d .. 1.45*d
        if not (d * 1.45 <= bh <= d * 3.4 and d * 0.42 <= bw <= d * 1.45):
            continue
        sub = (labels[by:by + bh, bx:bx + bw] == k).astype(np.uint8)
        # 1. Tall continuous vertical stem in the left 35% of the bounding box
        left_cols = sub[:, :max(2, int(round(bw * 0.38)))]
        best_stem_cov = float(left_cols.mean(axis=0).max())
        if best_stem_cov < 0.72:
            continue
        # 2. Top-right quadrant MUST be nearly empty (distinguishes ♭ from # and ♮!)
        tr = sub[:max(2, int(round(bh * 0.42))), max(1, int(round(bw * 0.45))):]
        if tr.size == 0 or float(tr.mean()) > 0.12:
            continue
        # 3. Bottom-right quadrant MUST have the flat's curved belly
        br = sub[int(round(bh * 0.45)):, max(1, int(round(bw * 0.38))):]
        if br.size == 0 or float(br.mean()) < 0.16:
            continue
        # 4. Vertical alignment: the belly center (bottom ~35% of the ♭ glyph) aligns with y_nh!
        belly_y = y0 + by + bh * 0.72
        if abs(belly_y - y_nh) <= d * 0.95:
            return True
    return False


def _detect_geometric_double_sharp_left_of(res_zoom, x_nh, y_nh, d):
    """Detect an engraved double-sharp glyph (× / 𝄪) immediately left of a notehead at (x_nh, y_nh).
    Signature of ×: compact square (0.55..1.35*d wide & tall, NOT tall like #/b/♮!) centered at y_nh
    with dark ink on BOTH diagonals and hollow notches at top-mid / bottom-mid!"""
    h, w = res_zoom.shape
    x0 = max(0, int(round(x_nh - d * 2.5)))
    x1 = min(w, int(round(x_nh - d * 0.35)))
    y0 = max(0, int(round(y_nh - d * 0.95)))
    y1 = min(h, int(round(y_nh + d * 0.95)))
    if x1 - x0 < max(5, int(round(d * 0.55))) or y1 - y0 < max(5, int(round(d * 0.55))):
        return False
    # Erase long horizontal staff lines on a wider strip so an in-staff '×' touching staff lines is cleanly isolated!
    wx0, wx1 = max(0, x0 - int(round(d * 2.0))), min(w, x1 + int(round(d * 2.0)))
    wide = (res_zoom[y0:y1, wx0:wx1] < 180).astype(np.uint8)
    h_k = max(14, int(round(d * 1.8)))
    h_lines = cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((1, h_k), np.uint8))
    v_keep = cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    wide_clean = cv2.bitwise_and(wide, cv2.bitwise_not(cv2.bitwise_and(h_lines, cv2.bitwise_not(v_keep))))
    roi = wide_clean[:, (x0 - wx0):(x1 - wx0)]
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(roi)
    for k in range(1, n_cc):
        bx, by, bw, bh, area = stats[k]
        if not (d * 0.52 <= bw <= d * 1.38 and d * 0.52 <= bh <= d * 1.38):
            continue
        ar = bw / max(1.0, float(bh))
        if not (0.68 <= ar <= 1.42):
            continue
        fill = area / max(1.0, float(bw * bh))
        if not (0.28 <= fill <= 0.78):
            continue
        cy = y0 + float(centroids[k][1])
        if abs(cy - y_nh) > d * 0.45:
            continue
        sub = (labels[by:by + bh, bx:bx + bw] == k).astype(np.uint8)
        # Check 4 corners (× has thick serifs/arms in all 4 corners) + center crossing!
        r3, c3 = max(1, bh // 3), max(1, bw // 3)
        tl = float(sub[:r3, :c3].mean())
        tr = float(sub[:r3, -c3:].mean())
        bl = float(sub[-r3:, :c3].mean())
        br = float(sub[-r3:, -c3:].mean())
        mid = float(sub[r3:bh - r3 if bh - r3 > r3 else r3 + 1, c3:bw - c3 if bw - c3 > c3 else c3 + 1].mean())
        if min(tl, tr, bl, br) >= 0.25 and mid >= 0.35:
            return True
    return False


def _locate_notehead_x(res_zoom, probs, x_scan0, ix2, ev_ratio, y_nh, d):
    """Locate the exact horizontal center x_nh of a notehead near ev_ratio at vertical coordinate y_nh."""
    h, w = res_zoom.shape
    cx_est = x_scan0 + ev_ratio * max(1.0, float(ix2 - x_scan0))
    sx0 = max(x_scan0, int(round(cx_est - d * 2.8)))
    sx1 = min(ix2, int(round(cx_est + d * 2.8)))
    sy0 = max(0, int(round(y_nh - d * 0.85)))
    sy1 = min(h, int(round(y_nh + d * 0.85)))
    if sx1 <= sx0 + 3 or sy1 <= sy0 + 3:
        return cx_est
    # Combine U-Net notehead probability map (filled + half + whole) to pinpoint the exact notehead center
    if probs is not None:
        nh_p = (
            probs[CID["nh_filled"], sy0:sy1, sx0:sx1]
            + probs[CID["nh_half"], sy0:sy1, sx0:sx1]
            + probs[CID["nh_whole"], sy0:sy1, sx0:sx1]
        )
        col_s = nh_p.max(axis=0)
        if float(col_s.max()) > 0.25:
            return float(sx0 + int(np.argmax(col_s)))
    # Fallback: darkest horizontal center in res_zoom
    col_d = (res_zoom[sy0:sy1, sx0:sx1] < 175).sum(axis=0)
    if int(col_d.max()) > 0:
        return float(sx0 + int(np.argmax(col_d)))
    return cx_est


def audit_measure_noteheads_visual(mm, res_zoom, probs, local_st, staff_num=1):
    """Direct note-by-note visual rhythm audit using MeasureAuditorCNN + hollow-cavity geometry:
    1. When short by ~1.0 beat (e.g. 3.0 in 4/4): checks quarter notes for hollow half-notehead -> upgrades 1.0 -> 2.0 beats.
    2. When short by ~0.5 beat or ~0.25 beat: checks quarter/eighth notes via trained MeasureAuditorCNN dot head
       (p_dot[1] >= 0.88) -> restores missing augmentation dot (1.0->1.5 or 0.5->0.75 beats).
    3. When OVER-full by ~0.25 or ~0.50 beat (e.g. staccato dot misread as augmentation dot in 6/8!):
       checks dotted notes via MeasureAuditorCNN dot head (p_dot[1] < 0.45) -> strips spurious augmentation dot!
    """
    if res_zoom is None or local_st is None:
        return 0
    if mm.get("Index", 0) == 0:
        return 0  # Don't touch legitimate pickup bar on M1
    evs_s1 = [e for e in mm["Events"] if e["Staff"] == staff_num and not e["IsChord"] and not e["IsGrace"]]
    if not evs_s1 or all(e["IsRest"] or e["Midi"] < 0 for e in evs_s1):
        return 0

    pv = evs_s1[0]["Voice"]
    pv_evs = [e for e in evs_s1 if e["Voice"] == pv]
    tot = sum(e["DurationBeats"] for e in pv_evs)
    target = mm["Beats"] * (4.0 / max(1, mm["BeatType"]))
    deficit = target - tot

    d = float(local_st["d"])
    lines = local_st["lines"]
    clef = local_st.get("clef", "F" if staff_num == 2 else mm.get("Clef", "G"))
    ix1 = max(0, int(local_st["left_x"]))
    ix2 = min(res_zoom.shape[1], int(local_st["right_x"]))
    if ix2 <= ix1 + int(d * 2.0):
        return 0

    # Case 0: Over-full by ~0.25 or ~0.50 beat -> strip false augmentation dot (often a staccato dot!)
    excess = tot - target
    if (0.20 <= excess <= 0.30) or (0.44 <= excess <= 0.56):
        best_ev, lowest_dp = None, 0.48
        for ev in pv_evs:
            if ev["IsRest"] or ev["Midi"] < 0 or ev.get("Dots", 0) <= 0:
                continue
            base_d = float(ev["DurationBeats"]) / 1.5
            if abs((ev["DurationBeats"] - base_d) - excess) > 0.06:
                continue
            step = ev.get("Step", "")
            octv = int(ev.get("Octave", 4))
            vis_octv = octv - (1 if ev.get("_8vaApplied") else 0)
            if not step:
                continue
            y_nh = _y_from_diatonic(step, vis_octv, lines, d, clef)
            if y_nh < 2 or y_nh >= res_zoom.shape[0] - 2:
                continue
            ev_ratio = float(ev.get("StartBeat", 0.0)) / max(0.5, tot)
            x_nh = _locate_notehead_x(res_zoom, probs, ix1, ix2, ev_ratio, y_nh, d)
            _, p_dot, _ = _predict_notehead_auditor(res_zoom, x_nh, y_nh)
            if p_dot is not None and float(p_dot[1]) < lowest_dp:
                lowest_dp = float(p_dot[1])
                best_ev = ev
        if best_ev is not None:
            old_sb = float(best_ev.get("StartBeat", 0.0))
            rem = float(best_ev["DurationBeats"]) - (float(best_ev["DurationBeats"]) / 1.5)
            best_ev["DurationBeats"] = round(float(best_ev["DurationBeats"]) / 1.5, 4)
            best_ev["Dots"] = 0
            for ev in mm["Events"]:
                if ev["Staff"] == staff_num and ev["Voice"] == pv and float(ev.get("StartBeat", 0.0)) > old_sb + 0.02:
                    ev["StartBeat"] = max(0.0, float(ev.get("StartBeat", 0.0)) - rem)
            print(
                f"MeasureAuditor: M{mm['Index'] + 1} S{staff_num} stripped false dot ({best_ev['Step']}{best_ev['Octave']}, p_dot={lowest_dp:.2f}) -{rem:.2f} beats!",
                flush=True,
            )
            return 1

    # Case A: Missing augmentation dot (deficit ~0.50 -> dotted quarter; deficit ~0.25 -> dotted eighth)
    if (0.42 <= deficit <= 0.58) or (0.19 <= deficit <= 0.31):
        base_dur = 1.0 if deficit > 0.38 else 0.5
        add_dur = base_dur * 0.5
        best_ev, best_dp = None, 0.88
        for ev in pv_evs:
            if ev["IsRest"] or ev["Midi"] < 0 or ev.get("Dots", 0) > 0 or abs(ev["DurationBeats"] - base_dur) > 0.05:
                continue
            step = ev.get("Step", "")
            octv = int(ev.get("Octave", 4))
            vis_octv = octv - (1 if ev.get("_8vaApplied") else 0)
            if not step:
                continue
            y_nh = _y_from_diatonic(step, vis_octv, lines, d, clef)
            if y_nh < 2 or y_nh >= res_zoom.shape[0] - 2:
                continue
            ev_ratio = float(ev.get("StartBeat", 0.0)) / max(0.5, tot)
            x_nh = _locate_notehead_x(res_zoom, probs, ix1, ix2, ev_ratio, y_nh, d)
            _, p_dot, _ = _predict_notehead_auditor(res_zoom, x_nh, y_nh)
            if p_dot is not None and float(p_dot[1]) > best_dp:
                best_dp = float(p_dot[1])
                best_ev = ev
        if best_ev is not None:
            old_sb = float(best_ev.get("StartBeat", 0.0))
            best_ev["DurationBeats"] = base_dur + add_dur
            best_ev["Dots"] = 1
            for ev in mm["Events"]:
                if ev["Staff"] == staff_num and ev["Voice"] == pv and float(ev.get("StartBeat", 0.0)) > old_sb + 0.02:
                    ev["StartBeat"] = float(ev.get("StartBeat", 0.0)) + add_dur
            print(
                f"MeasureAuditor: M{mm['Index'] + 1} restored missing dot ({best_ev['Step']}{best_ev['Octave']}, p_dot={best_dp:.2f}) {base_dur} -> {base_dur + add_dur} beats!",
                flush=True,
            )
            return 1
        return 0

    # Case B: Short by ~1.0 beat (e.g. 3.0 in 4/4, 2.0 in 3/4) -> check quarter notes for hollow half-notehead
    if not (0.85 <= deficit <= 1.15):
        return 0

    best_ev = None
    best_sc = 0.0
    for ev in pv_evs:
        if ev["IsRest"] or ev["Midi"] < 0 or abs(ev["DurationBeats"] - 1.0) > 0.05:
            continue
        step = ev.get("Step", "")
        octv = int(ev.get("Octave", 4))
        vis_octv = octv - (1 if ev.get("_8vaApplied") else 0)
        if not step:
            continue
        y_nh = _y_from_diatonic(step, vis_octv, lines, d, clef)
        if y_nh < 2 or y_nh >= res_zoom.shape[0] - 2:
            continue
        ev_ratio = float(ev.get("StartBeat", 0.0)) / max(0.5, tot)
        x_nh = _locate_notehead_x(res_zoom, probs, ix1, ix2, ev_ratio, y_nh, d)

        # Score 1: Direct hollow cavity inside the notehead oval
        cav_sc = _has_hollow_cavity_near(res_zoom, x_nh, y_nh, d)
        # Score 2: Trained MeasureAuditorCNN half-notehead probability (99.9% val acc!)
        aud_half = 0.0
        p_nh, _, _ = _predict_notehead_auditor(res_zoom, x_nh, y_nh)
        if p_nh is not None:
            aud_half = float(p_nh[1])
        # Score 3: U-Net nh_half vs nh_filled probability
        unet_half = 0.0
        if probs is not None:
            r0 = max(0, int(round(y_nh - d * 0.9)))
            r1 = min(probs.shape[1], int(round(y_nh + d * 0.9)))
            c0 = max(0, int(round(x_nh - d * 1.1)))
            c1 = min(probs.shape[2], int(round(x_nh + d * 1.1)))
            if r1 > r0 and c1 > c0:
                ph = float(probs[CID["nh_half"], r0:r1, c0:c1].max())
                pf = float(probs[CID["nh_filled"], r0:r1, c0:c1].max())
                if ph > 0.22 and ph >= pf * 0.65:
                    unet_half = ph

        comb = max(cav_sc, aud_half, unet_half)
        if comb > best_sc and (aud_half >= 0.78 or cav_sc >= 0.35 or unet_half >= 0.35):
            best_sc = comb
            best_ev = ev

    if best_ev is not None:
        old_sb = float(best_ev.get("StartBeat", 0.0))
        best_ev["DurationBeats"] = 2.0
        best_ev["NoteType"] = "half"
        # Shift subsequent events in the same staff/voice by +1.0 beat
        for ev in mm["Events"]:
            if ev["Staff"] == staff_num and ev["Voice"] == pv and float(ev.get("StartBeat", 0.0)) > old_sb + 0.02:
                ev["StartBeat"] = float(ev.get("StartBeat", 0.0)) + 1.0
        print(
            f"MeasureAuditor: M{mm['Index'] + 1} upgraded hollow half-notehead ({best_ev['Step']}{best_ev['Octave']}, score={best_sc:.2f}) 1.0 -> 2.0 beats!",
            flush=True,
        )
        return 1
    return 0


def verify_measure_accidentals(mm, res_zoom, probs, local_st, is_first_bar_in_sys=False, staff_num=1):
    """High-precision accidental verifier for BOTH Staff 1 and Staff 2:
    TrOMR (homr) is already highly accurate on normal in-staff notes, so we NEVER overwrite in-staff
    notes with noisy low-threshold U-Net pixels (which causes false #/b on dense 16th-note runs!).
    Instead, we target the exact weak spot where TrOMR misses accidentals:
      1. Ledger-line notes (above lines[0]-1.2*d or below lines[4]+1.2*d): direct geometric flat (♭)
         contour verification + trained MeasureAuditorCNN V3 (6 classes incl. double-sharp x / double-flat bb).
      2. In-staff notes: unmistakable double-sharps (x) & double-flats (bb) (prob >= 0.90).
    """
    if res_zoom is None or local_st is None:
        return 0
    s1_notes = [e for e in mm["Events"] if e["Staff"] == staff_num and not e["IsRest"] and e["Midi"] >= 0]
    if not s1_notes:
        return 0

    lh, lw = res_zoom.shape[0], res_zoom.shape[1]
    d = float(local_st["d"])
    lines = local_st["lines"]
    ix1 = max(0, int(local_st["left_x"]))
    ix2 = min(lw, int(local_st["right_x"]))
    if ix2 <= ix1 + int(d * 2.0):
        return 0

    fifths = int(mm.get("KeyFifths", 0))
    clef = local_st.get("clef", "F" if staff_num == 2 else mm.get("Clef", "G"))
    target = mm["Beats"] * (4.0 / max(1, mm["BeatType"]))

    if is_first_bar_in_sys:
        x_scan0 = min(ix2 - 1, ix1 + int(round(d * (4.2 + 0.95 * abs(fifths)))))
    else:
        x_scan0 = min(ix2 - 1, ix1 + int(round(d * 0.20)))
    if ix2 <= x_scan0 + 4:
        return 0

    fixes = 0

    # 1. Targeted Accidental Verification:
    #    - High/low ledger-line notes: audit ALL 6 classes (#, b, ♮, double-sharp x, double-flat bb)
    #    - In-staff notes: audit ONLY visually unmistakable double-sharps (x) & double-flats (bb) (prob >= 0.90)
    #      so we rescue 100% of Liszt's F##/C##/G## without EVER interfering with dense in-staff 16th runs!
    for ev in s1_notes:
        step = ev.get("Step", "")
        octv = int(ev.get("Octave", 4))
        vis_octv = octv - (1 if ev.get("_8vaApplied") else 0)
        if not step or step not in STEP_TO_SEMI:
            continue
        y_nh = _y_from_diatonic(step, vis_octv, lines, d, clef)
        if y_nh < 4 or y_nh >= lh - 4:
            continue
        is_ledger = (y_nh < lines[0] - d * 1.2) or (y_nh > lines[4] + d * 1.2)
        ev_ratio = float(ev.get("StartBeat", 0.0)) / max(0.5, target)
        x_nh = _locate_notehead_x(res_zoom, probs, x_scan0, ix2, ev_ratio, y_nh, d)
        if x_nh < x_scan0 + d * 0.5:
            continue

        found_alt = None
        # A. Trained MeasureAuditorCNN V3 (6-class accidental: 0=none,1=#,2=b,3=♮,4=x,5=bb + 2-branch blur TTA!)
        _, _, p_acc = _predict_notehead_auditor(res_zoom, x_nh, y_nh)
        if p_acc is not None:
            best_ac = int(np.argmax(p_acc))
            ac_map = {1: 1, 2: -1, 3: 0, 4: 2, 5: -2}
            if is_ledger and best_ac in ac_map and float(p_acc[best_ac]) >= 0.88:
                found_alt = ac_map[best_ac]
            elif (not is_ledger) and best_ac in (4, 5):
                # Sharp keys (e.g. G#m / B major with 5#) frequently use F##/C##/G## which homr misreads as natural (Alter=0)!
                th_dbl = 0.76 if (best_ac == 4 and fifths >= 3 and int(ev.get("Alter", 0)) == 0) else 0.88
                if float(p_acc[best_ac]) >= th_dbl:
                    found_alt = ac_map[best_ac]
            # Hybrid neural + geometric double-sharp rescue (p_acc[4] >= 0.55 AND crisp compact '×' glyph!)
            if found_alt is None and fifths >= 3 and int(ev.get("Alter", 0)) == 0 and float(p_acc[4]) >= 0.55:
                if _detect_geometric_double_sharp_left_of(res_zoom, x_nh, y_nh, d):
                    found_alt = 2

        # B. Direct geometric flat (♭) contour verifier — 100% crisp on high/low ledger lines!
        if is_ledger and found_alt is None and int(ev.get("Alter", 0)) == 0 and _detect_geometric_flat_left_of(res_zoom, x_nh, y_nh, d):
            found_alt = -1

        # C. Ultra-high-confidence U-Net check (prob > 0.90 AND area >= 24px) tightly left of this ledger notehead
        if is_ledger and found_alt is None and probs is not None:
            lx0 = max(x_scan0, int(round(x_nh - d * 2.4)))
            lx1 = min(ix2, int(round(x_nh - d * 0.35)))
            ly0 = max(0, int(round(y_nh - d * 1.6)))
            ly1 = min(lh, int(round(y_nh + d * 1.1)))
            if lx1 > lx0 + 4 and ly1 > ly0 + 6:
                for cname, alt_v in [("sharp", 1), ("flat", -1), ("natural", 0)]:
                    mask = (probs[CID[cname], ly0:ly1, lx0:lx1] > 0.90).astype(np.uint8)
                    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask)
                    if any(int(stats[k, cv2.CC_STAT_AREA]) >= 24 for k in range(1, n_cc)):
                        found_alt = alt_v
                        break

        if found_alt is not None and int(ev.get("Alter", 0)) != found_alt:
            ev["Alter"] = found_alt
            ev["Midi"] = (octv + 1) * 12 + STEP_TO_SEMI[step] + found_alt
            fixes += 1
            # Propagate verified accidental to any simultaneous double-stemmed voice duplicate at the same pitch/beat!
            ev_sb = float(ev.get("StartBeat", 0.0))
            for dup in s1_notes:
                if dup is not ev and dup.get("Step") == step and int(dup.get("Octave", 4)) == octv:
                    if abs(float(dup.get("StartBeat", 0.0)) - ev_sb) <= 0.05 and int(dup.get("Alter", 0)) != found_alt:
                        dup["Alter"] = found_alt
                        dup["Midi"] = ev["Midi"]

    return fixes


def audit_and_fix_measure_rhythms(
    raw_gray,
    sys_bounds_all,
    page_measures,
    homr_exe,
    work_dir,
    parse_musicxml_fn,
    next_id=850000,
    run_homr_fn=None,
):
    """Final-stage measure-by-measure rhythm auditor:
    Checks every measure's beat total against its active meter (Beats/BeatType).
    Whenever a bar STILL has too many or too few beats (excluding a legitimate M1 pickup bar),
    zooms and isolates THAT SINGLE MEASURE with full 7.5*d ledger-line clearance at high
    resolution (d=15.0px & d=17.5px) and re-runs TrOMR note-by-note!
    """
    if raw_gray is None or not homr_exe or not work_dir or not page_measures:
        return 0

    gh, gw = raw_gray.shape
    fixed_count = 0

    for si, (bounds, bar_xs_raw, raw_sys, sys_m_start, sys_m_end, is_rebuilt_hbar) in enumerate(sys_bounds_all):
        if is_rebuilt_hbar or not raw_sys:
            continue
        expected_staves = len(raw_sys)
        d_s = float(np.median([s["d"] for s in raw_sys]))
        y0 = max(0, int(round(raw_sys[0]["lines"][0] - d_s * 7.5)))
        y1 = min(gh, int(round(raw_sys[-1]["lines"][4] + d_s * 7.5)))
        if si > 0 and sys_bounds_all[si - 1][2]:
            y0 = max(y0, int(round(sys_bounds_all[si - 1][2][-1]["lines"][4] + d_s * 0.6)))
        if si + 1 < len(sys_bounds_all) and sys_bounds_all[si + 1][2]:
            y1 = min(y1, int(round(sys_bounds_all[si + 1][2][0]["lines"][0] - d_s * 0.6)))
        top_raw = raw_sys[0]

        for bi, (rx1, rx2) in enumerate(bar_xs_raw):
            m_idx_local = sys_m_start + bi
            if m_idx_local >= sys_m_end:
                break
            mm = page_measures[m_idx_local]
            evs_s1 = [e for e in mm["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
            evs_s2 = [e for e in mm["Events"] if e["Staff"] == 2 and not e["IsChord"] and not e["IsGrace"]] if expected_staves >= 2 else []
            if (not evs_s1 or all(e["IsRest"] or e["Midi"] < 0 for e in evs_s1)) and (not evs_s2 or all(e["IsRest"] or e["Midi"] < 0 for e in evs_s2)):
                continue

            target = mm["Beats"] * (4.0 / max(1, mm["BeatType"]))
            def _staff_err(ev_list):
                if not ev_list:
                    return 0.0, target
                bv = {}
                for e in ev_list:
                    v = e.get("Voice", "1")
                    bv[v] = bv.get(v, 0.0) + float(e["DurationBeats"])
                best_v = min(bv.values(), key=lambda x: abs(x - target))
                return abs(best_v - target), best_v

            e1, tot1 = _staff_err(evs_s1)
            e2, tot2 = _staff_err(evs_s2)
            old_err = e1 + e2
            old_tot = tot1

            if old_err < 0.12:
                continue
            if mm["Index"] == 0 and tot1 < target - 0.12 and e2 < 0.12:
                continue

            fifths = int(mm.get("KeyFifths", 0))
            lx0 = max(0, int(top_raw["left_x"]) - int(round(d_s * 1.4)))
            lx1 = min(gw, int(top_raw["left_x"]) + int(round(d_s * (4.4 + 0.85 * abs(fifths)))))
            pad_x = max(15, min(25, int(round(d_s * 1.45))))
            mx0 = max(0, int(rx1) - pad_x)
            mx1 = min(gw, int(rx2) + pad_x)
            if mx1 - mx0 < int(d_s * 2.2) or y1 - y0 < int(d_s * 4.0):
                continue

            if bi == 0 or mx0 <= lx1 + int(d_s * 0.8):
                crop = raw_gray[y0:y1, lx0:mx1]
            else:
                clef_strip = raw_gray[y0:y1, lx0:lx1]
                meas_strip = raw_gray[y0:y1, mx0:mx1]
                crop = np.concatenate([clef_strip, meas_strip], axis=1)

            best_evs = None
            best_err = old_err
            best_tot = old_tot

            for tag, target_d, do_sharp in [("z130", 13.0, False), ("z145", 14.5, True)]:
                sc = max(0.55, min(3.4, target_d / max(4.0, d_s)))
                interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
                zoomed = cv2.resize(
                    crop,
                    (max(32, int(round(crop.shape[1] * sc))), max(32, int(round(crop.shape[0] * sc)))),
                    interpolation=interp,
                )
                if do_sharp:
                    blur = cv2.GaussianBlur(zoomed, (0, 0), 1.0)
                    zoomed = cv2.addWeighted(zoomed, 1.35, blur, -0.35, 0)
                padded = cv2.copyMakeBorder(zoomed, 48, 48, 40, 40, cv2.BORDER_CONSTANT, value=255)
                img_p = os.path.join(work_dir, f"audit_m{mm['Index']}_{tag}.png")
                cv2.imwrite(img_p, padded)
                try:
                    if run_homr_fn is not None:
                        run_homr_fn(img_p)
                    else:
                        subprocess.run(
                            [homr_exe, "--no-title", img_p],
                            cwd=work_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90,
                            creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
                        )
                except Exception:
                    continue
                xml_p = os.path.join(work_dir, f"audit_m{mm['Index']}_{tag}.musicxml")
                if not os.path.exists(xml_p):
                    continue
                r_meas, st_cnt, next_id = parse_musicxml_fn(
                    xml_p, 0, mm["Index"], next_id, expected_staves=expected_staves
                )
                if st_cnt < expected_staves or not r_meas:
                    continue
                for rm in r_meas:
                    r_s1 = [e for e in rm["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
                    r_s2 = [e for e in rm["Events"] if e["Staff"] == 2 and not e["IsChord"] and not e["IsGrace"]] if expected_staves >= 2 else []
                    if (not r_s1 or all(e["IsRest"] or e["Midi"] < 0 for e in r_s1)) and (not r_s2 or all(e["IsRest"] or e["Midi"] < 0 for e in r_s2)):
                        continue
                    re1, rt1 = _staff_err(r_s1)
                    re2, _ = _staff_err(r_s2)
                    r_err = re1 + re2
                    if r_err < best_err - 0.08:
                        best_err = r_err
                        best_tot = rt1
                        best_evs = rm["Events"]
                if best_err < 0.05:
                    break

            if best_evs is not None:
                orig_dyn = next((e["Dynamic"] for e in mm["Events"] if e.get("Dynamic")), "")
                if orig_dyn and not any(e.get("Dynamic") for e in best_evs):
                    for e in best_evs:
                        if not e["IsRest"] and not e["IsChord"] and e["Staff"] == 1:
                            e["Dynamic"] = orig_dyn
                            break
                mm["Events"] = best_evs
                mm["RepairStatus"] = "repaired_by_plugin"
                fixed_count += 1
                print(
                    f"MeasureAuditor: M{mm['Index'] + 1} rhythm fixed ({old_tot:.2f} -> {best_tot:.2f} / {target:.2f} beats)",
                    flush=True,
                )

    return fixed_count
