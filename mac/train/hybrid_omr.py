"""Hybrid OMR Pipeline v5.0:
1. High-DPI PDF/Image loading + colored watermark removal
2. homr (Staff-Dewarped Vision Transformer / TrOMR) -> MusicXML for rock-solid pitch, chords, triplets, rhythms
3. Our trained 61-class TinyUNet (omr_unet.pt, 90% acc) -> fuses missing dynamics (mp/mf/p/f), hairpins (< / >), bowings, trills, staccato
4. Music-Theory Validator -> enforces meter consistency (3/4, 2/4, 4/4, 6/8), key/accidental rules, full-bar rests -> ScoreModel JSON
"""
import json, math, os, shutil, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import torch
from neural_omr import (
    load_pages_clean_gray, deskew_gray_if_needed, detect_staves_raw, run_unet_tiled,
    group_into_systems, detect_barlines, align_system_bounds,
    decode_measure, DYN_CLASSES, ART_CLASSES, STEP_TO_SEMI,
)
from train_omr import TinyUNet, NCLS
from render_data import CID
import music_mark_detectors as mmd
import symbol_verifier_plugin as svp
import measure_auditor_plugin as maplug
import omr_v2_plugins as v2p

HERE = os.path.dirname(os.path.abspath(__file__))


def find_homr_exe():
    import site
    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    cands = [
        os.path.join(py_dir, "homr.exe"),                  # .venv\Scripts\pythonw.exe -> .venv\Scripts\homr.exe!
        os.path.join(py_dir, "Scripts", "homr.exe"),       # Python312\python.exe -> Python312\Scripts\homr.exe
        os.path.join(py_dir, "homr"),
        os.path.join(py_dir, "bin", "homr"),
    ]
    try:
        ub = site.getuserbase()
        if ub:
            cands.append(os.path.join(ub, "Scripts", "homr.exe"))
            ver = f"Python{sys.version_info.major}{sys.version_info.minor}"
            cands.append(os.path.join(ub, ver, "Scripts", "homr.exe"))
    except Exception:
        pass
    for cand in cands:
        if os.path.isfile(cand):
            return cand
    found = shutil.which("homr")
    return found or ""


_HOMR_INPROC = None
_HOMR_WEIGHTS_READY = False


def ensure_homr_weights(use_gpu=False):
    """Ensure homr's 3 ONNX model files exist before running inference.
    Uses fast China GitHub mirrors first so new PCs never stall or time out on github.com."""
    global _HOMR_WEIGHTS_READY
    if _HOMR_WEIGHTS_READY:
        return True
    try:
        import urllib.request, zipfile
        import homr.main as _hm
        models = [_hm.segnet_path_onnx_fp16 if use_gpu else _hm.segnet_path_onnx]
        if use_gpu:
            models.append(_hm.default_config.filepaths.encoder_path_fp16)
            models.append(_hm.default_config.filepaths.decoder_path_fp16)
        else:
            models.append(_hm.default_config.filepaths.encoder_path)
            models.append(_hm.default_config.filepaths.decoder_path)
        sr_path = getattr(_hm.default_config.filepaths, "staff_relations_path", None)
        if sr_path:
            models.append(sr_path)
        missing = [m for m in models if not os.path.exists(m)]
        if not missing:
            _HOMR_WEIGHTS_READY = True
            return True
        orig_base = "https://github.com/liebharc/homr/releases/download/onnx_checkpoints/"
        mirrors = [
            "https://ghfast.top/" + orig_base,
            "https://gh-proxy.com/" + orig_base,
            orig_base,
        ]
        for model_path in missing:
            base_name = os.path.basename(model_path).split(".")[0]
            zip_name = base_name + ".zip"
            dest_dir = os.path.dirname(model_path)
            os.makedirs(dest_dir, exist_ok=True)
            tmp_zip = os.path.join(dest_dir, zip_name + ".part")
            ok = False
            for base_url in mirrors:
                url = base_url + zip_name
                try:
                    print(f"[Nota OMR] Downloading {base_name} from {base_url}...", flush=True)
                    req = urllib.request.Request(url, headers={"User-Agent": "Nota/2.0"})
                    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_zip, "wb") as out:
                        while True:
                            chunk = resp.read(262144)
                            if not chunk:
                                break
                            out.write(chunk)
                    if os.path.getsize(tmp_zip) > 5 * 1024 * 1024:
                        with zipfile.ZipFile(tmp_zip, "r") as zf:
                            zf.extractall(dest_dir)
                        if os.path.exists(model_path):
                            ok = True
                            print(f"[Nota OMR] Ready: {base_name}", flush=True)
                            break
                except Exception as e:
                    print(f"[Nota OMR] Mirror failed ({base_url}): {e}", flush=True)
                finally:
                    try:
                        if os.path.exists(tmp_zip):
                            os.remove(tmp_zip)
                    except Exception:
                        pass
            if not ok:
                # Final fallback to homr's own downloader
                _hm.download_weights(use_gpu, use_gpu, False)
        _HOMR_WEIGHTS_READY = all(os.path.exists(m) for m in models)
        return _HOMR_WEIGHTS_READY
    except Exception as e:
        print(f"[Nota OMR] ensure_homr_weights warning: {e}", flush=True)
        return False


def run_homr_image(img_path, homr_exe="", work_dir=None, timeout=240):
    """Run TrOMR/homr directly in-process (keeping ONNX/SegNet/TrOMR hot in RAM -> 3x-5x faster!)
    with automatic weight download and generous fallback timeout if needed."""
    global _HOMR_INPROC
    if _HOMR_INPROC is None:
        try:
            import homr.main as _hm
            _use_gpu = bool(torch.cuda.is_available())
            ensure_homr_weights(_use_gpu)
            cfg = _hm.ProcessingConfig(
                enable_debug=False,
                enable_cache=False,
                write_staff_positions=False,
                read_staff_positions=False,
                selected_staff=-1,
                transformer_use_gpu=_use_gpu,
                segnet_use_gpu=_use_gpu,
                coreml_encoder=False,
                title_detection=False,
            )
            xml_args = _hm.XmlGeneratorArguments(large_page=False, metronome=None, tempo=None)
            _HOMR_INPROC = (_hm.process_image, cfg, xml_args)
        except Exception:
            _HOMR_INPROC = False

    if _HOMR_INPROC:
        fn, cfg, xml_args = _HOMR_INPROC
        try:
            ensure_homr_weights(cfg.segnet_use_gpu)
            import io, contextlib
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                fn(img_path, cfg, xml_args)
            return True
        except Exception as e:
            msg_l = str(e).lower()
            print(f"[Nota OMR] in-process homr fallback: {e}", flush=True)
            # If TrOMR/SegNet itself confirms the crop has no staffs or no noteheads/clefs,
            # spawning a separate homr.exe subprocess on the identical image will only waste 2-3s!
            if "no staffs found" in msg_l or "no noteheads" in msg_l or "no clefs" in msg_l:
                return False

    if homr_exe:
        subprocess.run(
            [homr_exe, "--no-title", img_path],
            cwd=work_dir or os.path.dirname(img_path),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
            creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
        )
        return True
    # Final fallback: invoke homr via current Python interpreter directly (never depends on homr.exe!)
    subprocess.run(
        [sys.executable, "-c", "import sys; from homr.main import main; sys.argv=['homr','--no-title',sys.argv[1]]; main()", img_path],
        cwd=work_dir or os.path.dirname(img_path),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
        creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
    )
    return True


def clean_polyphonic_voices_in_measure(mm):
    """Eliminate redundant double-stemmed ghost voices on a single staff (e.g. Liszt/Chopin notation where
    melody notes inside a 16th-note figure have an extra 8th stem -> homr emits Voice 1 with incomplete/duplicate
    notes alongside complete Voice 2!). Also strictly normalize StartBeat per (Staff, Voice)."""
    events = mm.get("Events") or []
    if not events:
        return
    cap = float(mm.get("Beats", 4)) * (4.0 / max(1, int(mm.get("BeatType", 4))))

    # Group events by Staff -> Voice
    staves = sorted({int(e.get("Staff", 1)) for e in events})
    kept_events = []
    for st in staves:
        st_evs = [e for e in events if int(e.get("Staff", 1)) == st]
        graces = [e for e in st_evs if e.get("IsGrace")]
        non_graces = [e for e in st_evs if not e.get("IsGrace")]

        by_v = {}
        for e in non_graces:
            v = str(e.get("Voice", "1"))
            by_v.setdefault(v, []).append(e)

        if len(by_v) >= 2:
            # Rank voices by rhythmic completeness (closest to cap) then note density
            def _v_rank(vk):
                anchors = [x for x in by_v[vk] if not x.get("IsChord")]
                tot = sum(float(x.get("DurationBeats", 0.0)) for x in anchors)
                real_n = sum(1 for x in anchors if not x.get("IsRest") and x.get("Midi", -1) >= 0)
                return (abs(tot - cap), -real_n)

            ranked = sorted(by_v.keys(), key=_v_rank)
            v_main = ranked[0]
            main_notes = [
                (float(x.get("StartBeat", 0.0)), int(x.get("Midi", -1)))
                for x in by_v[v_main]
                if not x.get("IsRest") and x.get("Midi", -1) >= 0
            ]

            drop_vs = set()
            for vk in ranked[1:]:
                v_notes = [x for x in by_v[vk] if not x.get("IsRest") and x.get("Midi", -1) >= 0]
                if not v_notes:
                    # Pure rest duplicate voice -> drop
                    drop_vs.add(vk)
                    continue
                v_tot = sum(float(x.get("DurationBeats", 0.0)) for x in by_v[vk] if not x.get("IsChord"))
                # Only drop secondary voice if it is rhythmically incomplete (ghost double-stem fragment) AND duplicates main voice;
                # preserve genuine complete polyphonic voices (Bach fugues, choral parts, piano inner melodies)!
                if main_notes and abs(v_tot - cap) > 0.35:
                    dup_hits = 0
                    for vn in v_notes:
                        sb = float(vn.get("StartBeat", 0.0))
                        md = int(vn.get("Midi", -1))
                        if any(abs(msb - sb) <= 0.12 and (mmd_ == md or abs(mmd_ - md) == 12) for msb, mmd_ in main_notes):
                            dup_hits += 1
                    if dup_hits / float(len(v_notes)) >= 0.65:
                        drop_vs.add(vk)

            for dv in drop_vs:
                by_v.pop(dv, None)

            # Re-label remaining single voice cleanly to "1" (Staff 1) or "5" (Staff 2)
            if len(by_v) == 1:
                only_k = next(iter(by_v.keys()))
                std_v = "1" if st == 1 else "5"
                for x in by_v[only_k]:
                    x["Voice"] = std_v
                by_v = {std_v: by_v[only_k]}

        # Re-normalize sequential StartBeat per remaining voice (chords inherit their anchor's StartBeat)
        for vk, vevs in by_v.items():
            cur_sb = 0.0
            last_anchor_sb = 0.0
            last_anchor_dur = 0.5
            for x in vevs:
                if x.get("IsChord"):
                    x["StartBeat"] = round(last_anchor_sb, 5)
                    x["DurationBeats"] = last_anchor_dur
                else:
                    d_b = max(0.0625, float(x.get("DurationBeats", 0.5)))
                    x["StartBeat"] = round(cur_sb, 5)
                    x["DurationBeats"] = round(d_b, 5)
                    last_anchor_sb = cur_sb
                    last_anchor_dur = x["DurationBeats"]
                    cur_sb += d_b
            kept_events.extend(vevs)
        kept_events.extend(graces)

    mm["Events"] = kept_events


def enforce_measure_rhythm_integrity(mm, is_first_measure=False):
    """Strict music-theory rhythm quantizer & beat-sum enforcer for BOTH Staff 1 and Staff 2.
    Fixes exact 2x/0.5x beam-level misreads, trims spurious over-full dots/rests, and pads genuine
    missing trailing rests so EVERY measure sums cleanly to its meter capacity (zero MIDI overlap/truncation!)."""
    events = mm.get("Events") or []
    if not events:
        return
    cap = float(mm.get("Beats", 4)) * (4.0 / max(1, int(mm.get("BeatType", 4))))
    if cap <= 0.25:
        return

    staves = sorted({int(e.get("Staff", 1)) for e in events})
    next_pad_id = 960000 + int(mm.get("Index", 0)) * 20
    new_events = []

    for st in staves:
        st_evs = [e for e in events if int(e.get("Staff", 1)) == st]
        graces = [e for e in st_evs if e.get("IsGrace")]
        by_v = {}
        for e in st_evs:
            if not e.get("IsGrace"):
                by_v.setdefault(str(e.get("Voice", "1")), []).append(e)

        for vk, vevs in by_v.items():
            anchors = [e for e in vevs if not e.get("IsChord")]
            if not anchors:
                new_events.extend(vevs)
                continue
            tot = sum(float(e.get("DurationBeats", 0.0)) for e in anchors)
            # Respect legitimate pickup bar on Measure 1
            if is_first_measure and tot < cap - 0.10:
                new_events.extend(vevs)
                continue

            # Case 1: Exact 2x or 0.5x beam-level misread (e.g. 6.0 instead of 3.0 in 6/8 when 16ths read as 8ths)
            if len(anchors) >= 4 and abs(tot - 2.0 * cap) <= 0.12:
                for e in vevs:
                    e["DurationBeats"] = round(max(0.0625, float(e["DurationBeats"]) * 0.5), 5)
                tot = sum(float(e["DurationBeats"]) for e in anchors)
            elif len(anchors) >= 4 and abs(tot - 0.5 * cap) <= 0.12 and all(not e.get("IsRest") for e in anchors):
                for e in vevs:
                    e["DurationBeats"] = round(float(e["DurationBeats"]) * 2.0, 5)
                tot = sum(float(e["DurationBeats"]) for e in anchors)

            # Case 2: Over-full measure (tot > cap + 0.08)
            excess = tot - cap
            if excess > 0.08:
                # 2a. Strip spurious augmentation dots (often staccato dots!) that match excess
                for e in anchors:
                    if excess <= 0.08:
                        break
                    if e.get("Dots", 0) > 0 and not e.get("IsRest"):
                        d_old = float(e["DurationBeats"])
                        d_base = round(d_old / 1.5, 5)
                        saved = d_old - d_base
                        if saved <= excess + 0.06:
                            e["DurationBeats"] = d_base
                            e["Dots"] = 0
                            excess -= saved
                # 2b. Trim or drop excess trailing rests
                while excess > 0.08 and len(anchors) >= 2 and anchors[-1].get("IsRest"):
                    r_ev = anchors[-1]
                    rd = float(r_ev["DurationBeats"])
                    if rd <= excess + 0.06:
                        vevs.remove(r_ev)
                        anchors.pop()
                        excess -= rd
                    else:
                        r_ev["DurationBeats"] = round(max(0.25, rd - excess), 5)
                        excess = 0.0
                # 2c. Halve outlier long notes inside a fast run if still over-full (down to 32nd/64th-note!)
                if excess > 0.05:
                    for e in reversed(anchors):
                        if excess <= 0.05:
                            break
                        d_old = float(e["DurationBeats"])
                        if d_old >= 0.12 and (d_old * 0.5) <= excess + 0.03:
                            e["DurationBeats"] = round(d_old * 0.5, 5)
                            excess -= d_old * 0.5
                # 2d. Final micro-trim on dense 32nd/64th runs if tiny residual excess (0.05..0.50) remains
                if 0.05 < excess <= 0.55 and len(anchors) >= 4:
                    for e in reversed(anchors):
                        if excess <= 0.05:
                            break
                        d_old = float(e["DurationBeats"])
                        take = min(excess, max(0.0, d_old - 0.0625))
                        if take > 0.02:
                            e["DurationBeats"] = round(d_old - take, 5)
                            excess -= take

            # Case 3: Under-full measure (tot < cap - 0.06) -> pad clean trailing rest(s) on 64th-note grid to exact cap!
            tot = sum(float(e.get("DurationBeats", 0.0)) for e in anchors)
            deficit = cap - tot
            if 0.06 < deficit <= cap - 0.12:
                rem = round(deficit * 16.0) / 16.0
                while rem >= 0.06:
                    for cand in (2.0, 1.5, 1.0, 0.5, 0.25, 0.125, 0.0625):
                        if cand <= rem + 0.008:
                            r_pad = {
                                "Id": next_pad_id, "Staff": st, "Voice": vk,
                                "StartBeat": 0.0, "DurationBeats": cand,
                                "IsRest": True, "IsMeasureRest": False, "IsChord": False, "IsGrace": False,
                                "Step": "", "Alter": 0, "Octave": 4, "Midi": -1,
                                "NoteType": "half" if cand >= 2.0 else ("quarter" if cand >= 1.0 else ("eighth" if cand >= 0.5 else ("16th" if cand >= 0.25 else "32nd"))),
                                "Dots": 1 if abs(cand - 1.5) < 0.02 else 0,
                                "TupletActual": 0, "TupletNormal": 0, "TupletAction": "",
                                "BeamGroupId": 0, "TieStart": False, "TieStop": False, "SlurStart": False, "SlurStop": False,
                                "Articulations": "", "Lyric": "", "Dynamic": "", "ExpressionText": "",
                            }
                            next_pad_id += 1
                            vevs.append(r_pad)
                            anchors.append(r_pad)
                            rem = round((rem - cand) * 16.0) / 16.0
                            break

            # Final sequential StartBeat sync
            cur_sb = 0.0
            last_sb = 0.0
            last_dur = 0.5
            for e in vevs:
                if e.get("IsChord"):
                    e["StartBeat"] = round(last_sb, 5)
                    e["DurationBeats"] = last_dur
                else:
                    e["StartBeat"] = round(cur_sb, 5)
                    last_sb = cur_sb
                    last_dur = float(e["DurationBeats"])
                    cur_sb += last_dur
            new_events.extend(vevs)
        new_events.extend(graces)

    mm["Events"] = new_events


def darken_light_staff_ink(gray):
    """Boost contrast on light-gray anti-aliased staff lines so homr & U-Net see every single line sharply."""
    out = gray.copy()
    mask = out < 245
    boosted = np.clip((out.astype(np.float32) - 245.0) * 1.65 + 245.0, 0, 255).astype(np.uint8)
    out[mask] = boosted[mask]
    return out


def merge_parts_if_split(measures_out, parts_xml, page_idx, g_meas_start, next_id):
    """If homr split a 2-staff Piano Grand Staff into 2 separate <part>s, merge P2 into Staff=2 of P1's measures!"""
    if len(parts_xml) < 2:
        return measures_out, 1, next_id
    # Parse P2 measures into staff=2 and merge into measures_out by measure index
    p2_meas = parts_xml[1].findall("measure")
    # Build a synthetic single-part wrapper to reuse parse logic
    return measures_out, 2, next_id


def parse_single_part_xml(part_el, staff_override, page_idx, g_meas_start, next_id_start):
    staves_count = 1
    measures_out = []
    next_id = next_id_start
    beam_seq = (page_idx + 1) * 5000 + (staff_override * 500)

    cur_div = 1
    cur_beats = 4
    cur_bt = 4
    cur_fifths = 0
    cur_clef = "F" if staff_override == 2 else "G"
    cur_clef_by_staff = {1: "G", 2: "F" if staff_override == 2 else "F"}
    active_beam = {}

    for m_idx, m_el in enumerate(part_el.findall("measure")):
        mm = {
            "Index": g_meas_start + m_idx,
            "Number": str(g_meas_start + m_idx + 1),
            "NewSystem": (m_idx == 0 and g_meas_start > 0),
            "NewPage": (m_idx == 0 and page_idx > 0),
            "HasKeyChange": (g_meas_start + m_idx == 0),
            "KeyFifths": cur_fifths,
            "KeyMode": "major",
            "HasTimeChange": (g_meas_start + m_idx == 0),
            "Beats": cur_beats,
            "BeatType": cur_bt,
            "Divisions": cur_div,
            "TempoBpm": 0.0,
            "TempoText": "",
            "RehearsalMark": "",
            "Volta": "",
            "Clef": cur_clef,
            "Hairpin": "",
            "MultiMeasureRestCount": 0,
            "LeftBarline": "",
            "RightBarline": "",
            "Events": [],
        }

        cur_tick = 0.0
        prev_start_tick = 0.0
        pending_dyn = {}
        pending_expr = {}

        for ch in list(m_el):
            tag = ch.tag
            if tag == "print":
                if ch.get("new-system") == "yes":
                    mm["NewSystem"] = True
                if ch.get("new-page") == "yes":
                    mm["NewPage"] = True
            elif tag == "attributes":
                d_el = ch.find("divisions")
                if d_el is not None and d_el.text:
                    try:
                        v = int(d_el.text.strip())
                        if v > 0:
                            cur_div = v
                            mm["Divisions"] = cur_div
                    except ValueError:
                        pass
                st_el = ch.find("staves")
                if st_el is not None and st_el.text:
                    try:
                        sv = int(st_el.text.strip())
                        if sv > staves_count:
                            staves_count = sv
                    except ValueError:
                        pass
                k_el = ch.find("key")
                if k_el is not None:
                    f_el = k_el.find("fifths")
                    if f_el is not None and f_el.text:
                        try:
                            cur_fifths = int(f_el.text.strip())
                            mm["KeyFifths"] = cur_fifths
                            mm["HasKeyChange"] = True
                        except ValueError:
                            pass
                t_el = ch.find("time")
                if t_el is not None:
                    ts_sym = (t_el.get("symbol") or "").strip().lower()
                    b_el, bt_el = t_el.find("beats"), t_el.find("beat-type")
                    if b_el is not None and bt_el is not None and b_el.text and bt_el.text:
                        try:
                            cur_beats = int(b_el.text.strip())
                            cur_bt = int(bt_el.text.strip())
                            if ts_sym == "cut" and cur_beats == 4 and cur_bt == 4:
                                cur_beats, cur_bt = 2, 2
                            mm["Beats"] = cur_beats
                            mm["BeatType"] = cur_bt
                            mm["HasTimeChange"] = True
                        except ValueError:
                            pass
                    elif ts_sym == "cut":
                        cur_beats, cur_bt = 2, 2
                        mm["Beats"], mm["BeatType"], mm["HasTimeChange"] = 2, 2, True
                    elif ts_sym == "common":
                        cur_beats, cur_bt = 4, 4
                        mm["Beats"], mm["BeatType"], mm["HasTimeChange"] = 4, 4, True
                for c_el in ch.findall("clef"):
                    c_num_raw = c_el.get("number")
                    c_st = 2 if (c_num_raw == "2" or staff_override == 2) else 1
                    s_el = c_el.find("sign")
                    if s_el is not None and s_el.text:
                        new_clef = s_el.text.strip().upper()
                        cur_clef_by_staff[c_st] = new_clef
                        if c_st == 1 or staff_override == 2:
                            cur_clef = new_clef
                            mm["Clef"] = cur_clef
                        if c_st == 2:
                            mm["LeftClef"] = new_clef
                        mm["HasClefChange"] = True
            elif tag == "direction":
                st_num = staff_override if staff_override > 0 else 1
                st_e = ch.find("staff")
                if st_e is not None and st_e.text and staff_override == 0:
                    try:
                        st_num = int(st_e.text.strip())
                    except ValueError:
                        pass
                sd = ch.find("sound")
                if sd is not None and sd.get("tempo"):
                    try:
                        mm["TempoBpm"] = float(sd.get("tempo"))
                    except ValueError:
                        pass
                dt = ch.find("direction-type")
                if dt is not None:
                    dyn = dt.find("dynamics")
                    if dyn is not None and len(list(dyn)):
                        pending_dyn[st_num] = list(dyn)[0].tag.lower()
                    w_el = dt.find("wedge")
                    if w_el is not None:
                        wt = (w_el.get("type") or "").lower()
                        if wt == "crescendo":
                            mm["Hairpin"] = "cresc"
                        elif wt == "diminuendo":
                            mm["Hairpin"] = "dim"
                    reh = dt.find("rehearsal")
                    if reh is not None and reh.text:
                        mm["RehearsalMark"] = reh.text.strip()
                    wds = dt.find("words")
                    if wds is not None and wds.text:
                        pending_expr[st_num] = wds.text.strip()
                    if dt.find("segno") is not None:
                        mm["TempoText"] = (mm["TempoText"] + " 𝄋").strip()
                    if dt.find("coda") is not None:
                        mm["TempoText"] = (mm["TempoText"] + " 𝄌").strip()
            elif tag == "backup":
                du = ch.find("duration")
                if du is not None and du.text:
                    cur_tick = max(0.0, cur_tick - float(du.text))
            elif tag == "forward":
                du = ch.find("duration")
                if du is not None and du.text:
                    cur_tick += float(du.text)
            elif tag == "barline":
                loc = (ch.get("location") or "right").lower()
                bs = (ch.findtext("bar-style") or "").lower()
                rep = ch.find("repeat")
                rdir = (rep.get("direction") or "").lower() if rep is not None else ""
                end = ch.find("ending")
                if end is not None and end.get("type") == "start" and end.get("number"):
                    mm["Volta"] = end.get("number") + "."
                code = ""
                if rdir == "forward":
                    code = "repeat-start"
                elif rdir == "backward":
                    code = "repeat-end"
                elif bs == "light-heavy":
                    code = "final"
                elif bs == "light-light":
                    code = "double"
                # Forward repeat (||:) is ALWAYS on the LEFT barline of the measure;
                # Backward repeat (:||) is ALWAYS on the RIGHT barline of the measure!
                if code == "repeat-start":
                    mm["LeftBarline"] = code
                elif code == "repeat-end":
                    mm["RightBarline"] = code
                elif loc == "left":
                    mm["LeftBarline"] = code
                else:
                    mm["RightBarline"] = code
            elif tag == "note":
                is_grace = ch.find("grace") is not None
                is_chord = ch.find("chord") is not None
                rest_el = ch.find("rest")
                is_rest = rest_el is not None
                dur_ticks = 0.0 if is_grace else float(ch.findtext("duration") or "0")
                start_tick = prev_start_tick if is_chord else cur_tick

                st_num = staff_override if staff_override > 0 else int(ch.findtext("staff") or "1")
                if st_num > staves_count:
                    staves_count = st_num
                voice = (ch.findtext("voice") or ("1" if st_num == 1 else "5")).strip()
                if staff_override == 2:
                    voice = "5"
                ntype = (ch.findtext("type") or "").strip().lower()
                dots = len(ch.findall("dot"))

                step, alter, octave, midi = "", 0, 4, -1
                if not is_rest:
                    p_el = ch.find("pitch")
                    if p_el is not None:
                        step = (p_el.findtext("step") or "").strip().upper()
                        raw_alter = p_el.findtext("alter")
                        acc_txt = (ch.findtext("accidental") or "").strip().lower()
                        if raw_alter is not None and raw_alter.strip() != "":
                            alter = int(float(raw_alter))
                        elif acc_txt in ("double-sharp", "sharp-sharp", "x"):
                            alter = 2
                        elif acc_txt in ("flat-flat", "double-flat"):
                            alter = -2
                        elif acc_txt == "sharp":
                            alter = 1
                        elif acc_txt == "flat":
                            alter = -1
                        else:
                            alter = 0
                        # Cross-check: explicit double-sharp accidental overrides missing/wrong alter=0
                        if alter == 0 and acc_txt in ("double-sharp", "sharp-sharp", "x"):
                            alter = 2
                        elif alter == 0 and acc_txt in ("flat-flat", "double-flat"):
                            alter = -2
                        octave = int(p_el.findtext("octave") or "4")
                        if step in STEP_TO_SEMI:
                            midi = (octave + 1) * 12 + STEP_TO_SEMI[step] + alter

                bg_id = 0
                b_el = ch.find("beam")
                if b_el is not None and b_el.text and not is_chord:
                    bv = b_el.text.strip().lower()
                    bk = (st_num, voice)
                    if bv == "begin":
                        beam_seq += 1
                        active_beam[bk] = beam_seq
                        bg_id = beam_seq
                    elif bv == "continue":
                        if bk not in active_beam or active_beam[bk] == 0:
                            beam_seq += 1
                            active_beam[bk] = beam_seq
                        bg_id = active_beam[bk]
                    elif bv == "end":
                        bg_id = active_beam.get(bk, 0)
                        active_beam[bk] = 0

                t_act, t_norm, t_action = 0, 0, ""
                tm_el = ch.find("time-modification")
                if tm_el is not None:
                    t_act = int(tm_el.findtext("actual-notes") or "0")
                    t_norm = int(tm_el.findtext("normal-notes") or "0")

                tie_s = any((t.get("type") or "").lower() == "start" for t in ch.findall("tie"))
                tie_e = any((t.get("type") or "").lower() == "stop" for t in ch.findall("tie"))
                slur_s, slur_e = False, False
                arts = []
                not_el = ch.find("notations")
                if not_el is not None:
                    for td in not_el.findall("tied"):
                        if (td.get("type") or "").lower() == "start":
                            tie_s = True
                        if (td.get("type") or "").lower() == "stop":
                            tie_e = True
                    for sl in not_el.findall("slur"):
                        if (sl.get("type") or "").lower() == "start":
                            slur_s = True
                        if (sl.get("type") or "").lower() == "stop":
                            slur_e = True
                    for tp in not_el.findall("tuplet"):
                        if tp.get("type") in ("start", "stop"):
                            t_action = tp.get("type")
                    if not_el.find("fermata") is not None:
                        arts.append("fermata")
                    art_el = not_el.find("articulations")
                    if art_el is not None:
                        for ae in list(art_el):
                            arts.append(ae.tag.lower())
                    tech_el = not_el.find("technical")
                    if tech_el is not None:
                        for te in list(tech_el):
                            if te.tag.lower() in ("up-bow", "down-bow"):
                                arts.append(te.tag.lower())
                    orn_el = not_el.find("ornaments")
                    if orn_el is not None:
                        if orn_el.find("tremolo") is not None:
                            arts.append("tremolo")
                        if orn_el.find("trill-mark") is not None:
                            arts.append("trill")

                lyric = ""
                ly_el = ch.find("lyric")
                if ly_el is not None:
                    lyric = (ly_el.findtext("text") or "").strip()

                dyn_val = ""
                if not is_chord and st_num in pending_dyn:
                    dyn_val = pending_dyn.pop(st_num)
                expr_val = ""
                if not is_chord and st_num in pending_expr:
                    expr_val = pending_expr.pop(st_num)

                if is_rest or midi < 0:
                    is_rest = True
                    arts = []
                    dyn_val = ""
                ev = {
                    "Id": next_id, "Staff": st_num, "Voice": voice,
                    "StartBeat": start_tick / max(1.0, float(cur_div)),
                    "DurationBeats": dur_ticks / max(1.0, float(cur_div)),
                    "IsRest": is_rest,
                    "IsMeasureRest": bool(is_rest and (rest_el.get("measure") == "yes" or ntype == "whole")),
                    "IsChord": is_chord, "IsGrace": is_grace,
                    "Step": step, "Alter": alter, "Octave": octave, "Midi": midi,
                    "NoteType": ntype, "Dots": dots,
                    "TupletActual": t_act, "TupletNormal": t_norm, "TupletAction": t_action,
                    "BeamGroupId": bg_id, "TieStart": tie_s, "TieStop": tie_e,
                    "SlurStart": slur_s, "SlurStop": slur_e,
                    "Articulations": ",".join(arts), "Lyric": lyric,
                    "Dynamic": dyn_val, "ExpressionText": expr_val,
                }
                next_id += 1
                mm["Events"].append(ev)

                if not is_chord and not is_grace:
                    prev_start_tick = start_tick
                    cur_tick += dur_ticks

        measures_out.append(mm)

    # Fix homr phantom clef-only measure before an opening '||:' repeat-start barline!
    # When measure 0 of a system has ZERO real notes and measure 1 starts with LeftBarline == 'repeat-start',
    # measure 0 is always the clef+key strip before '||:' -> merge its attributes into measure 1 and drop the phantom bar!
    if len(measures_out) >= 2:
        m0, m1 = measures_out[0], measures_out[1]
        m0_notes = [e for e in m0["Events"] if not e["IsRest"] and e["Midi"] >= 0]
        if len(m0_notes) == 0 and m1.get("LeftBarline") == "repeat-start":
            m1["KeyFifths"] = m0["KeyFifths"]
            m1["Beats"] = m0["Beats"]
            m1["BeatType"] = m0["BeatType"]
            m1["Clef"] = m0["Clef"]
            m1["NewSystem"] = m0["NewSystem"]
            m1["NewPage"] = m0["NewPage"]
            measures_out.pop(0)
            for idx_fix, m_fix in enumerate(measures_out):
                m_fix["Index"] = g_meas_start + idx_fix
                m_fix["Number"] = str(g_meas_start + idx_fix + 1)

    return measures_out, staves_count, next_id


def parse_musicxml_to_measures(xml_path, page_idx, g_meas_start, next_id_start, expected_staves=1):
    """Parse homr-generated MusicXML, automatically merging 2-staff grand staves even if homr emits 2 <part>s or sequential lines!"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    parts_xml = root.findall("part")
    if not parts_xml:
        return [], 1, next_id_start

    m1, st_cnt, next_id = parse_single_part_xml(parts_xml[0], 0, page_idx, g_meas_start, next_id_start)

    # If the cropped system has only 1 staff (e.g. Violin/Flute/Erhu solo), never hallucinate a 2nd staff!
    if expected_staves == 1:
        for mm in m1:
            for ev in mm["Events"]:
                ev["Staff"] = 1
        return m1, 1, next_id

    # Case A: homr emitted 2 <part>s for Treble + Bass -> merge P2 into Staff=2 of P1!
    if len(parts_xml) >= 2 and st_cnt == 1:
        m2, _, next_id = parse_single_part_xml(parts_xml[1], 2, page_idx, g_meas_start, next_id)
        for i in range(min(len(m1), len(m2))):
            m1[i]["Events"].extend(m2[i]["Events"])
        st_cnt = 2

    # Case B: Single-system 2-staff Piano Grand Staff where homr placed Staff 2 sequentially AFTER Staff 1 in 1 part!
    elif expected_staves == 2 and st_cnt == 1 and len(m1) >= 2 and len(m1) % 2 == 0:
        half = len(m1) // 2
        # Check if second half is predominantly lower-octave bass notes (median MIDI < first half by >= 9 semitones)
        top_midis = [e["Midi"] for m in m1[:half] for e in m["Events"] if not e["IsRest"] and e["Midi"] >= 0]
        bot_midis = [e["Midi"] for m in m1[half:] for e in m["Events"] if not e["IsRest"] and e["Midi"] >= 0]
        if top_midis and bot_midis and (np.median(top_midis) - np.median(bot_midis) >= 8):
            for i in range(half):
                for e in m1[half + i]["Events"]:
                    e["Staff"] = 2
                    e["Voice"] = "5"
                m1[i]["Events"].extend(m1[half + i]["Events"])
            m1 = m1[:half]
            st_cnt = 2

    for mm_c in m1:
        clean_polyphonic_voices_in_measure(mm_c)
    return m1, st_cnt, next_id


def run_zoomed_measure_tta(gray, raw_st, rx1, rx2, model, prev_sys_bot=None, next_sys_top=None, clef="G"):
    """Crop a single measure from the high-DPI raw image (including up to 5 ledger lines above/below!),
    zoom & sharpen, and run 2-scale TTA U-Net inference."""
    h, w = gray.shape
    d_raw = raw_st["d"]
    pad_x = max(8, int(round(d_raw * 1.2)))
    y0 = max(0, int(round(raw_st["lines"][0] - d_raw * 7.5)))
    y1 = min(h, int(round(raw_st["lines"][4] + d_raw * 7.5)))
    if prev_sys_bot is not None:
        y0 = max(y0, int(round(prev_sys_bot + d_raw * 0.6)))
    if next_sys_top is not None:
        y1 = min(y1, int(round(next_sys_top - d_raw * 0.6)))
    if y1 <= y0 + 16:
        y0 = max(0, int(round(raw_st["lines"][0] - d_raw * 5.8)))
        y1 = min(h, int(round(raw_st["lines"][4] + d_raw * 6.5)))
    x0 = max(0, rx1 - pad_x)
    x1 = min(w, rx2 + pad_x)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, None, None

    crop = gray[y0:y1, x0:x1]
    # Unsharp mask on zoomed crop for razor-sharp noteheads/stems/dots/accidentals
    blur = cv2.GaussianBlur(crop, (0, 0), 1.0)
    sharp = cv2.addWeighted(crop, 1.35, blur, -0.35, 0)

    # Fast single-scale on CPU (2x faster with Batch=16 U-Net), 2-scale TTA when GPU is available
    res1, p1, sc1 = run_unet_tiled(sharp, model, d_raw, tile=256, stride=192)
    if torch.cuda.is_available():
        _, p2_raw, _ = run_unet_tiled(sharp, model, d_raw * 0.94, tile=256, stride=192)
        p2 = np.stack([cv2.resize(p2_raw[c], (p1.shape[2], p1.shape[1]), interpolation=cv2.INTER_LINEAR) for c in range(NCLS)], axis=0)
        probs = 0.55 * p1 + 0.45 * p2
    else:
        probs = p1

    local_st = {
        "lines": [(ly - y0) * sc1 for ly in raw_st["lines"]],
        "d": d_raw * sc1,
        "left_x": int(round((rx1 - x0) * sc1)),
        "right_x": int(round((rx2 - x0) * sc1)),
        "clef": clef or "G",
    }
    return res1, probs, local_st


def _retry_single_measure_with_homr(homr_exe, work_dir, raw_gray, top_raw, rx1, rx2, mm, next_id, staff_num=1):
    """When homr dropped all notes in a measure (returning rest-only) while zoomed U-Net detects real noteheads,
    use V2 Overlap Padding (15-25px) + Virtual Header Prepending (clef+key strip) at d=14.0px and re-run TrOMR!
    """
    if not work_dir or raw_gray is None:
        return None, next_id
    try:
        padded, _ = v2p.build_padded_measure_with_header(raw_gray, top_raw, rx1, rx2, target_d=14.0)
        if padded is None:
            return None, next_id
        img_p = os.path.join(work_dir, f"retry_m{mm['Index']}_s{staff_num}.png")
        cv2.imwrite(img_p, padded)
        run_homr_image(img_p, homr_exe=homr_exe, work_dir=work_dir, timeout=90)
        xml_p = os.path.join(work_dir, f"retry_m{mm['Index']}_s{staff_num}.musicxml")
        if os.path.exists(xml_p):
            r_meas, _, next_id = parse_musicxml_to_measures(xml_p, 0, mm["Index"], next_id, expected_staves=1)
            for rm in r_meas:
                r_notes = [e for e in rm["Events"] if e["Staff"] == 1 and not e["IsRest"] and not e["IsChord"] and e["Midi"] >= 0]
                if r_notes:
                    if staff_num != 1:
                        for ev in rm["Events"]:
                            ev["Staff"] = staff_num
                    mm["RepairStatus"] = "repaired_by_plugin"
                    return rm["Events"], next_id
    except Exception:
        pass
    return None, next_id


def _detect_grand_staff_barlines(gray, raw_sys):
    """Detect exact physical measure boundaries [(x0, x1), ...] on a 2-staff Grand Staff using
    full-height vertical ink continuity across BOTH Staff 1 AND Staff 2 (top.lines[0]..bot.lines[4]).
    Impossible for note stems to span both staves + inter-staff gap -> near-100% precision!"""
    if len(raw_sys) < 2 or gray is None:
        return []
    h, w = gray.shape
    y0 = max(0, int(round(raw_sys[0]["lines"][0])))
    y1 = min(h - 1, int(round(raw_sys[-1]["lines"][4])))
    lx = max(0, int(raw_sys[0]["left_x"]))
    rx = min(w - 1, int(raw_sys[0]["right_x"]))
    ds = max(5.0, float(raw_sys[0]["d"]))
    if y1 <= y0 + int(ds * 6) or rx <= lx + int(ds * 4):
        return []
    col_cov = (gray[y0:y1 + 1, lx:rx + 1] < 190).mean(axis=0)
    xs = []
    x = 0
    while x < len(col_cov):
        if col_cov[x] >= 0.88:
            xs_s = x
            while x + 1 < len(col_cov) and col_cov[x + 1] >= 0.80:
                x += 1
            cx = lx + (xs_s + x) // 2
            if not xs or cx - xs[-1] > ds * 2.5:
                xs.append(cx)
        x += 1
    inner = [b for b in xs if lx + ds * 3.5 < b < rx - ds * 2.5]
    pts = [lx] + inner + [rx]
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] - pts[i] >= ds * 3.0]


def _merge_two_measures(m_a, m_b):
    """Merge phantom-split bar m_b into m_a (shifting m_b's StartBeat by m_a's duration per staff/voice)."""
    for st in (1, 2):
        a_evs = [e for e in m_a["Events"] if e["Staff"] == st and not e["IsChord"] and not e["IsGrace"]]
        b_evs = [e for e in m_b["Events"] if e["Staff"] == st]
        if not b_evs:
            continue
        # If m_a is all-rest on this staff while m_b has real notes, keep real notes cleanly
        a_real = any(not e["IsRest"] and e["Midi"] >= 0 for e in a_evs)
        b_real = any(not e["IsRest"] and e["Midi"] >= 0 for e in b_evs)
        offset = sum(float(e.get("DurationBeats", 0.0)) for e in a_evs if e.get("Voice") == (a_evs[0].get("Voice") if a_evs else "1")) if a_evs else 0.0
        if not a_real and b_real:
            m_a["Events"] = [e for e in m_a["Events"] if e["Staff"] != st] + b_evs
        elif a_real and not b_real:
            continue
        else:
            for e in b_evs:
                e["StartBeat"] = round(float(e.get("StartBeat", 0.0)) + offset, 5)
            m_a["Events"].extend(b_evs)
    if m_b.get("RightBarline") and not m_a.get("RightBarline"):
        m_a["RightBarline"] = m_b["RightBarline"]
    if m_b.get("LeftClef"):
        m_a["LeftClef"] = m_b["LeftClef"]
    clean_polyphonic_voices_in_measure(m_a)


def enrich_page_with_unet(gray, page_measures, model, page_idx=0, sys_meas_counts=None, homr_exe="", work_dir="", raw_gray=None, open_8va_in=False):
    """Per-measure 2x zoomed TTA verification + dedicated geometric & OCR detectors with ZERO measure-index drift:
    1. Uses exact per-system measure counts + Grand-Staff physical barline reconciliation (eliminates phantom bar splits!).
    2. Full-page RapidOCR maps mid-score tempo changes (rit., accel., a tempo, ♩=158, 渐慢/渐快/原速) & text cresc./dim.
    3. Strict geometric Hairpin (< cresc / > dim) & Fermata (𝄐) detection
    4. True zoomed single-measure TrOMR + U-Net recovery whenever a bar with real notes was mistakenly dropped as rest-only!
    """
    if not page_measures or model is None:
        return open_8va_in
    try:
        raw_staves, _ = detect_staves_raw(gray)
        if not raw_staves:
            return open_8va_in
        d_raw = float(np.median([s["d"] for s in raw_staves]))
        resized_full, probs_full, sc_full = run_unet_tiled(gray, model, d_raw)
        staves = [{
            "lines": [ly * sc_full for ly in rs["lines"]],
            "d": rs["d"] * sc_full,
            "left_x": int(round(rs["left_x"] * sc_full)),
            "right_x": int(round(rs["right_x"] * sc_full)),
            "raw": rs,
        } for rs in raw_staves]
        systems = group_into_systems(resized_full, staves)

        # Pre-pass: Reconcile Grand-Staff phantom bar splits against physical full-height grand-staff barlines!
        if sys_meas_counts and len(sys_meas_counts) == len(systems):
            merged_page = []
            new_counts = []
            mp = 0
            any_merged = False
            for si, sys_staves in enumerate(systems):
                cnt = sys_meas_counts[si]
                s_ms = list(page_measures[mp:mp + cnt])
                mp += cnt
                raw_sys = [st["raw"] for st in sys_staves]
                if len(raw_sys) >= 2 and len(s_ms) >= 2:
                    g_bars = _detect_grand_staff_barlines(gray, raw_sys)
                    n_g = len(g_bars)
                    # Only merge when homr strictly over-split (len(s_ms) > n_g >= 1) and never across repeat/volta!
                    while n_g >= 1 and len(s_ms) > n_g:
                        best_k, best_score = -1, -1e9
                        for k in range(len(s_ms) - 1):
                            ma, mb = s_ms[k], s_ms[k + 1]
                            if ma.get("RightBarline") or mb.get("LeftBarline") or mb.get("Volta"):
                                continue
                            tgt = ma["Beats"] * (4.0 / max(1, ma["BeatType"]))
                            ea = [e for e in ma["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
                            eb = [e for e in mb["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
                            ta = sum(float(e["DurationBeats"]) for e in ea if e["Voice"] == (ea[0]["Voice"] if ea else "1"))
                            tb = sum(float(e["DurationBeats"]) for e in eb if e["Voice"] == (eb[0]["Voice"] if eb else "1"))
                            # Prefer merging pairs that are under-full fragments or whose sum approaches target
                            err_before = abs(ta - tgt) + abs(tb - tgt)
                            err_after = abs((ta + tb) - tgt)
                            gain = (err_before - err_after) + (2.0 if (ta < tgt * 0.75 or tb < tgt * 0.75) else 0.0)
                            if gain > best_score:
                                best_score, best_k = gain, k
                        if best_k < 0 or best_score < -0.5:
                            break
                        _merge_two_measures(s_ms[best_k], s_ms[best_k + 1])
                        s_ms.pop(best_k + 1)
                        any_merged = True
                merged_page.extend(s_ms)
                new_counts.append(len(s_ms))
            if any_merged and merged_page:
                base_idx = page_measures[0]["Index"]
                for i_m, mm_fix in enumerate(merged_page):
                    mm_fix["Index"] = base_idx + i_m
                    mm_fix["Number"] = str(base_idx + i_m + 1)
                page_measures[:] = merged_page
                sys_meas_counts = new_counts

        # Build exact per-system (bounds, bar_xs_raw, raw_sys) aligned 1-to-1 with sys_meas_counts (ZERO drift!)
        systems_raw = []
        sys_bounds_all = []
        sys_measure_ranges = []
        m_probe = 0
        for si, sys_staves in enumerate(systems):
            for st in sys_staves:
                st["bars"] = detect_barlines(resized_full, probs_full, st)
            bounds = align_system_bounds(sys_staves)
            raw_sys = [st["raw"] for st in sys_staves]
            bar_xs_raw = [(int(round(bx1 / sc_full)), int(round(bx2 / sc_full))) for bx1, bx2 in bounds]

            # Exact measure count for this system
            if sys_meas_counts and si < len(sys_meas_counts):
                cnt = sys_meas_counts[si]
            else:
                cnt = len(bounds)
            m_end = min(len(page_measures), m_probe + cnt)
            actual_cnt = max(0, m_end - m_probe)

            # Prefer exact physical grand-staff barlines whenever they match actual_cnt!
            if len(raw_sys) >= 2 and actual_cnt > 0:
                g_bars = _detect_grand_staff_barlines(gray, raw_sys)
                if len(g_bars) == actual_cnt:
                    bar_xs_raw = g_bars
                    bounds = [(int(round(a * sc_full)), int(round(b * sc_full))) for a, b in bar_xs_raw]

            # If barline count != actual_cnt, subdivide [left_x, right_x] evenly into actual_cnt aligned regions!
            if actual_cnt > 0 and len(bar_xs_raw) != actual_cnt:
                lx = raw_sys[0]["left_x"]
                rx = raw_sys[0]["right_x"]
                step = (rx - lx) / float(actual_cnt)
                bar_xs_raw = [(int(round(lx + k * step)), int(round(lx + (k + 1) * step))) for k in range(actual_cnt)]
                bounds = [(int(round(a * sc_full)), int(round(b * sc_full))) for a, b in bar_xs_raw]

            systems_raw.append(raw_sys)
            sys_bounds_all.append((bounds, bar_xs_raw, raw_sys, m_probe, m_end))
            sys_measure_ranges.append((m_probe, m_end, bar_xs_raw))
            m_probe = m_end

        # A. Full-page RapidOCR for mid-score tempo changes, text dynamics & Volta brackets (1./2.)
        page_ocr_boxes = mmd.apply_midscore_ocr_marks(gray, systems_raw, sys_measure_ranges, page_measures, page_idx)

        # Pre-check: if any system is 100% rest-only AND its visual barlines contain multi-measure rest H-bars ([━━ N ━━]),
        # expand each visual H-bar into EXACTLY N clean full-rest bars with exact 1./2. Volta & :|| alignment!
        rebuilt_measures = []
        rebuilt_any = False
        new_sys_bounds_all = []
        new_sys_ranges = []
        for si, (bounds, bar_xs_raw, raw_sys, sys_m_start, sys_m_end) in enumerate(sys_bounds_all):
            sys_ms = page_measures[sys_m_start:sys_m_end]
            all_rest_sys = len(sys_ms) > 0 and all(
                all(e["IsRest"] or e["Midi"] < 0 for e in mm["Events"]) for mm in sys_ms
            )
            # Detect true full-height barlines (lines[0]..lines[4] >= 90% ink) so H-bar inner end-ticks (lines[1]..lines[3]) are never mistaken for barlines!
            raw0 = raw_sys[0]
            sy0_b = max(0, int(round(raw0["lines"][0])))
            sy1_b = min(gray.shape[0], int(round(raw0["lines"][4])) + 1)
            lx_b, rx_b = max(0, int(raw0["left_x"])), min(gray.shape[1] - 1, int(raw0["right_x"]))
            bar_cols = []
            if sy1_b > sy0_b + 4:
                col_cov = (gray[sy0_b:sy1_b, lx_b:rx_b + 1] < 175).mean(axis=0)
                x = 0
                while x < len(col_cov):
                    if col_cov[x] >= 0.90:
                        xs_s = x
                        while x + 1 < len(col_cov) and col_cov[x + 1] >= 0.80:
                            x += 1
                        bar_cols.append(lx_b + (xs_s + x) // 2)
                    x += 1
            # Merge double/repeat barlines within 1.5*d into a single boundary
            d0 = float(raw0["d"])
            merged_bars = []
            for bc in bar_cols:
                if not merged_bars or bc - merged_bars[-1] > d0 * 1.6:
                    merged_bars.append(bc)
            # Build visual measure spans [vx1, vx2]
            pts = [lx_b] + [b for b in merged_bars if lx_b + d0 * 2.5 < b < rx_b - d0 * 1.5] + [rx_b]
            vis_xs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1) if pts[i + 1] - pts[i] >= d0 * 3.0]
            hbar_counts = []
            if all_rest_sys and len(vis_xs) >= 1:
                for vx1, vx2 in vis_xs:
                    n_h = mmd.detect_multimeasure_rest_in_bar(gray, raw0, vx1, vx2, page_ocr_boxes)
                    hbar_counts.append(n_h)
            if all_rest_sys and any(n >= 2 for n in hbar_counts):
                # Drop leading clef/time-sig strip if bar 0 has nh==0 while bar 1 is an H-bar!
                if len(hbar_counts) >= 2 and hbar_counts[0] == 0 and hbar_counts[1] >= 2 and (vis_xs[0][1] - vis_xs[0][0]) < d0 * 10.0:
                    vis_xs = vis_xs[1:]
                    hbar_counts = hbar_counts[1:]
                rebuilt_any = True
                tmpl_m = sys_ms[0]
                target_b = tmpl_m["Beats"] * (4.0 / max(1, tmpl_m["BeatType"]))
                # Detect volta brackets directly against the visual bars vis_xs!
                vis_dummy = [{"Volta": "", "RightBarline": ""} for _ in vis_xs]
                mmd.detect_volta_brackets_in_system(gray, raw0, vis_xs, page_ocr_boxes, vis_dummy)
                s_start_new = len(rebuilt_measures)
                exp_bar_xs = []
                for vi, ((vx1, vx2), nh) in enumerate(zip(vis_xs, hbar_counts)):
                    cnt = nh if nh >= 2 else 1
                    v_lbl = vis_dummy[vi]["Volta"]
                    r_bar = vis_dummy[vi]["RightBarline"]
                    for k in range(cnt):
                        nm = {
                            "Index": 0, "Number": "1",
                            "NewSystem": (vi == 0 and k == 0 and tmpl_m["NewSystem"]),
                            "NewPage": False,
                            "HasKeyChange": False, "KeyFifths": tmpl_m["KeyFifths"], "KeyMode": tmpl_m["KeyMode"],
                            "HasTimeChange": False, "Beats": tmpl_m["Beats"], "BeatType": tmpl_m["BeatType"],
                            "Divisions": 1, "TempoBpm": 0.0, "TempoText": "", "RehearsalMark": "",
                            "Volta": v_lbl if k == 0 else "",
                            "HasVoltaRoof": bool(v_lbl or vis_dummy[vi].get("HasVoltaRoof")),
                            "_VoltaAudited": True,
                            "Clef": tmpl_m["Clef"], "Hairpin": "", "MultiMeasureRestCount": 0,
                            "LeftBarline": "",
                            "RightBarline": r_bar if k == cnt - 1 else "",
                            "Events": [{
                                "Id": 900000 + len(rebuilt_measures), "Staff": 1, "Voice": "1",
                                "StartBeat": 0.0, "DurationBeats": target_b,
                                "IsRest": True, "IsMeasureRest": True, "IsChord": False, "IsGrace": False,
                                "Step": "", "Alter": 0, "Octave": 4, "Midi": -1,
                                "NoteType": "whole", "Dots": 0, "TupletActual": 0, "TupletNormal": 0, "TupletAction": "",
                                "BeamGroupId": 0, "TieStart": False, "TieStop": False, "SlurStart": False, "SlurStop": False,
                                "Articulations": "", "Lyric": "", "Dynamic": "", "ExpressionText": "",
                            }],
                        }
                        rebuilt_measures.append(nm)
                        exp_bar_xs.append((vx1, vx2))
                s_end_new = len(rebuilt_measures)
                new_sys_bounds_all.append(([(int(round(a * sc_full)), int(round(b * sc_full))) for a, b in exp_bar_xs], exp_bar_xs, raw_sys, s_start_new, s_end_new, True))
                new_sys_ranges.append((s_start_new, s_end_new, exp_bar_xs))
            else:
                s_start_new = len(rebuilt_measures)
                # Mixed-system H-bar rest expansion (e.g. CowboyFull Sys 2 [7] + notes, MacaoCapriccio M25 [4] + notes):
                # Only expand an isolated single rest bar whose physical span [rx1, rx2] contains a confirmed [━━ N ━━] H-bar!
                exp_mixed = []
                exp_bxs = []
                did_mix_exp = False
                if len(raw_sys) == 1 and len(bar_xs_raw) == len(sys_ms):
                    for mi_l, (mm_l, (rx1_l, rx2_l)) in enumerate(zip(sys_ms, bar_xs_raw)):
                        is_rest_l = all(e["IsRest"] or e["Midi"] < 0 for e in mm_l["Events"])
                        prev_is_rest = (mi_l > 0 and all(e["IsRest"] or e["Midi"] < 0 for e in sys_ms[mi_l - 1]["Events"]))
                        next_is_rest = (mi_l + 1 < len(sys_ms) and all(e["IsRest"] or e["Midi"] < 0 for e in sys_ms[mi_l + 1]["Events"]))
                        n_h_l = 0
                        if is_rest_l and not (prev_is_rest and next_is_rest):
                            n_h_l = mmd.detect_multimeasure_rest_in_bar(gray, raw0, rx1_l, rx2_l, page_ocr_boxes)
                        if n_h_l >= 2:
                            did_mix_exp = True
                            rebuilt_any = True
                            tb_l = mm_l["Beats"] * (4.0 / max(1, mm_l["BeatType"]))
                            for k in range(n_h_l):
                                nm_l = {
                                    "Index": 0, "Number": "1",
                                    "NewSystem": (mm_l["NewSystem"] if k == 0 else False),
                                    "NewPage": False,
                                    "HasKeyChange": (mm_l["HasKeyChange"] if k == 0 else False),
                                    "KeyFifths": mm_l["KeyFifths"], "KeyMode": mm_l["KeyMode"],
                                    "HasTimeChange": (mm_l["HasTimeChange"] if k == 0 else False),
                                    "Beats": mm_l["Beats"], "BeatType": mm_l["BeatType"],
                                    "Divisions": 1, "TempoBpm": (mm_l["TempoBpm"] if k == 0 else 0.0),
                                    "TempoText": (mm_l["TempoText"] if k == 0 else ""),
                                    "RehearsalMark": (mm_l["RehearsalMark"] if k == 0 else ""),
                                    "Volta": (mm_l["Volta"] if k == 0 else ""),
                                    "Clef": mm_l["Clef"], "Hairpin": "", "MultiMeasureRestCount": 0,
                                    "LeftBarline": (mm_l["LeftBarline"] if k == 0 else ""),
                                    "RightBarline": (mm_l["RightBarline"] if k == n_h_l - 1 else ""),
                                    "Events": [{
                                        "Id": 910000 + len(rebuilt_measures) + len(exp_mixed), "Staff": 1, "Voice": "1",
                                        "StartBeat": 0.0, "DurationBeats": tb_l,
                                        "IsRest": True, "IsMeasureRest": True, "IsChord": False, "IsGrace": False,
                                        "Step": "", "Alter": 0, "Octave": 4, "Midi": -1,
                                        "NoteType": "whole", "Dots": 0, "TupletActual": 0, "TupletNormal": 0, "TupletAction": "",
                                        "BeamGroupId": 0, "TieStart": False, "TieStop": False, "SlurStart": False, "SlurStop": False,
                                        "Articulations": "", "Lyric": "", "Dynamic": "", "ExpressionText": "",
                                    }],
                                }
                                exp_mixed.append(nm_l)
                                exp_bxs.append((rx1_l, rx2_l))
                        else:
                            exp_mixed.append(mm_l)
                            exp_bxs.append((rx1_l, rx2_l))
                if did_mix_exp:
                    rebuilt_measures.extend(exp_mixed)
                    s_end_new = len(rebuilt_measures)
                    new_sys_bounds_all.append(([(int(round(a * sc_full)), int(round(b * sc_full))) for a, b in exp_bxs], exp_bxs, raw_sys, s_start_new, s_end_new, False))
                    new_sys_ranges.append((s_start_new, s_end_new, exp_bxs))
                else:
                    rebuilt_measures.extend(sys_ms)
                    s_end_new = len(rebuilt_measures)
                    new_sys_bounds_all.append((bounds, bar_xs_raw, raw_sys, s_start_new, s_end_new, False))
                    new_sys_ranges.append((s_start_new, s_end_new, bar_xs_raw))

        if rebuilt_any:
            base_idx = page_measures[0]["Index"]
            for i_r, rm in enumerate(rebuilt_measures):
                rm["Index"] = base_idx + i_r
                rm["Number"] = str(base_idx + i_r + 1)
            page_measures[:] = rebuilt_measures
            sys_bounds_all = new_sys_bounds_all
            sys_measure_ranges = new_sys_ranges
        else:
            sys_bounds_all = [(b, bx, rs, ms, me, False) for (b, bx, rs, ms, me) in sys_bounds_all]

        # A2. Whole-page Symbol Verifier Plugin (fermata + bowings)
        svp.scan_whole_page_symbols(gray, systems_raw, [(b, bx, rs) for (b, bx, rs, _, _, _) in sys_bounds_all], page_measures)

        next_fallback_id = 800000
        open_8va_carry = bool(open_8va_in)
        active_s2_clef = "F"
        for si, (bounds, bar_xs_raw, raw_sys, sys_m_start, sys_m_end, is_rebuilt_hbar) in enumerate(sys_bounds_all):
            top_raw = raw_sys[0]

            # A3. Volta bracket detector (skip if already placed accurately during H-bar expansion!)
            if not is_rebuilt_hbar:
                mmd.detect_volta_brackets_in_system(gray, top_raw, bar_xs_raw, page_ocr_boxes, page_measures[sys_m_start:sys_m_end])

            # A4. 8va ('8 - - - ┐') octave transposition bracket detector (carries across system breaks!)
            spans_8va, open_8va_carry = mmd.detect_8va_spans(gray, top_raw, bar_xs_raw, open_from_prev=open_8va_carry)
            if spans_8va:
                for bi, (rx1, rx2) in enumerate(bar_xs_raw):
                    if sys_m_start + bi >= sys_m_end:
                        break
                    mm_8 = page_measures[sys_m_start + bi]
                    m_tot_b = max(0.5, mm_8["Beats"] * (4.0 / max(1, mm_8["BeatType"])))
                    x_c0 = rx1
                    if bi == 0:
                        kf8 = abs(int(mm_8.get("KeyFifths", 0)))
                        x_c0 = min(rx2 - top_raw["d"] * 2.0, rx1 + top_raw["d"] * (3.8 + 0.85 * kf8 + (2.4 if mm_8["Index"] == 0 else 0.0)))
                    bw_8 = max(1.0, float(rx2 - x_c0))
                    for ev8 in mm_8.get("Events", []):
                        if ev8.get("Staff") == 1 and not ev8.get("IsRest") and ev8.get("Midi", -1) >= 0 and not ev8.get("_8vaApplied"):
                            ev_x = x_c0 + bw_8 * (0.06 + 0.88 * min(1.0, float(ev8.get("StartBeat", 0.0)) / m_tot_b))
                            if any(sx0 - top_raw["d"] * 0.6 <= ev_x <= sx1 + top_raw["d"] * 0.6 for sx0, sx1 in spans_8va):
                                if ev8["Midi"] + 12 <= 108:
                                    ev8["Midi"] += 12
                                    ev8["Octave"] = int(ev8.get("Octave", 4)) + 1
                                    ev8["_8vaApplied"] = True

            # B. System-wide strict geometric Hairpin (< cresc / > dim) detection
            sys_hairpins = mmd.detect_hairpins_in_system(gray, raw_sys, bar_xs_raw)
            for hx0, hx1, hkind in sys_hairpins:
                for bi, (rx1, rx2) in enumerate(bar_xs_raw):
                    if sys_m_start + bi >= sys_m_end:
                        break
                    ov = min(hx1, rx2) - max(hx0, rx1)
                    if ov >= max(10, (rx2 - rx1) * 0.28):
                        if not page_measures[sys_m_start + bi].get("Hairpin"):
                            page_measures[sys_m_start + bi]["Hairpin"] = hkind

            for bi, (rx1, rx2) in enumerate(bar_xs_raw):
                if sys_m_start + bi >= sys_m_end:
                    break
                mm = page_measures[sys_m_start + bi]

                # Strip any bogus stacked rest chords (0 / 0) or invalid-MIDI chord notes
                mm["Events"] = [e for e in mm["Events"] if not (e["IsChord"] and (e["IsRest"] or e["Midi"] < 0))]

                # D. Dedicated Geometric Fermata (𝄐) detector (works on BOTH notes AND full-measure rests!)
                geo_ferm, ferm_cx_ratio = mmd.detect_fermata_geometric(gray, top_raw, rx1, rx2)

                # Per-measure zoomed TTA inference (passing neighboring system bounds so 5-ledger-line high notes are NEVER clipped!)
                prev_s_bot = sys_bounds_all[si - 1][2][-1]["lines"][4] if si > 0 else None
                next_s_top = sys_bounds_all[si + 1][2][0]["lines"][0] if si + 1 < len(sys_bounds_all) else None
                res_zoom, probs, local_st = run_zoomed_measure_tta(gray, top_raw, rx1, rx2, model, prev_sys_bot=prev_s_bot, next_sys_top=next_s_top)
                if probs is not None:
                    local_st["clef"] = mm.get("Clef", "G")
                    lh, lw = probs.shape[1], probs.shape[2]
                    ix1 = max(0, local_st["left_x"])
                    ix2 = min(lw, local_st["right_x"])
                    if ix2 > ix1 + 6:
                        # 1. Fuse dynamics (mp, mf, p, pp, f, ff, sfz, fp) strictly in below-staff band
                        has_dyn = any(e["Dynamic"] for e in mm["Events"])
                        prev_had_hp = (sys_m_start + bi > 0 and bool(page_measures[sys_m_start + bi - 1].get("Hairpin")))
                        cur_has_hp = bool(mm.get("Hairpin"))
                        d_loc = float(local_st["d"])
                        dyn_x1 = ix1 + (int(round(d_loc * 3.0)) if mm["Index"] == 0 else 0)
                        dyn_y0 = min(lh - 1, int(round(local_st["lines"][4] + d_loc * 0.4)))
                        if not has_dyn and ix2 > dyn_x1 + 8 and lh > dyn_y0 + 6:
                            # Right after a confirmed '<' or '>' hairpin, a target dynamic (mf/f/p/mp) is expected -> allow higher sensitivity!
                            d_prob_th = 0.60 if (prev_had_hp or cur_has_hp) else 0.78
                            d_area_th = 16 if (prev_had_hp or cur_has_hp) else 26
                            best_d, best_area = "", d_area_th
                            for cname, dtag in DYN_CLASSES:
                                dm = (probs[CID[cname], dyn_y0:, dyn_x1:ix2] > d_prob_th).astype(np.uint8)
                                nd, _, dst, _ = cv2.connectedComponentsWithStats(dm)
                                max_a = max([int(dst[k, cv2.CC_STAT_AREA]) for k in range(1, nd)], default=0)
                                if max_a > best_area:
                                    best_area = max_a
                                    best_d = dtag
                            # Also run focused 3x zoomed OCR on below-staff start of bar right after a hairpin (catches crisp f/mf/p!)
                            if not best_d and prev_had_hp:
                                dy0_r = min(gray.shape[0] - 1, int(round(top_raw["lines"][4] + float(top_raw["d"]) * 0.3)))
                                dy1_r = min(gray.shape[0], int(round(top_raw["lines"][4] + float(top_raw["d"]) * 5.0)))
                                dx0_r = max(0, int(rx1))
                                dx1_r = min(gray.shape[1], int(rx1 + max(float(top_raw["d"]) * 6.0, (rx2 - rx1) * 0.50)))
                                if dy1_r > dy0_r + 6 and dx1_r > dx0_r + 6:
                                    dcrop = gray[dy0_r:dy1_r, dx0_r:dx1_r]
                                    dsc = max(2.5, 64.0 / max(1, dcrop.shape[0]))
                                    dz = cv2.resize(dcrop, (int(round(dcrop.shape[1] * dsc)), int(round(dcrop.shape[0] * dsc))), interpolation=cv2.INTER_CUBIC)
                                    dz = cv2.copyMakeBorder(dz, 16, 16, 18, 18, cv2.BORDER_CONSTANT, value=255)
                                    for _, _, _, _, dtxt, dconf in mmd.run_ocr_boxes(dz):
                                        if dconf >= 0.45 and mmd._DYN_TEXT_RE.match(dtxt.strip()):
                                            best_d = dtxt.strip()
                                            break
                            if best_d:
                                for e in mm["Events"]:
                                    if not e["IsRest"] and not e["IsChord"] and e["Staff"] == 1:
                                        e["Dynamic"] = best_d
                                        break

                        # 3. Fuse trills, bowings, tremolo + core articulations (accent >, marcato ^, staccato, tenuto)
                        is_grand_sys = (len(raw_sys) >= 2)
                        top_y_cut = max(1, int(round(local_st["lines"][0]))) if local_st and local_st.get("lines") else probs.shape[1]
                        bot_y_cut = min(probs.shape[1] - 1, int(round(local_st["lines"][4]))) if local_st and local_st.get("lines") else probs.shape[1]
                        d_loc_art = float(local_st["d"]) if local_st and local_st.get("d") else 10.0
                        s1_notes_bar = [e for e in mm["Events"] if not e["IsRest"] and not e["IsChord"] and e["Staff"] == 1 and e.get("Midi", -1) >= 0]
                        # 3a. Sparse ornaments / bowings / tremolo (at most 1 strong peak per bar, strict high-precision gates)
                        has_fast_piano = is_grand_sys and any(float(e.get("DurationBeats", 1.0)) <= 0.25 for e in s1_notes_bar)
                        for cname, atag, p_th, a_th, above_only in [
                            ("ornament", "trill", 0.90, 46, True),
                            ("bow_down", "down-bow", 0.91, 44, True),
                            ("bow_up", "up-bow", 0.91, 44, True),
                            ("tremolo", "tremolo", 0.90, 48, False),
                        ]:
                            # Never place string bowings (∏ / V) on Piano Grand Staves!
                            if is_grand_sys and atag in ("down-bow", "up-bow"):
                                continue
                            # Never mistake 16th/32nd piano beams for string tremolos!
                            if atag == "tremolo" and has_fast_piano:
                                continue
                            y_end = top_y_cut if above_only else probs.shape[1]
                            am = (probs[CID[cname], :y_end, ix1:ix2] > p_th).astype(np.uint8)
                            na, _, ast, acent = cv2.connectedComponentsWithStats(am)
                            best_k, best_area = -1, 0
                            for k in range(1, na):
                                ar = int(ast[k, cv2.CC_STAT_AREA])
                                if ar >= a_th and ar > best_area:
                                    best_area = ar
                                    best_k = k
                            if best_k >= 1 and s1_notes_bar:
                                cx_rel = float(acent[best_k][0]) / max(1.0, float(ix2 - ix1))
                                target_idx = min(len(s1_notes_bar) - 1, max(0, int(round(cx_rel * max(0, len(s1_notes_bar) - 1)))))
                                e_tgt = s1_notes_bar[target_idx]
                                if atag == "tremolo" and e_tgt["DurationBeats"] < 1.0:
                                    continue
                                cur = [x for x in e_tgt["Articulations"].split(",") if x]
                                if atag not in cur:
                                    cur.append(atag)
                                    e_tgt["Articulations"] = ",".join(cur)

                        # 3b. Per-note articulations (accent '>', marcato '^', tenuto '—', staccato '▾')
                        # Allow multiple occurrences per bar, gated strictly outside the staff interior (above top line or below bottom line)
                        if s1_notes_bar:
                            for cname, atag, p_th, a_th in [
                                ("accent", "accent", 0.72, 16),
                                ("marcato", "marcato", 0.78, 16),
                                ("tenuto", "tenuto", 0.78, 14),
                                ("staccato", "staccato", 0.78, 9),
                            ]:
                                if cname not in CID:
                                    continue
                                am = (probs[CID[cname], :, ix1:ix2] > p_th).astype(np.uint8)
                                na, _, ast, acent = cv2.connectedComponentsWithStats(am)
                                for k in range(1, na):
                                    ar = int(ast[k, cv2.CC_STAT_AREA])
                                    if ar < a_th or ar > 420:
                                        continue
                                    cy = float(acent[k][1])
                                    # Must sit above top staff line or below bottom staff line (avoids noteheads/ledger false hits)
                                    if (top_y_cut + d_loc_art * 0.25) < cy < (bot_y_cut - d_loc_art * 0.25):
                                        continue
                                    # Ignore far-away symbols belonging to another system
                                    if cy < top_y_cut - d_loc_art * 4.5 or cy > bot_y_cut + d_loc_art * 4.5:
                                        continue
                                    cx_rel = float(acent[k][0]) / max(1.0, float(ix2 - ix1))
                                    target_idx = min(len(s1_notes_bar) - 1, max(0, int(round(cx_rel * max(0, len(s1_notes_bar) - 1)))))
                                    e_tgt = s1_notes_bar[target_idx]
                                    cur = [x for x in e_tgt["Articulations"].split(",") if x]
                                    if atag not in cur:
                                        cur.append(atag)
                                        e_tgt["Articulations"] = ",".join(cur)

                        # 3b. Visual + rhythmic time signature recovery (3/4, 2/4, 6/8, 5/4, 3/2, C=4/4, ₵=2/2)
                        # Also visually confirm homr-emitted HasTimeChange so real meter changes (IMG1 M6 3/4, Macao 3/2/2/2/5/4)
                        # are ALWAYS preserved while phantom grand-staff hallucinations are still blocked!
                        _STD_M = {(2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (2, 2), (3, 2), (3, 8), (6, 8), (9, 8), (12, 8)}
                        evs_m = [e for e in mm["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
                        has_real_m = any(not e["IsRest"] and e["Midi"] >= 0 for e in evs_m)
                        cur_t = mm["Beats"] * (4.0 / max(1, mm["BeatType"]))
                        if mm.get("HasTimeChange") and mm["Index"] > 0 and (mm["Beats"], mm["BeatType"]) in _STD_M and not mm.get("_VisualTimeConfirmed"):
                            x_ts = (rx1 + int(round(top_raw["d"] * 2.5))) if bi == 0 else rx1
                            ts_chk = mmd.detect_midbar_timesig_ocr(gray, top_raw, x_ts, cur_t)
                            if ts_chk is None and bi == 0:
                                ts_chk = mmd.detect_midbar_timesig_ocr(gray, top_raw, rx1 + int(round(top_raw["d"] * 5.0)), cur_t)
                            if ts_chk is not None:
                                mm["Beats"], mm["BeatType"] = ts_chk
                                mm["_VisualTimeConfirmed"] = True
                            elif (not is_grand_sys) and has_real_m:
                                pv_c = evs_m[0]["Voice"]
                                tot_c = sum(e["DurationBeats"] for e in evs_m if e["Voice"] == pv_c)
                                if abs(tot_c - cur_t) < 0.12:
                                    mm["_VisualTimeConfirmed"] = True
                        if has_real_m:
                            pv_m = evs_m[0]["Voice"]
                            tot_m = sum(e["DurationBeats"] for e in evs_m if e["Voice"] == pv_m)
                            cur_t = mm["Beats"] * (4.0 / max(1, mm["BeatType"]))
                            if abs(tot_m - cur_t) >= 0.45:
                                x_ts = (rx1 + int(round(top_raw["d"] * 2.5))) if bi == 0 else rx1
                                ts_ocr = mmd.detect_midbar_timesig_ocr(gray, top_raw, x_ts, tot_m)
                                if ts_ocr is None and bi == 0:
                                    # Try scanning slightly wider after clef + key signature at system start
                                    ts_ocr = mmd.detect_midbar_timesig_ocr(gray, top_raw, rx1 + int(round(top_raw["d"] * 5.0)), tot_m)
                                if ts_ocr is not None:
                                    mm["Beats"], mm["BeatType"] = ts_ocr
                                    mm["HasTimeChange"] = True
                                    mm["_VisualTimeConfirmed"] = True
                            elif abs(tot_m - 4.0) < 0.25:
                                # Check for '₵' (2/2) or 'C' (4/4) which both sum to 4.0 quarter-note beats
                                x_end_cc = min(rx2, rx1 + int(round(top_raw["d"] * (10.5 if bi == 0 else 4.2))))
                                x_beg_cc = rx1 + int(round(top_raw["d"] * 2.0)) if bi == 0 else max(0, rx1 - int(round(top_raw["d"] * 0.4)))
                                cc_ts = mmd.detect_common_or_cut_time(gray, top_raw, x_beg_cc, x_end_cc)
                                if cc_ts is not None and (cc_ts[0] != mm["Beats"] or cc_ts[1] != mm["BeatType"]):
                                    mm["Beats"], mm["BeatType"] = cc_ts
                                    mm["HasTimeChange"] = True
                                    mm["_VisualTimeConfirmed"] = True

                        # 3b2. Detect & calibrate 3/4/5/6/7-tuplets (3/4/5/6/7连音) before rhythm auditing
                        mmd.detect_and_apply_tuplets(mm, gray, top_raw, rx1, rx2)

                        # 3c. Zoomed 2x U-Net + Direct Geometric Accidental (# / b / ♮ / x / bb) Verification & Note-by-Note Rhythm Audit (Staff 1)
                        maplug.verify_measure_accidentals(mm, res_zoom, probs, local_st, is_first_bar_in_sys=(bi == 0), staff_num=1)
                        maplug.audit_measure_noteheads_visual(mm, res_zoom, probs, local_st, staff_num=1)

                        # 3d. Also audit Staff 2 (Left Hand / Bass Staff) for grand-staff piano scores!
                        if len(raw_sys) >= 2:
                            bot_raw = raw_sys[1]
                            res_z2, probs2, local_st2 = run_zoomed_measure_tta(
                                gray, bot_raw, rx1, rx2, model,
                                prev_sys_bot=top_raw["lines"][4], next_sys_top=next_s_top,
                            )
                            if probs2 is not None and local_st2 is not None:
                                # Visual Staff-2 Clef State Machine (U-Net clef_G vs clef_F + XML fallback)
                                d2 = float(local_st2["d"])
                                lx2_c = max(0, int(local_st2["left_x"]))
                                rx2_c = min(probs2.shape[2], int(local_st2["right_x"]))
                                y2_0 = max(0, int(round(local_st2["lines"][0] - d2 * 1.5)))
                                y2_1 = min(probs2.shape[1], int(round(local_st2["lines"][4] + d2 * 1.5)))
                                if bi == 0 and rx2_c > lx2_c + int(d2 * 2.0):
                                    hdr_x1 = min(rx2_c, lx2_c + int(round(d2 * 4.5)))
                                    cg_s = float(probs2[CID["clef_G"], y2_0:y2_1, lx2_c:hdr_x1].sum())
                                    cf_s = float(probs2[CID["clef_F"], y2_0:y2_1, lx2_c:hdr_x1].sum())
                                    if cg_s > 18.0 and cg_s > cf_s * 1.45:
                                        active_s2_clef = "G"
                                    elif cf_s > 18.0 and cf_s > cg_s * 1.45:
                                        active_s2_clef = "F"
                                    elif mm.get("LeftClef") in ("G", "F"):
                                        active_s2_clef = mm["LeftClef"]
                                    else:
                                        s2_midis = [e["Midi"] for e in mm["Events"] if e["Staff"] == 2 and not e["IsRest"] and e["Midi"] >= 0]
                                        active_s2_clef = "G" if (s2_midis and np.median(s2_midis) >= 62) else "F"
                                local_st2["clef"] = active_s2_clef
                                maplug.verify_measure_accidentals(mm, res_z2, probs2, local_st2, is_first_bar_in_sys=(bi == 0), staff_num=2)
                                maplug.audit_measure_noteheads_visual(mm, res_z2, probs2, local_st2, staff_num=2)
                                # Detect mid-bar / end-of-bar Staff 2 clef change (e.g. La Campanella M12 -> Bass, M14 -> Treble!)
                                if rx2_c > lx2_c + int(d2 * 4.0):
                                    tail_x0 = lx2_c + int(round((rx2_c - lx2_c) * 0.55))
                                    cg_t = float(probs2[CID["clef_G"], y2_0:y2_1, tail_x0:rx2_c].sum())
                                    cf_t = float(probs2[CID["clef_F"], y2_0:y2_1, tail_x0:rx2_c].sum())
                                    if cg_t > 16.0 and cg_t > cf_t * 1.5:
                                        active_s2_clef = "G"
                                    elif cf_t > 16.0 and cf_t > cg_t * 1.5:
                                        active_s2_clef = "F"

                        if not geo_ferm:
                            y_fend = max(1, int(round(local_st["lines"][0]))) if local_st and local_st.get("lines") else probs.shape[1]
                            fm = (probs[CID["fermata"], :y_fend, ix1:ix2] > 0.92).astype(np.uint8)
                            nf, _, fst, fcent = cv2.connectedComponentsWithStats(fm)
                            best_fk, best_fa = -1, 0
                            for k in range(1, nf):
                                ar = int(fst[k, cv2.CC_STAT_AREA])
                                if ar >= 56 and ar > best_fa:
                                    best_fa = ar
                                    best_fk = k
                            if best_fk >= 1:
                                geo_ferm = True
                                ferm_cx_ratio = max(0.0, min(1.0, float(fcent[best_fk][0]) / max(1.0, float(ix2 - ix1))))

                        # 4. High-precision dropped-bar recovery: ONLY retry a rest-only bar if zoomed 2x U-Net detects >=2 strong real noteheads!
                        s1_real_cnt = sum(1 for e in mm["Events"] if e["Staff"] == 1 and not e["IsRest"] and e["Midi"] >= 0)
                        if s1_real_cnt == 0 and work_dir and raw_gray is not None:
                            nh_m = ((probs[CID["nh_filled"], :, ix1:ix2] > 0.80) | (probs[CID["nh_half"], :, ix1:ix2] > 0.80)).astype(np.uint8)
                            nn_h, _, nh_st, _ = cv2.connectedComponentsWithStats(nh_m)
                            strong_nh = sum(1 for k in range(1, nn_h) if int(nh_st[k, cv2.CC_STAT_AREA]) >= 22)
                            if strong_nh >= 2:
                                recovered, next_id_tmp = _retry_single_measure_with_homr(homr_exe, work_dir, raw_gray, top_raw, rx1, rx2, mm, 90000 + mm["Index"] * 40, staff_num=1)
                                if recovered:
                                    mm["Events"] = [e for e in mm["Events"] if e["Staff"] != 1] + recovered

                # Attach fermata (𝄐) ONLY to real notes (user rule: NEVER attach fermata/accent/pp to rests!)
                if geo_ferm:
                    s1_real = [e for e in mm["Events"] if e["Staff"] == 1 and not e["IsRest"] and not e["IsChord"] and e["Midi"] >= 0]
                    if s1_real:
                        idx_t = min(len(s1_real) - 1, max(0, int(round(ferm_cx_ratio * max(0, len(s1_real) - 1)))))
                        ev_t = s1_real[idx_t]
                        cur = [x for x in ev_t["Articulations"].split(",") if x]
                        if "fermata" not in cur:
                            cur.append("fermata")
                            ev_t["Articulations"] = ",".join(cur)

        # E. Final-Stage Measure-by-Measure Zoomed Rhythm Auditor Plugin:
        # Checks every bar's beat total against its active meter; isolates & re-recognizes any bar with extra/missing beats!
        n_fixed = maplug.audit_and_fix_measure_rhythms(
            raw_gray if raw_gray is not None else gray,
            sys_bounds_all,
            page_measures,
            homr_exe,
            work_dir,
            parse_musicxml_to_measures,
            run_homr_fn=lambda p: run_homr_image(p, homr_exe=homr_exe, work_dir=work_dir),
        )
        if n_fixed > 0:
            print(f"HybridOMR: MeasureAuditor fixed {n_fixed} measure(s) on page {page_idx + 1}", flush=True)
        return open_8va_carry
    except Exception as ex:
        import traceback
        print("Zoomed U-Net verification skipped:", ex, flush=True)
        traceback.print_exc()
        return open_8va_in


def validate_meter_and_rests(score):
    """Enforce universal meter consistency (supports 2/4, 3/4, 4/4, 6/8, 9/8, 12/8, 3/8, 5/4, 5/8, 7/8, 2/2, 3/2, 2/3, etc.),
    deduplicate HasKeyChange/HasTimeChange so signatures only appear when they actually change, and mark full-bar rests."""
    for part in score["Parts"]:
        measures = part["Measures"]
        if not measures:
            continue

        # 1. Infer global meter if homr defaulted measure 0 to 4/4 on a non-4/4 score
        sums = []
        compound_votes = 0
        for m in measures:
            s1_all = [e for e in m["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
            pv = s1_all[0]["Voice"] if s1_all else "1"
            s1 = [e for e in s1_all if e["Voice"] == pv]
            s = sum(e["DurationBeats"] for e in s1)
            if 1.0 <= s <= 7.5:
                sums.append(round(s * 2) / 2.0)
            # Check for compound-meter cues (dotted-quarter beats or 3-eighth runs)
            n_dot_q = sum(1 for e in s1 if abs(e["DurationBeats"] - 1.5) < 0.05)
            n_8th = sum(1 for e in s1 if abs(e["DurationBeats"] - 0.5) < 0.05)
            if n_dot_q >= 1 or (n_8th >= 3 and n_8th % 3 == 0):
                compound_votes += 1

        if sums:
            med = sorted(sums)[len(sums) // 2]
            cur_b, cur_bt = measures[0]["Beats"], measures[0]["BeatType"]
            cur_target = cur_b * (4.0 / max(1, cur_bt))
            is_compound = compound_votes >= max(2, len(measures) // 3)
            if cur_b == 4 and cur_bt == 4 and abs(cur_target - med) >= 0.45:
                inferred = None
                if abs(med - 1.5) < 0.15:
                    inferred = (3, 8)
                elif abs(med - 2.0) < 0.15:
                    inferred = (2, 4)
                elif abs(med - 2.5) < 0.15:
                    inferred = (5, 8)
                elif abs(med - 3.0) < 0.15:
                    inferred = (6, 8) if is_compound else (3, 4)
                elif abs(med - 3.5) < 0.15:
                    inferred = (7, 8)
                elif abs(med - 4.5) < 0.15:
                    inferred = (9, 8)
                elif abs(med - 5.0) < 0.15:
                    inferred = (5, 4)
                elif abs(med - 6.0) < 0.15:
                    inferred = (12, 8) if is_compound else (3, 2)
                if inferred:
                    for m in measures:
                        if m["Beats"] == 4 and m["BeatType"] == 4:
                            m["Beats"], m["BeatType"] = inferred

        # 2. STRICT READ-ONLY GLOBAL TIME SIGNATURE LOCK (Fixes phantom 5/8, 3/4, 15/16, 21/16, 13/16, etc.):
        #    Only update the active meter when the measure has a VISUALLY confirmed standard musical time signature.
        #    Never let note-duration mismatches or unconfirmed homr guesses alter the global time signature!
        _STD_METERS = {(2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (2, 2), (3, 2), (3, 8), (6, 8), (9, 8), (12, 8)}
        active_b, active_bt = measures[0]["Beats"], measures[0]["BeatType"]
        if (active_b, active_bt) not in _STD_METERS:
            active_b, active_bt = 4, 4
            measures[0]["Beats"], measures[0]["BeatType"] = active_b, active_bt
        for i in range(1, len(measures)):
            m = measures[i]
            mb, mbt = m["Beats"], m["BeatType"]
            if m.get("_VisualTimeConfirmed") and (mb, mbt) in _STD_METERS:
                active_b, active_bt = mb, mbt
            else:
                m["Beats"], m["BeatType"] = active_b, active_bt
                m["HasTimeChange"] = False

        # 2b. Bidirectional meter-change alignment ONLY for visually confirmed changes:
        for i in range(1, len(measures)):
            nb, nbt = measures[i]["Beats"], measures[i]["BeatType"]
            ob, obt = measures[i - 1]["Beats"], measures[i - 1]["BeatType"]
            if (nb, nbt) != (ob, obt) and measures[i].get("_VisualTimeConfirmed"):
                new_t = nb * (4.0 / max(1, nbt))
                old_t = ob * (4.0 / max(1, obt))
                # Case A (1 bar too early): bar i still has real notes matching OLD meter (e.g. 4.0 beats) while bar i+1 matches NEW meter (3.0 beats) -> push change forward to i+1!
                evs_i = [e for e in measures[i]["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
                if any(not e["IsRest"] and e["Midi"] >= 0 for e in evs_i):
                    pv_i = evs_i[0]["Voice"]
                    tot_i = sum(e["DurationBeats"] for e in evs_i if e["Voice"] == pv_i)
                    if abs(tot_i - old_t) < 0.15 and abs(tot_i - new_t) >= 0.45:
                        measures[i]["Beats"], measures[i]["BeatType"] = ob, obt
                        continue
                # Case B (1 bar too late): bar i-1 already has real notes matching NEW meter (e.g. 3.0 beats) -> pull change back to i-1!
                k = i - 1
                while k >= 0 and (measures[k]["Beats"], measures[k]["BeatType"]) == (ob, obt):
                    evs_all = [e for e in measures[k]["Events"] if e["Staff"] == 1 and not e["IsChord"] and not e["IsGrace"]]
                    has_real = any(not e["IsRest"] and e["Midi"] >= 0 for e in evs_all)
                    if not has_real:
                        break
                    pv = evs_all[0]["Voice"]
                    tot = sum(e["DurationBeats"] for e in evs_all if e["Voice"] == pv)
                    if abs(tot - new_t) < 0.15 and abs(tot - old_t) >= 0.45:
                        measures[k]["Beats"], measures[k]["BeatType"] = nb, nbt
                        k -= 1
                    else:
                        break

        # 3. Deduplicate HasKeyChange and HasTimeChange: NEVER repeat unchanged key/time at start of every line!
        prev_fifths = measures[0]["KeyFifths"]
        prev_b, prev_bt = measures[0]["Beats"], measures[0]["BeatType"]
        measures[0]["HasKeyChange"] = False
        measures[0]["HasTimeChange"] = False
        for i in range(1, len(measures)):
            m = measures[i]
            m["HasKeyChange"] = (m["KeyFifths"] != prev_fifths)
            m["HasTimeChange"] = (m["Beats"] != prev_b or m["BeatType"] != prev_bt)
            prev_fifths = m["KeyFifths"]
            prev_b, prev_bt = m["Beats"], m["BeatType"]

        # 3a. Drop phantom empty bars:
        # (i) phantom clef-only rest bar at start of a system right before an opening '||:' repeat-start!
        # (ii) phantom empty rest bar squeezed between ':||' and '2.' (or between two ':||')!
        cleaned_ms = []
        for i, m in enumerate(measures):
            is_empty_rest = all(e["IsRest"] or e["Midi"] < 0 for e in m["Events"])
            next_is_rep_start = (i + 1 < len(measures) and measures[i + 1].get("LeftBarline") == "repeat-start")
            if is_empty_rest and (m.get("NewSystem") or i == 0) and next_is_rep_start:
                measures[i + 1]["NewSystem"] = m.get("NewSystem", False)
                continue
            prev_is_rep_end = (len(cleaned_ms) > 0 and cleaned_ms[-1].get("RightBarline") == "repeat-end")
            next_is_v2 = (i + 1 < len(measures) and measures[i + 1].get("Volta") == "2.")
            if is_empty_rest and prev_is_rep_end and (next_is_v2 or m.get("RightBarline") == "repeat-end"):
                continue
            cleaned_ms.append(m)
        if len(cleaned_ms) != len(measures):
            for idx_c, mc in enumerate(cleaned_ms):
                mc["Index"] = idx_c
                mc["Number"] = str(idx_c + 1)
            measures[:] = cleaned_ms

        # 3b. Deduplicate Volta brackets, verify physical roof existence, enforce 1./2. pairing, and propagate
        # CONTINUOUS multi-measure Volta roofs across EVERY bar from '1.' to its closing ':||' (1.cont / 1.end)!
        # CRITICAL ANTI-HALLUCINATION RULE: if zoomed visual verification ran on this score, NEVER keep a homr-hallucinated
        # Volta bracket on a bar that has NO physical horizontal roof line above the staff (HasVoltaRoof == False)!
        any_roof_audited = any(m.get("_VoltaAudited") for m in measures)
        if any_roof_audited:
            for m in measures:
                if m.get("Volta") and not m.get("HasVoltaRoof"):
                    m["Volta"] = ""

        prev_v = ""
        for m in measures:
            v = m.get("Volta", "")
            if v in ("1.", "2.", "3."):
                if v == prev_v:
                    m["Volta"] = ""
                else:
                    prev_v = v
            if m.get("RightBarline") == "repeat-end":
                prev_v = ""
        for i in range(1, len(measures)):
            if measures[i].get("Volta") == "2.":
                # Only pair '2.' if there is an existing ':||' OR an existing '1.' OR physical roof continuity!
                has_rep_or_v1 = (
                    measures[i - 1].get("RightBarline") == "repeat-end"
                    or any(measures[j].get("Volta") == "1." for j in range(max(0, i - 32), i))
                    or measures[i - 1].get("HasVoltaRoof")
                )
                if not has_rep_or_v1:
                    measures[i]["Volta"] = ""
                    continue
                if not measures[i - 1].get("RightBarline"):
                    measures[i - 1]["RightBarline"] = "repeat-end"
                # Find any existing '1.' within 32 bars back
                v1_idx = -1
                for j in range(i - 1, max(-1, i - 33), -1):
                    if measures[j].get("Volta") == "1.":
                        v1_idx = j
                        break
                if v1_idx < 0:
                    v1_idx = i - 1
                # ALWAYS walk backwards along continuous physical Volta roof lines (HasVoltaRoof) across systems
                # so even if homr put '1.' only on the closing bar (m.44), it extends all the way back to m.31!
                k = v1_idx
                while k > max(0, i - 32) and measures[k - 1].get("HasVoltaRoof") and measures[k - 1].get("RightBarline") != "repeat-end":
                    k -= 1
                if k < v1_idx:
                    measures[v1_idx]["Volta"] = ""
                    v1_idx = k
                if v1_idx == i - 1 and i >= 2 and measures[i - 1]["Beats"] == measures[i - 2]["Beats"] and all(e["IsRest"] for e in measures[i - 1]["Events"]) and all(e["IsRest"] for e in measures[i - 2]["Events"]):
                    v1_idx = i - 2
                measures[v1_idx]["Volta"] = "1."

        # Propagate continuous roof for every valid '1.' ending all the way to its closing ':||' bar!
        # Strict music-theory grammar: an orphan '1.' with NO closing ':||' and NO following '2.'/'3.' is a false positive -> strip it!
        for i in range(len(measures)):
            if measures[i].get("Volta") == "1.":
                end_i = i
                found_close = False
                for j in range(i, min(len(measures), i + 32)):
                    if j > i and measures[j].get("LeftBarline") == "repeat-start":
                        break
                    if j > i and measures[j].get("Volta") in ("2.", "3."):
                        end_i = j - 1
                        found_close = True
                        break
                    if measures[j].get("RightBarline") == "repeat-end":
                        end_i = j
                        found_close = True
                        break
                if not found_close:
                    measures[i]["Volta"] = ""
                    # Also strip any stale 1.cont attached to this orphan
                    for k in range(i + 1, min(len(measures), i + 32)):
                        if measures[k].get("Volta") == "1.cont":
                            measures[k]["Volta"] = ""
                        else:
                            break
                elif end_i == i:
                    measures[i]["Volta"] = "1.single"
                elif end_i > i:
                    measures[i]["Volta"] = "1."
                    for k in range(i + 1, end_i):
                        measures[k]["Volta"] = "1.cont"
                    measures[end_i]["Volta"] = "1.end"

        # Propagate continuous roof for multi-measure '2.' endings whenever subsequent bars carry a physical Volta roof!
        for i in range(len(measures)):
            if measures[i].get("Volta") == "2.":
                for k in range(i + 1, min(len(measures), i + 16)):
                    if measures[k].get("Volta") or measures[k].get("LeftBarline") == "repeat-start":
                        break
                    if measures[k].get("HasVoltaRoof"):
                        measures[k]["Volta"] = "2.cont"
                        if measures[k].get("RightBarline") in ("double", "final", "repeat-end"):
                            break
                    else:
                        break

        # 4. Enforce strict rest hygiene, polyphonic voice dedup, global key consistency, and exact measure rhythm integrity!
        if len(measures) >= 4:
            from collections import Counter
            kf_counts = Counter(int(m.get("KeyFifths", 0)) for m in measures)
            modal_kf, modal_n = kf_counts.most_common(1)[0]
            if modal_n >= len(measures) * 0.72:
                for i_k, m_k in enumerate(measures):
                    if int(m_k.get("KeyFifths", 0)) != modal_kf:
                        prev_dbl = (i_k > 0 and measures[i_k - 1].get("RightBarline") in ("double", "repeat-end"))
                        if not prev_dbl:
                            m_k["KeyFifths"] = modal_kf
                            m_k["HasKeyChange"] = False

        for i_m, m in enumerate(measures):
            clean_polyphonic_voices_in_measure(m)
            enforce_measure_rhythm_integrity(m, is_first_measure=(i_m == 0))
            target = m["Beats"] * (4.0 / max(1, m["BeatType"]))
            for e in m["Events"]:
                if e["IsRest"] or e["Midi"] < 0:
                    e["IsRest"] = True
                    e["Articulations"] = ""
                    e["Dynamic"] = ""
            if len(m["Events"]) == 0 or all(e["IsRest"] or e["Midi"] < 0 for e in m["Events"]):
                m["Hairpin"] = ""
            for st_num in range(1, part["StavesCount"] + 1):
                st_evs = [e for e in m["Events"] if e["Staff"] == st_num and not e["IsChord"]]
                if len(st_evs) >= 1 and all(e["IsRest"] for e in st_evs):
                    # Normalize all-rest measures to a single clean full-measure rest so Jianpu renders exact beat count of 0s!
                    first_r = st_evs[0]
                    first_r["DurationBeats"] = target
                    first_r["IsMeasureRest"] = True
                    first_r["Dots"] = 0
                    first_r["Articulations"] = ""
                    first_r["Dynamic"] = ""
                    m["Events"] = [e for e in m["Events"] if e["Staff"] != st_num] + [first_r]
            m.pop("_VoltaAudited", None)


def _score_system_candidate(sys_meas, st_cnt, expected_staves):
    """Score a per-system TrOMR candidate using music-theory beat/staff consistency."""
    if not sys_meas:
        return -1e9
    score = 0.0
    if st_cnt >= expected_staves:
        score += 50.0
    else:
        score -= 40.0 * (expected_staves - st_cnt)
    # Penalize phantom empty rest bars adjacent to repeat barlines so multi-scale inference picks the cleanest TrOMR pass!
    for idx_m, m in enumerate(sys_meas):
        is_emp = all(e["IsRest"] or e["Midi"] < 0 for e in m["Events"])
        if is_emp and idx_m == 0 and len(sys_meas) >= 2 and sys_meas[1].get("LeftBarline") == "repeat-start":
            score -= 35.0
        if is_emp and idx_m > 0 and sys_meas[idx_m - 1].get("RightBarline") == "repeat-end":
            score -= 35.0
        beats = m.get("Beats", 4)
        btype = max(1, m.get("BeatType", 4))
        target = beats * (4.0 / btype)
        if beats > 6 and btype == 4:
            score -= 25.0
        for s_num in range(1, expected_staves + 1):
            evs_all = [e for e in m["Events"] if e["Staff"] == s_num and not e["IsChord"]]
            if not evs_all:
                score -= 10.0
                continue
            pv = evs_all[0]["Voice"]
            evs = [e for e in evs_all if e["Voice"] == pv]
            tot = sum(e["DurationBeats"] for e in evs)
            err = abs(tot - target)
            if err < 0.15:
                score += 10.0
            elif err < 0.55:
                score += 4.0
            else:
                score -= 8.0 * min(4.0, err)
    return score


def _run_homr_on_system(homr_exe, work_dir, p_idx, s_i, sys_st, gray, gray_dark, g_meas_start, next_id, prev_sys_bot=None, next_sys_top=None):
    """Run TrOMR on a single cropped system normalized to optimal staff-space d≈13.0px, with strict non-overlapping
    vertical bounds (never bleeds into adjacent systems -> zero repeated passages!) and multi-scale self-verification."""
    gh, gw = gray.shape
    d_s = float(np.median([s["d"] for s in sys_st]))
    pad_y = max(24, int(round(d_s * 6.8)))
    sy0 = max(0, int(round(sys_st[0]["lines"][0] - pad_y)))
    sy1 = min(gh, int(round(sys_st[-1]["lines"][4] + pad_y)))
    # CRITICAL: Clamp strictly inside midpoint between neighboring systems so adjacent staves NEVER leak in and repeat!
    if prev_sys_bot is not None:
        mid_top = int(round(0.5 * (prev_sys_bot + sys_st[0]["lines"][0]))) + 2
        sy0 = max(sy0, min(int(round(sys_st[0]["lines"][0] - d_s * 0.8)), mid_top))
    if next_sys_top is not None:
        mid_bot = int(round(0.5 * (sys_st[-1]["lines"][4] + next_sys_top))) - 2
        sy1 = min(sy1, max(int(round(sys_st[-1]["lines"][4] + d_s * 0.8)), mid_bot))
    if sy1 <= sy0 + 16:
        sy0 = max(0, int(round(sys_st[0]["lines"][0] - d_s * 1.5)))
        sy1 = min(gh, int(round(sys_st[-1]["lines"][4] + d_s * 1.5)))
    raw_crop = gray[sy0:sy1, :]
    dark_crop = gray_dark[sy0:sy1, :]
    expected_staves = len(sys_st)

    # Candidate passes: (target_d, use_dark, tag)
    # Primary pass targets d=13.0px on clean grayscale (TrOMR's sweet spot); if music-theory check finds any anomaly,
    # automatically runs extra verification passes at d=14.5px and d=12.0px (darkened) and picks the cleanest result!
    passes = [
        (13.0, False, "d13"),
        (12.5, True, "d125_dk"),
    ]
    if torch.cuda.is_available():
        passes.insert(1, (14.5, False, "d145"))
    best = None
    best_sc = -1e18

    for t_d, use_dark, tag in passes:
        src = dark_crop if use_dark else raw_crop
        if use_dark:
            # Sharpen faint ledger lines, dense 32nd flags & tiny accidentals (#/x/♮) on hard scores
            _bl = cv2.GaussianBlur(src, (0, 0), 1.0)
            src = cv2.addWeighted(src, 1.35, _bl, -0.35, 0)
        if d_s < 11.0 or d_s > 15.0 or tag != "d13":
            sc = t_d / max(4.0, d_s)
            sc = max(0.40, min(2.60, sc))
            interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
            crop = cv2.resize(src, (max(32, int(round(src.shape[1] * sc))), max(32, int(round(src.shape[0] * sc)))), interpolation=interp)
        else:
            crop = src

        pad_b = 44
        padded = cv2.copyMakeBorder(crop, pad_b, pad_b, 40, 40, cv2.BORDER_CONSTANT, value=255)
        sys_img = os.path.join(work_dir, f"p{p_idx + 1}_sys{s_i + 1}_{tag}.png")
        cv2.imwrite(sys_img, padded)

        run_homr_image(sys_img, homr_exe=homr_exe, work_dir=work_dir)
        xml_path = os.path.join(work_dir, f"p{p_idx + 1}_sys{s_i + 1}_{tag}.musicxml")
        if not os.path.exists(xml_path):
            continue
        sys_meas, st_cnt, nid_out = parse_musicxml_to_measures(
            xml_path, p_idx, g_meas_start, next_id, expected_staves=expected_staves)
        cand_sc = _score_system_candidate(sys_meas, st_cnt, expected_staves)
        if cand_sc > best_sc:
            best_sc = cand_sc
            best = (sys_meas, st_cnt, nid_out)

        # If primary pass already passed nearly every measure with valid beats & full staves, no need to re-run
        perfect_target = 50.0 + len(sys_meas) * expected_staves * 10.0
        if len(sys_meas) >= 1 and cand_sc >= perfect_target - 12.0:
            break

    return best


_UNET_CACHE = None


def _get_cached_unet():
    global _UNET_CACHE
    if _UNET_CACHE is None:
        ckpt = os.path.join(HERE, "omr_unet.pt")
        if os.path.exists(ckpt):
            m = TinyUNet(NCLS)
            m.load_state_dict(torch.load(ckpt, map_location="cpu"))
            m.eval()
            _UNET_CACHE = m
    return _UNET_CACHE


def recognize_hybrid(input_paths, progress_cb=None, cancel_cb=None, stats_cb=None):
    import time as _time
    _t0 = _time.perf_counter()
    _t_pre = 0.0
    _t_omr = 0.0
    _t_unet = 0.0

    def _emit(msg):
        try:
            print(msg, flush=True)
        except Exception:
            pass
        if progress_cb:
            try:
                progress_cb(msg)
            except Exception:
                pass

    def _emit_stats(**kw):
        if stats_cb:
            try:
                stats_cb(kw)
            except Exception:
                pass

    if isinstance(input_paths, str):
        input_paths = [input_paths]
    homr_exe = find_homr_exe()
    if not homr_exe:
        try:
            import homr.main  # noqa: F401
        except Exception:
            raise RuntimeError("homr.exe not found")

    grays = []
    for ip in input_paths:
        grays.extend(load_pages_clean_gray(ip))
    n_pages = max(1, len(grays))
    _emit_stats(totalPages=n_pages, curPage=1, completedPages=0, curSys=0, totalSys=0, pageFrac=0.02, phase="load")
    title = os.path.splitext(os.path.basename(input_paths[0]))[0]
    score = {
        "Title": title, "Subtitle": "", "Composer": "", "Instrument": "",
        "TempoText": "", "TempoBpm": 0.0, "Software": "HybridOMR V2 (TrOMR + U-Net + deskew + music21)",
        "Parts": [],
    }
    part = {"Id": "P1", "Name": "Part 1", "StavesCount": 1, "Measures": []}

    # Reuse warm cached 61-class U-Net in RAM across recognitions (zero cold-start reload!)
    unet_model = _get_cached_unet()

    work_dir = tempfile.mkdtemp(prefix="hybrid_omr_")
    try:
        next_id = 1
        page_8va_carry = False
        for p_idx, gray in enumerate(grays):
            if cancel_cb and cancel_cb():
                raise RuntimeError("cancelled")
            _tp0 = _time.perf_counter()
            gray, skew_deg = v2p.deskew_image_v2(gray, fallback_fn=deskew_gray_if_needed)
            if abs(skew_deg) >= 0.22:
                _emit(f"HybridOMR V2: page {p_idx + 1} auto-deskewed by {skew_deg:+.2f} deg")
            gray_dark = darken_light_staff_ink(gray)
            raw_staves, _ = detect_staves_raw(gray_dark)
            systems = group_into_systems(gray_dark, raw_staves) if raw_staves else []
            _t_pre += _time.perf_counter() - _tp0

            page_measures = []
            sys_meas_counts = []
            if len(systems) >= 1:
                n_sys = len(systems)
                _emit(f"HybridOMR: page {p_idx + 1}/{n_pages} -> detected {n_sys} system(s), running per-system normalized TrOMR...")
                _emit_stats(totalPages=n_pages, curPage=p_idx + 1, completedPages=p_idx, curSys=0, totalSys=n_sys, pageFrac=0.05, phase="omr")
                for s_i, sys_st in enumerate(systems):
                    if cancel_cb and cancel_cb():
                        raise RuntimeError("cancelled")
                    _ts0 = _time.perf_counter()
                    prev_bot = systems[s_i - 1][-1]["lines"][4] if s_i > 0 else None
                    next_top = systems[s_i + 1][0]["lines"][0] if s_i + 1 < n_sys else None
                    res = _run_homr_on_system(
                        homr_exe, work_dir, p_idx, s_i, sys_st, gray, gray_dark,
                        len(part["Measures"]) + len(page_measures), next_id,
                        prev_sys_bot=prev_bot, next_sys_top=next_top)
                    _t_omr += _time.perf_counter() - _ts0
                    if res is not None:
                        sys_meas, st_cnt, next_id = res
                        if (s_i > 0 or p_idx > 0) and sys_meas:
                            sys_meas[0]["NewSystem"] = True
                            sys_meas[0]["NewPage"] = False
                        if st_cnt > part["StavesCount"]:
                            part["StavesCount"] = st_cnt
                        page_measures.extend(sys_meas)
                        sys_meas_counts.append(len(sys_meas))
                    else:
                        print(f"homr skipped sys {s_i + 1} -> emitting H-bar rest placeholder for U-Net expansion", flush=True)
                        prev_m = page_measures[-1] if page_measures else (part["Measures"][-1] if part["Measures"] else None)
                        p_b = prev_m["Beats"] if prev_m else 4
                        p_bt = prev_m["BeatType"] if prev_m else 4
                        p_kf = prev_m["KeyFifths"] if prev_m else 0
                        p_idx_g = len(part["Measures"]) + len(page_measures)
                        ph_bar = {
                            "Index": p_idx_g, "Number": str(p_idx_g + 1),
                            "NewSystem": (s_i > 0 or p_idx > 0), "NewPage": False,
                            "HasKeyChange": False, "KeyFifths": p_kf, "KeyMode": "major",
                            "HasTimeChange": False, "Beats": p_b, "BeatType": p_bt,
                            "Divisions": 1, "TempoBpm": 0.0, "TempoText": "", "RehearsalMark": "",
                            "Volta": "", "Clef": "G", "Hairpin": "", "MultiMeasureRestCount": 0,
                            "LeftBarline": "", "RightBarline": "", "_HomrPlaceholder": True,
                            "Events": [{
                                "Id": next_id, "Staff": 1, "Voice": "1",
                                "StartBeat": 0.0, "DurationBeats": p_b * (4.0 / max(1, p_bt)),
                                "IsRest": True, "IsMeasureRest": True, "IsChord": False, "IsGrace": False,
                                "Step": "", "Alter": 0, "Octave": 4, "Midi": -1,
                                "NoteType": "whole", "Dots": 0, "TupletActual": 0, "TupletNormal": 0, "TupletAction": "",
                                "BeamGroupId": 0, "TieStart": False, "TieStop": False, "SlurStart": False, "SlurStop": False,
                                "Articulations": "", "Lyric": "", "Dynamic": "", "ExpressionText": "",
                            }],
                        }
                        next_id += 1
                        page_measures.append(ph_bar)
                        sys_meas_counts.append(1)
                    # Real per-system progress inside this page's 100/N slice (0.05 -> 0.82)
                    _emit(f"正在识别第 {p_idx + 1}/{n_pages} 页（第 {s_i + 1}/{n_sys} 行谱表）...")
                    _emit_stats(
                        totalPages=n_pages, curPage=p_idx + 1, completedPages=p_idx,
                        curSys=s_i + 1, totalSys=n_sys,
                        pageFrac=0.05 + 0.77 * ((s_i + 1) / float(n_sys)),
                        phase="omr",
                    )
            else:
                _emit_stats(totalPages=n_pages, curPage=p_idx + 1, completedPages=p_idx, curSys=0, totalSys=1, pageFrac=0.10, phase="omr")
                _ts0 = _time.perf_counter()
                img_path = os.path.join(work_dir, f"page_{p_idx + 1}.png")
                cv2.imwrite(img_path, gray)
                run_homr_image(img_path, homr_exe=homr_exe, work_dir=work_dir, timeout=180)
                _t_omr += _time.perf_counter() - _ts0
                xml_path = os.path.join(work_dir, f"page_{p_idx + 1}.musicxml")
                if os.path.exists(xml_path):
                    page_measures, st_cnt, next_id = parse_musicxml_to_measures(
                        xml_path, p_idx, len(part["Measures"]), next_id)
                    if p_idx > 0 and page_measures:
                        page_measures[0]["NewSystem"] = True
                        page_measures[0]["NewPage"] = False
                    if st_cnt > part["StavesCount"]:
                        part["StavesCount"] = st_cnt
                _emit_stats(totalPages=n_pages, curPage=p_idx + 1, completedPages=p_idx, curSys=1, totalSys=1, pageFrac=0.82, phase="omr")

            # Pre-inherit active meter from previous page BEFORE zoomed auditing so MeasureAuditor targets exact beats!
            if part["Measures"] and page_measures:
                prev_b = part["Measures"][-1].get("Beats", 4)
                prev_bt = part["Measures"][-1].get("BeatType", 4)
                for pm_i in page_measures:
                    if not pm_i.get("_VisualTimeConfirmed"):
                        pm_i["Beats"], pm_i["BeatType"] = prev_b, prev_bt

            if unet_model is not None and page_measures:
                _tu0 = _time.perf_counter()
                _emit(f"HybridOMR: running per-measure 2x zoomed TTA + geometric mark verification on page {p_idx + 1}/{n_pages}...")
                _emit_stats(totalPages=n_pages, curPage=p_idx + 1, completedPages=p_idx, curSys=len(systems), totalSys=max(1, len(systems)), pageFrac=0.85, phase="unet")
                page_8va_carry = enrich_page_with_unet(
                    gray_dark, page_measures, unet_model, page_idx=p_idx,
                    sys_meas_counts=sys_meas_counts if sys_meas_counts else None,
                    homr_exe=homr_exe, work_dir=work_dir, raw_gray=gray,
                    open_8va_in=page_8va_carry)
                _t_unet += _time.perf_counter() - _tu0

            part["Measures"].extend(page_measures)
            # Page p_idx + 1 is 100% DONE -> exact (p_idx + 1) * (100 / N)%!
            _emit_stats(totalPages=n_pages, curPage=p_idx + 1, completedPages=p_idx + 1, curSys=len(systems), totalSys=max(1, len(systems)), pageFrac=1.0, phase="page_done")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if not part["Measures"]:
        raise RuntimeError("HybridOMR produced 0 measures")

    _tv0 = _time.perf_counter()
    score["Parts"].append(part)
    validate_meter_and_rests(score)
    v2_stats = v2p.GlobalTheoryStateMachine().process_score(score)
    _t_val = _time.perf_counter() - _tv0
    _t_tot = _time.perf_counter() - _t0
    _emit(f"HybridOMR V2 TheoryStateMachine: {v2_stats['valid']}/{v2_stats['total']} bars valid, {v2_stats['repaired']} repaired, {v2_stats['ties_healed']} ties healed")
    print(f"[OMR Profile] total={_t_tot:.2f}s | pre={_t_pre:.2f}s | omr={_t_omr:.2f}s | unet+ocr+audit={_t_unet:.2f}s | theory={_t_val:.3f}s", flush=True)
    return score


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: hybrid_omr.py <input_pdf_or_img> <output_score_json> OR hybrid_omr.py --out <output_score_json> <img1> [img2 ...]")
        sys.exit(1)
    if sys.argv[1] == "--out":
        if len(sys.argv) < 4:
            print("Usage: hybrid_omr.py --out <output_score_json> <img1> [img2 ...]")
            sys.exit(1)
        out_json = sys.argv[2]
        in_paths = sys.argv[3:]
    else:
        in_paths = [sys.argv[1]]
        out_json = sys.argv[2]
    sc = recognize_hybrid(in_paths)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(sc, f, ensure_ascii=False)
    print("HybridOMR done: measures =", len(sc["Parts"][0]["Measures"]))
