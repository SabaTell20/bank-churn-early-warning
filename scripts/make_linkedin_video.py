"""Build the 1080x1080 LinkedIn showcase video for the Bank Churn Early-Warning project.

    Preview (no ElevenLabs call, estimated timings, silent):
        .\\.venv\\Scripts\\python.exe scripts\\make_linkedin_video.py --preview
    Final (ElevenLabs voice, cached per scene, burned-in subtitles):
        .\\.venv\\Scripts\\python.exe scripts\\make_linkedin_video.py --voice "<voice name>"

The ElevenLabs key is read from .env (ELEVENLABS_API_KEY) and is never printed, logged or saved elsewhere.
Every number shown on screen comes from README.md / outputs; see SCENE TEXT below.
"""
import argparse
import base64
import json
import math
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "outputs" / "video_build"
AUDIO_DIR = BUILD / "audio"
PANELS = BUILD / "panels"
FIG = ROOT / "outputs" / "figures"
FINAL_PATH = ROOT / "outputs" / "linkedin_video.mp4"
PREVIEW_PATH = BUILD / "preview_silent.mp4"

W = H = 1080
FPS = 30
SR = 44100
LEAD, TAIL = 0.45, 0.60          # silence before / after each scene's narration (seconds)
FADE = 0.40                      # scene fade in/out
TARGET_MIN, TARGET_MAX = 50.0, 60.0

# Bank style: navy and white
NAVY = (11, 31, 58)
NAVY_2 = (19, 48, 90)
WHITE = (255, 255, 255)
ACCENT = (110, 178, 255)
MUTED = (169, 188, 214)

FONT_DIR = Path("C:/Windows/Fonts")
F_BOLD = str(FONT_DIR / "segoeuib.ttf")
F_SEMI = str(FONT_DIR / "seguisb.ttf") if (FONT_DIR / "seguisb.ttf").exists() else F_BOLD
F_REG = str(FONT_DIR / "segoeui.ttf")

CONTENT_TOP, CONTENT_BOTTOM = 130, 830     # visuals live here; subtitles sit below


# ----------------------------------------------------------------------------- script & subtitles
SCRIPT = json.loads((ROOT / "scripts" / "video_script.json").read_text(encoding="utf-8"))

# Spoken words -> digits for the on-screen subtitles (much faster to read when muted)
SUBTITLE_DIGITS = [
    ("ten thousand", "10,000"), ("About twenty percent", "About 20%"), ("riskiest twenty percent", "riskiest 20%"),
    ("fifty-one to sixty", "51 to 60"), ("two products", "2 products"), ("four models", "4 models"),
    ("zero point eight seven", "0.87"), ("forty-eight to sixty-six percent", "48% to 66%"),
    ("sixty-three percent", "63%"),
]


def to_display(text):
    for spoken, shown in SUBTITLE_DIGITS:
        text = text.replace(spoken, shown)
    return text


def sentence_spans(text):
    """(start, end) character spans of sentences in the narration."""
    spans, start = [], 0
    for m in re.finditer(r"[.?!](\s+|$)", text):
        spans.append((start, m.end()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def subtitle_chunks(text):
    """Sentences, split at a comma if the displayed sentence is too long for two lines."""
    chunks = []
    for s, e in sentence_spans(text):
        piece = text[s:e]
        commas = [i + 1 for i, ch in enumerate(piece) if ch == ","]
        if len(to_display(piece).strip()) > 72 and commas:
            cut = s + min(commas, key=lambda c: abs(c - len(piece) / 2))   # comma closest to the middle
            chunks += [(s, cut), (cut, e)]
        else:
            chunks.append((s, e))
    return chunks


# ----------------------------------------------------------------------------- ElevenLabs
def read_api_key():
    env = ROOT / ".env"
    if not env.exists():
        sys.exit("No .env file found. Create it with ELEVENLABS_API_KEY=... (see README).")
    for line in env.read_text(encoding="utf-8-sig").splitlines():
        if line.strip().startswith("ELEVENLABS_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"').strip("'")
            if key:
                return key
    sys.exit("ELEVENLABS_API_KEY is empty in .env. Paste your key after the = sign and save the file.")


VOICE_ID_OVERRIDE = None

PREMADE_VOICES = {  # public IDs of ElevenLabs library voices; avoids needing the voices_read permission
    "sarah": "EXAVITQu4vr4xnSDxMaL",     # IDs confirmed by the user from the ElevenLabs website
    "jessica": "cgSgspJ2msm6clMCkdW9",
    "alice": "Xb7hH8MSUJpSbSDYk0k2",
}


def resolve_voice(key, name):
    if VOICE_ID_OVERRIDE:                       # --voice-id given: no lookup, no voices_read permission needed
        return VOICE_ID_OVERRIDE, name
    if name.lower() in PREMADE_VOICES:
        return PREMADE_VOICES[name.lower()], name
    import requests
    r = requests.get("https://api.elevenlabs.io/v1/voices", headers={"xi-api-key": key}, timeout=30)
    if r.status_code != 200:
        sys.exit(f"ElevenLabs /voices failed: HTTP {r.status_code} {r.text[:200]}")
    voices = r.json().get("voices", [])
    for v in voices:
        if v["name"].lower() == name.lower() or v["name"].lower().startswith(name.lower() + " "):
            return v["voice_id"], v["name"]
    sys.exit(f"Voice '{name}' not found. Available: {', '.join(sorted(v['name'] for v in voices))}")


MODEL_ID = "eleven_multilingual_v2"
VOICE_SETTINGS = {"stability": 0.35, "similarity_boost": 0.75, "style": 0.35, "use_speaker_boost": True}
SAMPLES_DIR = BUILD / "samples"


def tts_text(s):
    """Text sent to ElevenLabs: extra commas for pauses, R-O-C A-U-C spelled out. Subtitles keep 'narration'."""
    return s.get("tts", s["narration"])


def _request_signature(s, voice_id):
    return {"tts": tts_text(s), "voice_id": voice_id, "model": MODEL_ID, "settings": VOICE_SETTINGS}


def _tts_request(key, voice_id, s):
    import requests
    r = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps",
        params={"output_format": "mp3_44100_128"},
        headers={"xi-api-key": key, "Content-Type": "application/json"},
        json={"text": tts_text(s), "model_id": MODEL_ID, "voice_settings": VOICE_SETTINGS},
        timeout=120,
    )
    if r.status_code != 200:
        sys.exit(f"ElevenLabs TTS failed for scene {s['scene']}: HTTP {r.status_code} {r.text[:300]}")
    return r.json()


def _save_clip(data, s, voice_name, voice_id, mp3, meta):
    mp3.write_bytes(base64.b64decode(data["audio_base64"]))
    meta.write_text(json.dumps({**_request_signature(s, voice_id), "text": s["narration"], "voice": voice_name,
                                "alignment": data.get("alignment")}, indent=1), encoding="utf-8")


def _matches(meta_path, s, voice_id):
    if not meta_path.exists():
        return False
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    return all(m.get(k) == v for k, v in _request_signature(s, voice_id).items())


def sample_voice(scene_no, voice_name):
    """Generate ONE scene with one voice for comparison (outputs/video_build/samples). Cached too."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    s = next(x for x in SCRIPT if x["scene"] == scene_no)
    key = read_api_key()
    voice_id, _ = resolve_voice(key, voice_name)
    mp3 = SAMPLES_DIR / f"scene{scene_no}_{voice_name}.mp3"
    meta = SAMPLES_DIR / f"scene{scene_no}_{voice_name}.json"
    if mp3.exists() and _matches(meta, s, voice_id):
        print(f"{mp3.name}: cached, no credits used")
        return mp3
    _save_clip(_tts_request(key, voice_id, s), s, voice_name, voice_id, mp3, meta)
    print(f"{mp3.name}: generated ({len(tts_text(s))} characters sent)")
    return mp3


def generate_voice(voice_name):
    """One ElevenLabs request per scene, cached: re-running never spends credits twice for the same request.
    A matching comparison sample (from --sample) is reused instead of paying for it again."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    key = read_api_key()
    voice_id, real_name = resolve_voice(key, voice_name)
    print(f"Voice: {real_name} | model {MODEL_ID} | settings {VOICE_SETTINGS}")
    chars_sent = 0
    for s in SCRIPT:
        mp3, meta = AUDIO_DIR / f"scene_{s['scene']}.mp3", AUDIO_DIR / f"scene_{s['scene']}.json"
        if mp3.exists() and _matches(meta, s, voice_id):
            print(f"scene {s['scene']}: cached, no credits used")
            continue
        smp3 = SAMPLES_DIR / f"scene{s['scene']}_{voice_name}.mp3"
        smeta = SAMPLES_DIR / f"scene{s['scene']}_{voice_name}.json"
        if smp3.exists() and _matches(smeta, s, voice_id):
            mp3.write_bytes(smp3.read_bytes())
            meta.write_text(smeta.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"scene {s['scene']}: reused comparison sample, no credits used")
            continue
        _save_clip(_tts_request(key, voice_id, s), s, voice_name, voice_id, mp3, meta)
        chars_sent += len(tts_text(s))
        print(f"scene {s['scene']}: generated ({len(tts_text(s))} characters)")
    print(f"Characters sent to ElevenLabs this run: {chars_sent}")


def decode_mp3(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


# ----------------------------------------------------------------------------- timeline
def char_times(text, alignment, speech_len, spoken=None):
    """Start time (s) of every character of the SUBTITLE text.
    The alignment belongs to the spoken (tts) text, which has extra commas and 'R-O-C A-U-C'; each subtitle
    character is mapped to its matching spoken character with difflib, so subtitles stay in sync."""
    import difflib
    spoken = spoken or text
    if not (alignment and len(alignment.get("characters", [])) == len(spoken)):
        return [speech_len * i / max(len(text), 1) for i in range(len(text))]
    starts = alignment["character_start_times_seconds"]
    mapping = [None] * len(text)
    sm = difflib.SequenceMatcher(None, text.lower(), spoken.lower(), autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            mapping[a + k] = b + k
    last = 0                                   # characters with no exact match borrow the previous match
    for i in range(len(text)):
        if mapping[i] is None:
            mapping[i] = last
        last = mapping[i]
    return [starts[j] for j in mapping]


def build_timeline(use_audio):
    scenes, t = [], 0.0
    for s in SCRIPT:
        text = s["narration"]
        if use_audio:
            samples = decode_mp3(AUDIO_DIR / f"scene_{s['scene']}.mp3")
            alignment = json.loads((AUDIO_DIR / f"scene_{s['scene']}.json").read_text(encoding="utf-8"))["alignment"]
        else:
            samples, alignment = None, None
        speech = len(samples) / SR if samples is not None else len(text.split()) / 2.5
        scenes.append({"scene": s["scene"], "text": text, "speech": speech, "samples": samples,
                       "times": char_times(text, alignment, speech, spoken=tts_text(s))})

    # Adjust the pauses so the whole video lands in 50-60 s
    speech_total = sum(sc["speech"] for sc in scenes)
    lead, tail = LEAD, TAIL
    total = speech_total + len(scenes) * (lead + tail)
    if total > TARGET_MAX - 0.5:
        scale = max(0.35, (TARGET_MAX - 0.5 - speech_total) / (len(scenes) * (lead + tail)))
        lead, tail = lead * scale, tail * scale
    elif total < TARGET_MIN + 0.5:
        extra = (TARGET_MIN + 0.5 - speech_total) / len(scenes) - (lead + tail)
        tail += max(extra, 0)

    for sc in scenes:
        sc["start"] = t
        sc["lead"] = lead
        sc["dur"] = lead + sc["speech"] + tail
        # absolute times of sentence starts and subtitle cues
        sc["sentences"] = [t + lead + sc["times"][a] for a, _ in sentence_spans(sc["text"])]
        chunks = subtitle_chunks(sc["text"])
        cues = []
        for i, (a, b) in enumerate(chunks):
            start = t + lead + sc["times"][a]
            end = (t + lead + sc["times"][chunks[i + 1][0]]) if i + 1 < len(chunks) else (t + lead + sc["speech"] + 0.35)
            cues.append({"start": start, "end": end, "text": to_display(sc["text"][a:b]).strip()})
        sc["cues"] = cues
        t += sc["dur"]
    return scenes, t


# ----------------------------------------------------------------------------- drawing helpers
_font_cache = {}


def font(path, size):
    k = (path, size)
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(path, size)
    return _font_cache[k]


def fit_font(text, path, size, max_w):
    while size > 18 and font(path, size).getlength(text) > max_w:
        size -= 2
    return font(path, size)


def text_layer(lines, max_w=980, align="center", spacing=14):
    """lines: list of (text, font_path, size, colour). Returns an RGBA image just big enough."""
    rendered = []
    for txt, fp, sz, col in lines:
        f = fit_font(txt, fp, sz, max_w)
        ascent, descent = f.getmetrics()          # full line height incl. descenders (g, p, y)
        rendered.append((txt, f, col, f.getlength(txt), ascent + descent))
    width = int(max(r[3] for r in rendered)) + 8
    height = sum(r[4] for r in rendered) + spacing * (len(lines) - 1)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    y = 0
    for txt, f, col, tw, h in rendered:
        x = (width - tw) / 2 if align == "center" else 0
        d.text((x, y), txt, font=f, fill=col, anchor="la")
        y += h + spacing
    return img


def card(img, max_w, max_h, pad=18, radius=22):
    """Put a white-background chart on a rounded white card, scaled to fit."""
    scale = min((max_w - 2 * pad) / img.width, (max_h - 2 * pad) / img.height)
    im = img.convert("RGB").resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    c = Image.new("RGBA", (im.width + 2 * pad, im.height + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(c).rounded_rectangle([0, 0, c.width - 1, c.height - 1], radius=radius, fill=WHITE + (255,))
    c.paste(im, (pad, pad))
    return c


def pill(text, size=30, fg=NAVY, bg=ACCENT, padx=26, pady=12):
    f = font(F_SEMI, size)
    ascent, descent = f.getmetrics()
    w, h = int(f.getlength(text)) + 2 * padx, ascent + descent + 2 * pady
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=h // 2, fill=bg + (255,))
    d.text((w / 2, h / 2), text, font=f, fill=fg, anchor="mm")
    return img


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def with_alpha(img, a):
    if a >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * a)))
    return out


def paste(frame, img, cx, cy, alpha=1.0, dy=0.0):
    if alpha <= 0.002:
        return
    x, y = int(cx - img.width / 2), int(cy - img.height / 2 + dy)
    frame.alpha_composite(with_alpha(img, alpha), (max(x, 0), max(y, 0)))


# ----------------------------------------------------------------------------- scenes (SCENE TEXT)
def load_example_action():
    """A real reason -> action pair from the Power BI export (the riskiest customer)."""
    e = pd.read_csv(ROOT / "outputs" / "churn_risk_scores_powerbi.csv", encoding="utf-8-sig")
    top = e.sort_values("RiskRank").iloc[0]
    return top["TopReason"], top["SuggestedAction"]


def build_assets():
    reason, action = load_example_action()
    A = {
        "header": text_layer([("BANK CHURN EARLY-WARNING SYSTEM", F_SEMI, 24, MUTED)]),
        # 1
        "hook": text_layer([("Which bank customers", F_BOLD, 84, WHITE), ("are about to leave,", F_BOLD, 84, WHITE),
                            ("and why?", F_BOLD, 92, ACCENT)], spacing=6),
        # 2
        "stat_customers": text_layer([("10,000", F_BOLD, 150, WHITE), ("customers", F_SEMI, 46, MUTED)], spacing=0),
        "stat_churn": text_layer([("20.4%", F_BOLD, 150, ACCENT), ("churn", F_SEMI, 46, MUTED)], spacing=0),
        # 3
        "age": card(Image.open(PANELS / "age.png"), 980, 560),
        "products": card(Image.open(PANELS / "products.png"), 980, 560),
        "geography": card(Image.open(PANELS / "geography.png"), 980, 560),
        "cap_age": pill("Ages 51–60 churn the most"),
        "cap_products": pill("2 products churn the least"),
        "cap_geography": pill("Germany churns at double the rate"),
        # 4
        "models": card(Image.open(PANELS / "models_roc.png"), 640, 380),
        "cap_models": text_layer([("4 models compared · 5-fold cross-validation", F_REG, 26, MUTED)]),
        "stat_roc": text_layer([("ROC-AUC 0.871", F_BOLD, 72, WHITE)]),
        "stat_recall": text_layer([("Recall 48% → 66%", F_BOLD, 72, ACCENT)]),
        "cap_test": text_layer([("XGBoost on the unseen test set:", F_SEMI, 30, MUTED)]),
        # 5
        "shap": card(Image.open(FIG / "12_shap_global_importance.png"), 980, 520),
        "cap_shap": pill("SHAP: top churn drivers"),
        "example": text_layer([(f"Reason: {reason}  →  Action: {action}", F_SEMI, 34, WHITE)], max_w=960),
        # 6
        "impact_1": text_layer([("Top 20% → 63% of churners", F_BOLD, 80, WHITE)]),
        "impact_2": text_layer([("3.2× lift", F_BOLD, 96, ACCENT)]),
        "impact_3": text_layer([("EUR 23.6M in balances", F_BOLD, 72, WHITE)]),
        "impact_4": text_layer([("(test sample)", F_REG, 34, MUTED)]),
        # 7
        "dashboard": Image.open(BUILD / "dashboard_hi.png").convert("RGB"),
        "cap_dash": pill("Power BI dashboard for the retention team"),
        # 8
        "stack": text_layer([("Python | scikit-learn | XGBoost | SHAP | Power BI", F_SEMI, 44, ACCENT)], max_w=1000),
        "name": text_layer([("Saba Tell", F_BOLD, 120, WHITE)]),
        "repo": text_layer([("github.com/SabaTell20/bank-churn-early-warning", F_REG, 30, MUTED)]),
    }
    return A


ON_SCREEN_TEXT = [  # for the number check against README.md
    "10,000 customers", "20.4% churn", "Ages 51–60", "2 products", "4 models", "5-fold", "ROC-AUC 0.871",
    "Recall 48% → 66%", "Top 20% → 63% of churners", "3.2× lift", "EUR 23.6M in balances",
]


def appear(t, t0, dur=0.45):
    """Fade-and-rise for an element that appears at time t0 (scene-relative)."""
    p = smooth((t - t0) / dur)
    return p, (1 - p) * 24


def draw_scene(frame, A, sc, t, T):
    """t = time inside the scene, T = scene duration. Absolute sentence times are converted to scene time."""
    k = sc["scene"]
    sent = [s - sc["start"] for s in sc["sentences"]]
    cy = (CONTENT_TOP + CONTENT_BOTTOM) / 2
    if k == 1:
        zoom = 1.0 + 0.03 * (t / T)
        img = A["hook"].resize((int(A["hook"].width * zoom), int(A["hook"].height * zoom)), Image.LANCZOS)
        a, dy = appear(t, 0.1)
        paste(frame, img, W / 2, cy + 20, a, dy)
    elif k == 2:
        a1, d1 = appear(t, 0.15)
        a2, d2 = appear(t, sent[1] if len(sent) > 1 else 1.2)
        paste(frame, A["stat_customers"], W / 2, cy - 140, a1, d1)
        paste(frame, A["stat_churn"], W / 2, cy + 150, a2, d2)
    elif k == 3:
        names = ["age", "products", "geography"]
        starts = [0.0] + sent[1:3]
        for i, n in enumerate(names):
            t_in = starts[i]
            t_out = starts[i + 1] if i + 1 < len(starts) else T + 1
            a_in = smooth((t - t_in) / 0.35) if i > 0 else 1.0
            a_out = 1 - smooth((t - t_out) / 0.35)
            a = min(a_in, a_out)
            if a > 0:
                paste(frame, A["cap_" + n], W / 2, CONTENT_TOP + 40, a)
                paste(frame, A[n], W / 2, cy + 50, a, (1 - a_in) * 18)
    elif k == 4:
        paste(frame, A["models"], W / 2, CONTENT_TOP + 195, 1.0)
        paste(frame, A["cap_models"], W / 2, CONTENT_TOP + 410, 1.0)
        a1, d1 = appear(t, sent[1] if len(sent) > 1 else 1.5)
        a2, d2 = appear(t, sent[2] if len(sent) > 2 else 5.0)
        paste(frame, A["cap_test"], W / 2, CONTENT_TOP + 478, a1)
        paste(frame, A["stat_roc"], W / 2, CONTENT_TOP + 545, a1, d1)
        paste(frame, A["stat_recall"], W / 2, CONTENT_TOP + 640, a2, d2)
    elif k == 5:
        paste(frame, A["cap_shap"], W / 2, CONTENT_TOP + 40, 1.0)
        paste(frame, A["shap"], W / 2, CONTENT_TOP + 340, 1.0)
        a, dy = appear(t, min(T * 0.45, 2.6))
        paste(frame, A["example"], W / 2, CONTENT_BOTTOM - 30, a, dy)
    elif k == 6:
        t2 = sent[1] if len(sent) > 1 else T * 0.6
        for name, t0, y in [("impact_1", 0.15, cy - 200), ("impact_2", t2, cy - 40),
                            ("impact_3", t2 + 0.9, cy + 110), ("impact_4", t2 + 1.2, cy + 190)]:
            a, dy = appear(t, t0)
            paste(frame, A[name], W / 2, y, a, dy)
    elif k == 7:
        img = A["dashboard"]
        p = smooth((t - 0.30 * T) / (0.70 * T))     # hold the full dashboard first, then ...
        zoom = 1.0 + 0.50 * p                       # ... slow zoom in ...
        cxr, cyr = 0.5 + 0.20 * p, 0.5 + 0.18 * p   # ... drifting towards the action list (bottom right)
        cw, ch = img.width / zoom, img.height / zoom
        x0 = min(max(cxr * img.width - cw / 2, 0), img.width - cw)
        y0 = min(max(cyr * img.height - ch / 2, 0), img.height - ch)
        view = img.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch)))
        paste(frame, card(view, 1040, 600, pad=10, radius=16), W / 2, cy + 50, 1.0)
        paste(frame, A["cap_dash"], W / 2, CONTENT_TOP + 40, 1.0)
    elif k == 8:
        a1, d1 = appear(t, 0.1)
        a2, d2 = appear(t, sent[1] if len(sent) > 1 else T * 0.5)
        paste(frame, A["stack"], W / 2, cy - 150, a1, d1)
        paste(frame, A["name"], W / 2, cy + 20, a2, d2)
        paste(frame, A["repo"], W / 2, cy + 130, a2, d2)


# ----------------------------------------------------------------------------- subtitles
def wrap(text, f, max_w):
    """Wrap to lines no wider than max_w. When two lines are needed, split where both lines are about equally
    long, so no lone word (like 'BI.') ends up on its own line."""
    words = text.split()
    if f.getlength(text) <= max_w:
        return [text]
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        wa, wb = f.getlength(a), f.getlength(b)
        if wa <= max_w and wb <= max_w and (best is None or max(wa, wb) < best[0]):
            best = (max(wa, wb), [a, b])
    if best:
        return best[1]
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if f.getlength(trial) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


_sub_cache = {}


def subtitle_image(text):
    if text in _sub_cache:
        return _sub_cache[text]
    size = 44
    f = font(F_SEMI, size)
    lines = wrap(text, f, 900)
    while len(lines) > 2 and size > 32:
        size -= 2
        f = font(F_SEMI, size)
        lines = wrap(text, f, 900)
    line_h = int(size * 1.32)
    w, h = 1000, line_h * len(lines) + 36
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=18, fill=(6, 18, 38, 215))   # semi-transparent navy
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=18, outline=(110, 178, 255, 90), width=2)
    for i, line in enumerate(lines):
        tw = f.getlength(line)
        d.text(((w - tw) / 2, 18 + i * line_h), line, font=f, fill=WHITE)
    _sub_cache[text] = img
    return img


def draw_subtitle(frame, scenes, t_abs):
    for sc in scenes:
        for cue in sc["cues"]:
            if cue["start"] - 0.05 <= t_abs < cue["end"]:
                img = subtitle_image(cue["text"])
                a = min(smooth((t_abs - cue["start"] + 0.05) / 0.15), smooth((cue["end"] - t_abs) / 0.15))
                frame.alpha_composite(with_alpha(img, a), ((W - img.width) // 2, 1015 - img.height))
                return


# ----------------------------------------------------------------------------- render
def write_audio(scenes, total, path):
    out = np.zeros(int(round(total * SR)) + SR, dtype=np.float32)
    for sc in scenes:
        if sc["samples"] is None:
            continue
        i = int(round((sc["start"] + sc["lead"]) * SR))
        out[i:i + len(sc["samples"])] += sc["samples"]
    out = out[:int(round(total * SR))]
    pcm = (np.clip(out, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def render(scenes, total, out_path, audio_path=None, only_frames=None):
    A = build_assets()
    base = Image.new("RGBA", (W, H), NAVY + (255,))
    d = ImageDraw.Draw(base)
    for y in range(H):                       # subtle vertical gradient
        c = tuple(int(NAVY[i] + (NAVY_2[i] - NAVY[i]) * (y / H) * 0.6) for i in range(3))
        d.line([(0, y), (W, y)], fill=c + (255,))
    base.alpha_composite(A["header"], (56, 52))
    d.line([(56, 98), (W - 56, 98)], fill=(110, 178, 255, 255), width=2)

    n_frames = int(round(total * FPS))
    if only_frames is not None:
        frames = only_frames
        proc = None
    else:
        frames = range(n_frames)
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-"]
        if audio_path:
            cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-t", f"{total:.3f}", str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    stills = []
    for fi in frames:
        t_abs = fi / FPS
        sc = next((s for s in scenes if s["start"] <= t_abs < s["start"] + s["dur"]), scenes[-1])
        t, T = t_abs - sc["start"], sc["dur"]
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_scene(layer, A, sc, t, T)
        fade = min(smooth(t / FADE), smooth((T - t) / FADE)) if sc["scene"] != 1 or t > 0 else 0
        if sc["scene"] == 1:
            fade = min(smooth(t / 0.25), smooth((T - t) / FADE))
        frame = base.copy()
        frame.alpha_composite(with_alpha(layer, fade))
        draw_subtitle(frame, scenes, t_abs)
        rgb = frame.convert("RGB")
        if proc:
            proc.stdin.write(rgb.tobytes())
        else:
            stills.append((fi, rgb))
        if proc and fi % (FPS * 10) == 0:
            print(f"  rendered {t_abs:4.0f}s / {total:.0f}s")
    if proc:
        proc.stdin.close()
        if proc.wait() != 0:
            sys.exit("ffmpeg failed")
    return stills


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preview", action="store_true", help="silent preview with estimated timings (no ElevenLabs)")
    g.add_argument("--voice", help="ElevenLabs voice name for the final video")
    ap.add_argument("--voice-id", help="ElevenLabs voice ID (copy from the website) – skips the voice lookup")
    ap.add_argument("--sample", type=int, metavar="SCENE",
                    help="with --voice: generate only this scene as a comparison sample (no video render)")
    ap.add_argument("--stills", action="store_true", help="also save one still per scene for checking")
    args = ap.parse_args()
    global VOICE_ID_OVERRIDE
    VOICE_ID_OVERRIDE = args.voice_id

    if args.sample:
        if not args.voice:
            sys.exit("--sample needs --voice")
        sample_voice(args.sample, args.voice)
        return

    if args.voice:
        generate_voice(args.voice)
    scenes, total = build_timeline(use_audio=bool(args.voice))
    print(f"Total length: {total:.1f}s")
    for sc in scenes:
        print(f"  scene {sc['scene']}: {sc['start']:5.1f}s - {sc['start'] + sc['dur']:5.1f}s  (speech {sc['speech']:.1f}s)")

    out = FINAL_PATH if args.voice else PREVIEW_PATH
    audio = None
    if args.voice:
        audio = BUILD / "voiceover.wav"
        write_audio(scenes, total, audio)
    render(scenes, total, out, audio)
    (BUILD / "timeline.json").write_text(json.dumps(
        [{k: v for k, v in sc.items() if k not in ("samples", "times")} for sc in scenes], indent=1), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")

    if args.stills:
        stills_dir = BUILD / ("stills_final" if args.voice else "stills_preview")
        stills_dir.mkdir(parents=True, exist_ok=True)
        picks = []
        for sc in scenes:
            for frac in (0.3, 0.85):
                picks.append(int((sc["start"] + sc["dur"] * frac) * FPS))
        for fi, img in render(scenes, total, None, only_frames=picks):
            img.save(stills_dir / f"t{fi / FPS:05.1f}s.png")
        print(f"Saved stills to {stills_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
