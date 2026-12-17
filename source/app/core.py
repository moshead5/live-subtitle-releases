"""가사 자막 생성 핵심 로직: 보컬 분리 -> 음성 인식 -> 가사 정렬 -> 자막 입히기."""
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class AppError(Exception):
    """사용자에게 그대로 보여 줄 오류."""


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Cue:
    start: float
    end: float
    text: str
    review: str = ""  # 비어 있지 않으면 사람이 확인해야 하는 이유


# ---------------------------------------------------------------- 음성 처리

SR = 44100


def ffmpeg(args, data=None, cwd=None):
    from imageio_ffmpeg import get_ffmpeg_exe
    io = {"input": data} if data is not None else {"stdin": subprocess.DEVNULL}
    p = subprocess.run([get_ffmpeg_exe(), "-y", "-v", "error", *map(str, args)],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **io)
    if p.returncode:
        raise AppError("영상 처리 실패:\n" + p.stderr.decode("utf-8", "replace")[-800:])
    return p.stdout


def load_audio(video):
    raw = ffmpeg(["-i", video, "-map", "0:a:0", "-f", "f32le", "-ac", 2, "-ar", SR, "-"])
    audio = np.frombuffer(raw, np.float32).reshape(-1, 2).T
    if audio.shape[1] < SR:
        raise AppError("영상에 소리가 없거나 너무 짧습니다.")
    return audio


def to_16k(audio):
    raw = ffmpeg(["-f", "f32le", "-ac", 2, "-ar", SR, "-i", "-",
                  "-f", "f32le", "-ac", 1, "-ar", 16000, "-"],
                 data=audio.T.astype(np.float32).tobytes())
    return np.frombuffer(raw, np.float32)


def separate_vocals(audio, progress, model=None):
    """반주와 관객 소리를 줄이고 보컬만 남긴다. 긴 영상도 되도록 1분씩 처리한다."""
    import torch
    from demucs.apply import apply_model
    if model is None:
        from demucs.pretrained import get_model
        model = get_model("htdemucs")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n, size, ctx = audio.shape[1], 60 * SR, 4 * SR
    out = np.zeros_like(audio)
    scale = float(audio.std()) + 1e-8
    k = model.sources.index("vocals")
    for s in range(0, n, size):
        lo, hi = max(0, s - ctx), min(n, s + size + ctx)
        with torch.no_grad():
            x = torch.from_numpy(audio[:, lo:hi] / scale)[None]
            y = apply_model(model, x, device=device, split=True, overlap=0.1)[0, k]
        e = min(n, s + size)
        out[:, s:e] = y[:, s - lo:e - lo].cpu().numpy() * scale
        progress(e / n)
    return out


def load_whisper(name, device="cpu", compute="int8"):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device=device, compute_type=compute)


def transcribe(model, audio16k, lang, progress):
    total = len(audio16k) / 16000
    segments, _ = model.transcribe(
        audio16k, language=lang, word_timestamps=True, beam_size=5,
        condition_on_previous_text=False,      # 같은 구절을 무한 반복하는 오류 방지
        hallucination_silence_threshold=2.0,   # 간주에서 없는 가사를 만드는 오류 방지
    )
    out = []
    for s in segments:
        ws = [Word(w.word, w.start, w.end) for w in s.words or []]
        out.append(ws)
        progress(min(1.0, s.end / total))
    return out


JA = re.compile("[\u3040-\u30ff\u3400-\u9fff々]")
KO = re.compile("[가-힣]")


def lyric_groups(text, size=0):
    """가사를 자막 단위로 묶는다: [[원문, 발음, 번역], ...]. size=0이면 자동.

    자동: 일본어가 있는 가사는 한글이 없는 줄을 원문으로 보고, 뒤따르는 한글 줄을
    두 개까지 발음과 번역으로 묶는다. 빈 줄은 무시한다. 일본어가 없으면 한 줄씩.
    """
    lines = lyric_lines(text)
    if size:
        return [lines[i:i + size] for i in range(0, len(lines), size)]
    if not re.search("[\u3040-\u30ff]", text):
        return [[s] for s in lines]
    out = []
    for s in lines:
        if KO.search(s) and out and len(out[-1]) < 3 and not KO.search(out[-1][0]):
            out[-1].append(s)
        else:
            out.append([s])
    return out


def line_scales(text, style):
    """줄별 글자 크기 비율. 원문(+발음)+한글 번역 자막만 줄마다 다르게 한다."""
    lines = text.split("\n")
    n = len(lines)
    if n < 2 or KO.search(lines[0]) or not KO.search(lines[-1]):
        return [1.0] * n
    return [style.orig / 100] + [style.pron / 100] * (n - 2) + [1.0]


def lyric_lines(text):
    """빈 줄과 [Verse 1] 같은 구간 표시는 제외한다."""
    return [s.strip() for s in text.splitlines()
            if any(c.isalnum() for c in s) and not re.fullmatch(r"\s*\[.*\]\s*", s)]


# ---------------------------------------------------------------- 가사 정렬

_tokenizer = None


def ja_units(text):
    """일본어를 읽는 소리(가타카나)로 바꾼다. '弱い'와 'よわい'를 같게 보기 위함이다."""
    global _tokenizer
    if _tokenizer is None:
        from janome.tokenizer import Tokenizer
        _tokenizer = Tokenizer()
    out, at = [], 0
    for tok in _tokenizer.tokenize(text):
        at = text.find(tok.surface, at)
        read = tok.phonetic
        if not JA.search(tok.surface) or read == "*":
            read = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in tok.surface)
        n = len(read)
        out += [(c, at + k * len(tok.surface) // n) for k, r in enumerate(read)
                for c in unicodedata.normalize("NFKC", r).lower() if c.isalnum()]
        at += len(tok.surface)
    return out


def units(text):
    """비교 단위로 분해: [(글자, 원문 위치)]. 공백과 문장부호는 무시한다."""
    if JA.search(text) and not KO.search(text):
        return ja_units(text)
    return [(c, i) for i, ch in enumerate(text)
            for c in unicodedata.normalize("NFKC", ch).lower() if c.isalnum()]


def jamo(c):
    o = ord(c) - 0xAC00
    return (o // 588, o % 588 // 28, o % 28) if 0 <= o < 11172 else None


def char_cost(a, b):
    """0=같음, 1=다름. 한글은 초성/중성/종성 단위로 부분 점수를 준다."""
    if a == b:
        return 0.0
    ja, jb = jamo(a), jamo(b)
    if ja and jb:
        return 0.2 + 0.8 * (0.4 * (ja[0] != jb[0]) + 0.4 * (ja[1] != jb[1])
                            + 0.2 * (ja[2] != jb[2]))
    if "ァ" <= a <= "ー" and "ァ" <= b <= "ー":
        if kana_base(a) == kana_base(b) or "ー" in (a, b) and {a, b} & set("ーアイウエオ") == {a, b}:
            return 0.3
    return 1.0


def kana_base(c):
    """탁점과 작은 글자를 무시한 가나: ガ->カ, ャ->ヤ"""
    c = unicodedata.normalize("NFD", c)[0]
    return dict(zip("ァィゥェォッャュョヮ", "アイウエオツヤユヨワ")).get(c, c)


INS, DEL, JUMP_LINE, JUMP_MID = 0.7, 0.5, 3.0, 5.0


def align_path(heard, lyric, line_start):
    """인식된 글자열을 가사에 정렬한다.

    일반 강제 정렬과 달리 가사의 아무 위치로나 '점프'할 수 있다.
    컷 편집으로 절이 잘리거나, 반복되거나, 순서가 바뀐 경우를 처리하기 위함이다.
    반환: 인식 글자별 (가사 위치 또는 None, 점프 여부, 비용)
    """
    T, N = len(heard), len(lyric)
    cache = {h: np.array([char_cost(h, c) for c in lyric]) for h in set(heard)}
    jump = np.where(line_start, JUMP_LINE, JUMP_MID)
    ramp = DEL * np.arange(N)
    op = np.zeros((T, N), np.int8)       # 0=대응 1=삽입 2=점프
    src = np.zeros((T, N), np.int32)     # 삭제 처리 전 위치
    best = np.zeros(T, np.int32)
    prev = None
    for t, h in enumerate(heard):
        sub = cache[h]
        if prev is None:
            cand = np.stack([np.full(N, np.inf), np.full(N, INS), sub])
        else:
            diag = np.concatenate([[np.inf], prev[:-1]])
            best[t] = prev.argmin()
            cand = np.stack([diag + sub, prev + INS, prev.min() + jump + sub])
        op[t] = cand.argmin(0)
        e = cand.min(0)
        shifted = e - ramp
        run_min = np.minimum.accumulate(shifted)
        is_new = np.concatenate([[True], shifted[1:] < run_min[:-1]])
        src[t] = np.maximum.accumulate(np.where(is_new, np.arange(N), 0))
        prev = run_min + ramp
    out, j = [], int(prev.argmin())
    for t in range(T - 1, -1, -1):
        j = int(src[t, j])
        o = op[t, j]
        out.append((None if o == 1 else j, o == 2, float(cache[heard[t]][j])))
        if o == 0:
            j -= 1
        elif o == 2:
            j = int(best[t])
    return out[::-1]


def longest_run(hits, max_gap=5.0):
    """라이브 멘트가 우연히 맞아 한 줄이 길게 늘어나는 것을 막는다."""
    runs = []
    for h in hits:
        if runs and h[1][0] - runs[-1][-1][1][1] <= max_gap:
            runs[-1].append(h)
        else:
            runs.append([h])
    return max(runs, key=len, default=[])


def heard_units(words):
    """인식된 단어들을 (글자, 시각)으로 푼다.

    일본어는 단어가 잘게 쪼개져 나와 따로 읽으면 소리가 틀리므로 이어서 분석한다.
    """
    runs = []
    for w in words:
        ja = bool(JA.search(w.text))
        if ja and runs and runs[-1][0] and w.start - runs[-1][1][-1].end < 0.6:
            runs[-1][1].append(w)
        else:
            runs.append((ja, [w]))
    heard, times = [], []
    for _, ws in runs:
        text = "".join(w.text for w in ws)
        clock = []  # 글자별 (시작, 끝)
        for w in ws:
            step = (w.end - w.start) / max(len(w.text.strip()), 1)
            k = 0
            for ch in w.text:
                clock.append((w.start + k * step, w.start + (k + (not ch.isspace())) * step))
                k += not ch.isspace()
        us = units(text)
        for c, pos in us:
            heard.append(c)
            times.append(clock[pos])
    return heard, times


def cues_from_lyrics(words, groups_of_lines):
    """묶음의 첫 줄(원문)로 싱크를 맞추고, 자막에는 묶음 전체를 넣는다."""
    lines = [g[0] for g in groups_of_lines]
    full = ["\n".join(g) for g in groups_of_lines]
    heard, times = heard_units(words)
    lyric, owner, starts = [], [], []
    for li, line in enumerate(lines):
        for k, (c, pos) in enumerate(units(line)):
            lyric.append(c)
            owner.append((li, pos))
            starts.append(k == 0)
    if not heard or not lyric:
        return []

    # 같은 줄에 연속으로 대응된 글자들을 하나의 자막으로 묶는다
    groups, jumped = [], False
    for (j, jp, cost), tm in zip(align_path(heard, lyric, np.array(starts)), times):
        jumped |= jp
        if j is None:
            continue
        li, pos = owner[j]
        if jumped or not groups or groups[-1]["line"] != li:
            groups.append({"line": li, "jump": jumped, "hits": []})
        jumped = False
        groups[-1]["hits"].append((pos, tm, cost))

    cues = []
    for g, nxt in zip(groups, groups[1:] + [None]):
        line, hits = lines[g["line"]], g["hits"]
        good = longest_run([h for h in hits if h[2] < 0.6])
        if not good:
            continue
        # 줄 중간에서 컷이 났으면 실제로 들리는 단어만 남긴다
        lo, hi = 0, len(line)
        single = len(groups_of_lines[g["line"]]) == 1
        if g["jump"] and single:
            lo = line.rfind(" ", 0, good[0][0]) + 1
        if nxt and nxt["jump"] and single:
            e = line.find(" ", good[-1][0])
            hi = e if e >= 0 else len(line)
        text = line[lo:hi].strip()
        score = sum(1 - h[2] for h in good) / max(len(units(text)), 1)
        if score < 0.35:
            continue
        cue = Cue(good[0][1][0], good[-1][1][1], text if single else full[g["line"]],
                  "인식 일치도 낮음" if score < 0.6 else "")
        if text != line.strip():
            cue.review = "줄 중간에서 잘림"
        cue.line = g["line"]
        cues.append(cue)

    # 인식이 놓친 한두 줄은, 시간이 충분히 비어 있으면 채우고 확인 표시
    filled = []
    for c in cues:
        if filled:
            p = filled[-1]
            miss = list(range(p.line + 1, c.line))
            gap = c.start - p.end
            if 1 <= len(miss) <= 2 and gap >= 1.2 * len(miss):
                step = gap / len(miss)
                for k, li in enumerate(miss):
                    n = Cue(p.end + k * step, p.end + (k + 1) * step, full[li], "타이밍 추정")
                    n.line = li
                    filled.append(n)
        filled.append(c)
    return filled


def cues_from_speech(segments, max_chars=22, max_gap=0.8):
    cues = []
    for seg in segments:
        cur = []
        for w in seg:
            if cur and (w.start - cur[-1].end > max_gap
                        or len("".join(x.text for x in cur) + w.text) > max_chars):
                cues.append(cur)
                cur = []
            cur.append(w)
        if cur:
            cues.append(cur)
    return [Cue(c[0].start, c[-1].end, "".join(w.text for w in c).strip(), "가사 없이 인식")
            for c in cues]


HOP = 0.01  # 소리 크기를 재는 간격(초)


def loudness(mono, rate=16000):
    """10ms마다의 소리 크기."""
    n = int(rate * HOP)
    x = mono[:len(mono) // n * n].reshape(-1, n)
    e = np.sqrt((x.astype(np.float32) ** 2).mean(1)) if len(x) else np.zeros(1, np.float32)
    return np.convolve(e, np.ones(3, np.float32) / 3, "same")


def first_run(mask, length):
    """True가 length번 이상 이어지는 첫 위치. 없으면 None."""
    run = 0
    for i, v in enumerate(mask):
        run = run + 1 if v else 0
        if run == length:
            return i - length + 1
    return None


def snap_starts(cues, vocals):
    """자막 시작을 목소리가 실제로 나오는 순간으로 늦춘다.

    음성 인식은 앞의 빈 구간까지 첫 단어에 넣어 시작을 너무 이르게 잡는 일이 많다.
    """
    env = loudness(vocals)
    floor = float(np.percentile(env, 10))
    for c, n in zip(cues, cues[1:] + [None]):
        a = int(c.start / HOP)
        limit = min(c.end - 0.2, n.start - 0.2 if n else c.end)
        b = min(len(env), int(limit / HOP))
        if b - a < 5:
            continue
        level = float(np.percentile(env[a:max(b, int(c.end / HOP))], 85))
        loud = env > floor + 0.22 * (level - floor)
        if level < floor * 1.5 + 1e-5:  # 목소리와 배경을 구분할 수 없음
            continue
        if not loud[a:a + 3].all():
            k = first_run(loud[a:b], 6)
            if k:
                c.start = (a + k) * HOP
        elif a >= 12 and loud[a - 12:a].mean() > 0.7:
            # 앞줄의 끝소리에 걸쳐 있으면, 곧바로 나오는 쉼이 끝난 뒤가 진짜 시작이다
            gap = first_run(~loud[a:min(b, a + 35)], 4)
            if gap is not None:
                k = first_run(loud[a + gap:min(b, a + 80)], 6)
                if k:
                    c.start = (a + gap + k) * HOP
    return cues


def load_peaks(video):
    """타임라인 파형용: 10ms마다의 최댓값(0~1)."""
    raw = ffmpeg(["-i", video, "-map", "0:a:0", "-f", "s16le", "-ac", 1, "-ar", 8000, "-"])
    return peaks(np.frombuffer(raw, np.int16).astype(np.float32) / 32768, 8000)


def peaks(mono, rate):
    n = int(rate * HOP)
    p = np.abs(mono[:len(mono) // n * n].reshape(-1, n)).max(1) if len(mono) >= n else np.zeros(1, np.float32)
    return p / max(float(np.percentile(p, 99.5)), 1e-4)


def polish(cues):
    """짧은 공백은 이어 붙이고, 겹침을 없앤다."""
    for c, n in zip(cues, cues[1:] + [None]):
        want = max(c.end + 0.3, c.start + 0.8)
        if n:
            want = n.start if n.start - c.end < 1.0 else min(want, n.start)
        c.end = max(want, c.start + 0.05)
    return cues


# ---------------------------------------------------------------- 자막 파일

def srt_time(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def no_overlap(cues):
    """직접 시간을 옮겨 다음 줄과 겹치면 앞줄을 일찍 끝낸다."""
    cues = sorted(cues, key=lambda c: c.start)
    return [Cue(c.start, n.start if n and c.start < n.start < c.end else c.end, c.text)
            for c, n in zip(cues, cues[1:] + [None])]


def write_srt(cues, path):
    cues = no_overlap(cues)
    path.write_text("".join(f"{i}\n{srt_time(c.start)} --> {srt_time(c.end)}\n{c.text}\n\n"
                            for i, c in enumerate(cues, 1)), encoding="utf-8")


def read_srt(path):
    ts = r"(\d+):(\d+):(\d+)[,.](\d+)"
    cues = []
    for block in re.split(r"\n\s*\n", read_text(path).strip()):
        m = re.search(ts + r"\s*-->\s*" + ts + r"[^\n]*\n(.*)", block, re.S)
        if m:
            g = list(map(int, m.groups()[:8]))
            s, e = (a * 3600 + b * 60 + c + d / 1000 for a, b, c, d in (g[:4], g[4:]))
            cues.append(Cue(s, e, m[9].strip()))
    return cues


def read_text(path):
    data = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp949"):  # 메모장 ANSI 저장 파일 대응
        try:
            return data.decode(enc).replace("\r\n", "\n")
        except UnicodeDecodeError:
            pass
    raise AppError(f"{path} 의 문자 인코딩을 읽을 수 없습니다. UTF-8로 저장하세요.")


def video_size(video):
    import av
    with av.open(str(video)) as f:
        if not f.streams.video:
            raise AppError("영상 트랙이 없습니다.")
        v = f.streams.video[0]
        w, h = v.codec_context.width, v.codec_context.height
        rot = getattr(next(f.decode(v), None), "rotation", 0) or 0
    return (h, w) if abs(int(rot)) % 180 == 90 else (w, h)  # 휴대폰 세로 영상


@dataclass
class Style:
    font: str = "Malgun Gothic"
    size: int = 100           # %
    bold: bool = True
    color: str = "#ffffff"
    outline_color: str = "#101010"
    outline: int = 7          # 글자 크기 대비 %
    box: bool = False         # 글자 뒤 반투명 상자
    margin: int = 7           # 화면 아래에서 떨어진 높이 %
    soft: bool = False        # 테두리를 부드럽게 번지게
    orig: int = 70            # 번역 대비 원문 크기 %
    pron: int = 55            # 번역 대비 발음 크기 %


FONT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "fonts"
FONTS = {"Noto Serif CJK JP": "NotoSerifCJKjp-Bold.otf", "Noto Sans CJK JP": "NotoSansCJKjp-Bold.otf"}


SOFT = 0.045  # 번짐 세기(글자 크기 대비)


def font_px(size, style):
    return min(size) * 0.06 * style.size / 100


def ass_color(c, alpha=0):
    return f"&H{alpha:02X}{c[5:7]}{c[3:5]}{c[1:3]}".upper()


def write_ass(cues, path, size, style):
    cues = no_overlap(cues)
    w, h = size
    fs = font_px(size, style)
    side = round(w * .07)

    def t(x):
        cs = round(x * 100)
        return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"

    def esc(s):
        s = s.replace("\\", "＼").replace("{", "(").replace("}", ")")
        return "\\N".join(
            f"{{\\fs{fs * k:.1f}\\bord{fs * k * style.outline / 100:.1f}"
            f"\\blur{fs * k * SOFT if style.soft else 0:.1f}}}{line}"
            for line, k in zip(s.split("\n"), line_scales(s, style)))

    path.write_text(f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: D,{style.font},{fs:.1f},{ass_color(style.color)},{ass_color(style.color)},{ass_color(style.outline_color)},{ass_color("#000000", 0x66)},{-1 if style.bold else 0},0,0,0,100,100,0,0,{4 if style.box else 1},{fs * style.outline / 100:.1f},{fs * (.22 if style.box else .03):.1f},2,{side},{side},{round(h * style.margin / 100)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + "".join(f"Dialogue: 0,{t(c.start)},{t(c.end)},D,,0,0,0,,{{\\fad(120,120)}}{esc(c.text)}\n"
              for c in cues), encoding="utf-8")


def duration(video):
    import av
    with av.open(str(video)) as f:
        return (f.duration or 0) / 1e6


def burn(video, cues, out, style, progress=lambda p: None):
    from imageio_ffmpeg import get_ffmpeg_exe
    video, out = Path(video).resolve(), Path(out).resolve()
    if out == video:
        raise AppError("원본 영상에는 덮어쓸 수 없습니다. 다른 이름으로 저장하세요.")
    total = duration(video) or 1
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        # 필터의 경로 이스케이프 문제를 피하려고 임시 폴더 안에서 실행
        write_ass(cues, Path(tmp) / "s.ass", video_size(video), style)
        (Path(tmp) / "fonts").mkdir()
        if style.font in FONTS:
            shutil.copy(FONT_DIR / FONTS[style.font], Path(tmp) / "fonts")
        with open(Path(tmp) / "err.txt", "w+b") as err:
            p = subprocess.Popen(
                [get_ffmpeg_exe(), "-y", "-v", "error", "-progress", "pipe:1", "-i", str(video),
                 "-vf", "ass=s.ass:fontsdir=fonts", "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264",
                 "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k",
                 "-movflags", "+faststart", str(out)],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, cwd=tmp,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                for line in p.stdout:
                    if m := re.match(rb"out_time_us=(\d+)", line):
                        progress(min(1.0, int(m[1]) / 1e6 / total))
                code = p.wait()
                p.stdout.close()
            except BaseException:  # 취소
                p.kill()
                p.wait()
                out.unlink(missing_ok=True)
                raise
            if code:
                err.seek(0)
                raise AppError("영상 저장 실패:\n" + err.read().decode("utf-8", "replace")[-800:])


# ---------------------------------------------------------------- 싱크 편집

MIN_LEN = 0.2


def place(cues, i, start=None, end=None, keep_length=True):
    """i번째 줄을 정확한 시각에 놓는다. 다른 줄의 시작 시간은 절대 바꾸지 않는다.

    싱크에서 중요한 것은 시작이므로, 겹치면 앞줄의 끝이나 이 줄의 끝을 줄인다.
    """
    c = cues[i]
    prev, nxt = cues[i - 1] if i else None, cues[i + 1] if i + 1 < len(cues) else None
    if start is not None:
        lo = prev.start + MIN_LEN if prev else 0.0
        hi = nxt.start - MIN_LEN if nxt else float("inf")
        length = c.end - c.start
        joined = prev is not None and abs(prev.end - c.start) < 0.005
        c.start = max(lo, min(start, hi if keep_length else min(hi, c.end - MIN_LEN)))
        if keep_length:
            c.end = c.start + length
        if prev and (joined or prev.end > c.start):
            prev.end = c.start
    if end is not None:
        c.end = end
    c.end = max(c.start + MIN_LEN, min(c.end, nxt.start) if nxt else c.end)


def tap_start(cues, i, now):
    """i번째 줄의 시작을 now로 옮기고, 앞뒤 줄이 순서대로 이어지게 맞춘다."""
    c = cues[i]
    length = max(0.3, c.end - c.start)
    if i:
        p = cues[i - 1]
        now = max(now, p.start + 0.1)
        if p.end > now or now - p.end < 1.0:
            p.end = now
    c.start = max(0.0, now)
    if c.end < c.start + 0.3:
        c.end = c.start + length
    c.review = ""
    for a, b in zip(cues[i:], cues[i + 1:]):
        if b.start >= a.start + 0.1:
            break
        b.start = a.start + 0.1
        b.end = max(b.end, b.start + 0.3)
