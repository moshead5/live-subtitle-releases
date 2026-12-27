"""가사 자막 생성 핵심 로직: 보컬 분리 -> 음성 인식 -> 가사 정렬 -> 자막 입히기."""
import difflib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from contextlib import contextmanager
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
# 소리가 늦게 시작하거나 중간에 끊긴 녹화 파일도, 빈 곳을 무음으로 채워 영상 시간과 맞춘다
TIMED = ["-af", "aresample=async=1:first_pts=0"]


_running, _folders, _partial = set(), set(), set()  # 앱을 닫을 때 정리할 것들
TEMP_PREFIX = "live_subtitle_"


@contextmanager
def work_folder():
    """작업용 임시 폴더."""
    with tempfile.TemporaryDirectory(prefix=TEMP_PREFIX, ignore_cleanup_errors=True) as tmp:
        _folders.add(tmp)
        try:
            yield Path(tmp)
        finally:
            _folders.discard(tmp)


@contextmanager
def start_ffmpeg(args, **io):
    from imageio_ffmpeg import get_ffmpeg_exe
    p = subprocess.Popen([get_ffmpeg_exe(), "-y", "-v", "error", *map(str, args)],
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **io)
    _running.add(p)
    try:
        yield p
    finally:
        if p.poll() is None:  # 취소되었거나 오류가 난 경우
            p.kill()
            p.wait()
        _running.discard(p)


def shutdown():
    """앱을 닫기 직전에 부른다. 돌고 있는 변환을 멈추고 임시 파일과 쓰다 만 영상을 지운다."""
    for p in list(_running):
        try:
            p.kill()
            p.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    for f in list(_partial):
        try:
            Path(f).unlink(missing_ok=True)
        except OSError:
            pass
    for d in list(_folders):
        shutil.rmtree(d, ignore_errors=True)


def clean_leftovers():
    """지난번에 강제로 꺼져서 남은 임시 폴더를 지운다. 다른 창이 쓰는 중일 수 있어 하루 지난 것만."""
    for d in Path(tempfile.gettempdir()).glob(TEMP_PREFIX + "*"):
        try:
            if d.is_dir() and time.time() - d.stat().st_mtime > 86400:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def ffmpeg(args, data=None, cwd=None, timeout=None):
    with start_ffmpeg(args, stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd) as p:
        out, err = p.communicate(data, timeout=timeout)
    if p.returncode:
        raise AppError("영상 처리 실패:\n" + err.decode("utf-8", "replace")[-800:])
    return out


def lyric_language(originals, chosen):
    """가사의 글자를 보고 언어 설정이 명백히 틀렸으면 바로잡는다. (일본어 가사에 '한국어' 등)"""
    ja = sum(bool(re.search("[\u3040-\u30ff]", s)) for s in originals)
    ko = sum(bool(KO.search(s)) for s in originals)
    if chosen in ("ko", "en") and ja > ko:
        return "ja"
    if chosen in ("ko", "ja") and not ja and not ko and originals and not any(JA.search(s) for s in originals):
        return "en"
    if chosen in ("ja", "en") and ko and not ja and ko * 2 > len(originals):
        return "ko"
    return chosen


def has_audio(video):
    import av
    with av.open(str(video)) as f:
        return bool(f.streams.audio)


def extract_vocals(video, progress, start=None, end=None, model=None, session=None):
    """영상에서 목소리만 뽑아 16kHz로 돌려준다. start, end(초)를 주면 그 구간만.

    한 시간이 넘는 영상도 되도록, 소리는 메모리가 아니라 임시 파일에 두고 1분씩 처리한다.
    """
    if not has_audio(video):
        raise AppError("이 영상에는 소리가 없습니다.")
    part = [] if start is None else ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}"]
    with work_folder() as tmp:
        src, dst = tmp / "a.raw", tmp / "v.raw"
        ffmpeg([*part, "-i", video, "-map", "0:a:0", *TIMED, "-f", "s16le", "-ac", 2, "-ar", SR, src])
        if src.stat().st_size < SR * 4 * 0.5:
            raise AppError("영상에 소리가 없거나 너무 짧습니다.")
        audio = np.memmap(src, np.int16, "r").reshape(-1, 2)
        with open(dst, "wb") as f:
            for piece in separate_vocals(audio, progress, model, *([session] if session is not None else [])):
                f.write((np.clip(piece.mean(0), -1, 1) * 32767).astype(np.int16).tobytes())
        del audio  # Windows는 열려 있는 파일을 지울 수 없다
        raw = ffmpeg(["-f", "s16le", "-ac", 1, "-ar", SR, "-i", dst, "-f", "f32le", "-ac", 1, "-ar", 16000, "-"])
    return np.frombuffer(raw, np.float32)


def demucs_model():
    from demucs.pretrained import get_model
    return get_model("htdemucs").eval()


def onnx_forward(m, session, feed_only=False):
    """htdemucs의 계산 대부분을 ONNX(GPU)로 하고, 주파수 변환만 CPU로 하는 forward."""
    import torch
    seg = int(m.segment * m.samplerate)

    def forward(mix):
        length = mix.shape[-1]
        mix = torch.nn.functional.pad(mix, (0, seg - length))
        z = m._spec(mix)
        mag = m._magnitude(z)
        # 큰 덩어리 전체의 평균과 표준편차는 CPU에서 구한다(GPU에서 틀어지는 경우가 있다)
        mean, std = mag.mean(dim=(1, 2, 3), keepdim=True), mag.std(dim=(1, 2, 3), keepdim=True)
        meant, stdt = mix.mean(dim=(1, 2), keepdim=True), mix.std(dim=(1, 2), keepdim=True)
        feed = {"xn": ((mag - mean) / (1e-5 + std)).numpy(), "xtn": ((mix - meant) / (1e-5 + stdt)).numpy()}
        if feed_only:
            return feed
        x, xt = session.run(["x", "xt"], feed)
        x = torch.from_numpy(x) * std[:, None] + mean[:, None]
        xt = torch.from_numpy(xt) * stdt[:, None] + meant[:, None]
        y = m._ispec(m._mask(z, x), seg) + xt
        return y[..., :length]
    return forward


def separate_vocals(audio, progress, model=None, session=None):
    """반주와 관객 소리를 줄이고 보컬만 남긴다. audio: (길이, 2) int16. 1분씩 차례로 내놓는다.

    session을 주면(DirectML) 그래픽카드로 계산한다.
    """
    import torch
    from demucs.apply import apply_model
    if model is None:
        model = demucs_model()
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if session is not None:
        for m in getattr(model, "models", [model]):
            m.forward = onnx_forward(m, session)
        device = "cpu"
    n, size, ctx = len(audio), 60 * SR, 4 * SR
    scale = float(np.std(audio[::max(1, n // 2_000_000)].astype(np.float32))) + 1e-3
    k = model.sources.index("vocals")
    for s in range(0, n, size):
        lo, hi = max(0, s - ctx), min(n, s + size + ctx)
        keep = random.getstate()
        random.seed(s)  # demucs가 조각마다 무작위로 밀어서 계산하는데, 매번 같은 결과가 나오게 고정한다
        try:
            with torch.no_grad():
                x = torch.from_numpy(audio[lo:hi].T.astype(np.float32) / scale)[None]
                y = apply_model(model, x, device=device, split=True, overlap=0.1)[0, k]
        finally:
            random.setstate(keep)
        e = min(n, s + size)
        progress(e / n)
        yield y[:, s - lo:e - lo].cpu().numpy() * (scale / 32768)


def load_whisper(name, device="cpu", compute="int8"):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device=device, compute_type=compute)


def chunks(env, longest=28.0, shortest=14.0):
    """노래를 30초보다 짧게, 되도록 조용한 곳에서 나눈다. [(시작, 끝)] (초)"""
    out, at, n = [], 0, len(env)
    quiet = np.convolve(env, np.ones(25) / 25, "same")
    while n - at > longest / HOP:
        lo, hi = at + int(shortest / HOP), at + int(longest / HOP)
        cut = lo + int(quiet[lo:hi].argmin())
        out.append((at * HOP, cut * HOP))
        at = cut
    return out + [(at * HOP, n * HOP)]


def transcribe(model, audio, lang, lines, progress):
    """노래를 구간별로 듣고 (단어들, 언어)를 돌려준다. 다음에 나올 가사를 힌트로 주어 놓치거나 잘못 듣는 것을 줄인다."""
    env = loudness(audio)
    floor = float(np.percentile(env, 10))
    level = float(np.percentile(env, 90))
    if lang is None:
        lang = model.detect_language(audio, language_detection_segments=4)[0]
    sizes = [len(model.hf_tokenizer.encode(" " + s, add_special_tokens=False).ids) for s in lines]
    groups = [[s] for s in lines]
    words, at = [], 0
    parts = chunks(env)

    def listen(clip, hint):
        segments, _ = model.transcribe(
            clip, language=lang, word_timestamps=True, beam_size=5, hotwords=hint,
            temperature=0.0,  # 무작위로 다시 듣지 않게 해서 매번 같은 결과가 나오게 한다
            condition_on_previous_text=False)  # 같은 구절을 무한 반복하는 오류 방지
        return [Word(w.word, w.start, w.end) for s in segments for w in s.words or []]

    for a, b in parts:
        clip = audio[int(a * 16000):int(b * 16000)]
        near, room = [], 200  # Whisper가 힌트로 받을 수 있는 길이는 223토큰
        for k in range(max(0, at - 2), len(lines)):
            room -= sizes[k]
            if room < 0:
                break
            near.append(lines[k])
        got = listen(clip, " ".join(near) or None)
        if near and sum(len(units(w.text)) for w in got) > 14 * (b - a):
            got = listen(clip, None)  # 듣지 않고 힌트를 그대로 베껴 쓴 경우
        kept = []
        for w in got:
            w.start, w.end = w.start + a, w.end + a
            i, j = int(w.start / HOP), int(w.end / HOP) + 1
            if env[i:j].size and env[i:j].max() > floor + 0.1 * (level - floor):  # 조용한 곳의 헛것 제거
                kept.append(w)
        words += kept
        found = [c.line for c in cues_from_lyrics(kept, groups, fill=False) if not c.review]
        if found:
            at = found[-1] + 1
        progress(b / parts[-1][1])
    return words, lang


JA = re.compile("[\u3040-\u30ff\u3400-\u9fff々]")
KO = re.compile("[가-힣]")


def merge_same(lines):
    """발음이 원문과 같은 줄(주로 영어)은 한 번만 남긴다. 'Gotta/Gootta' 같은 오타도 같은 것으로 본다."""
    if len(lines) < 2 or KO.search(lines[1]):
        return lines
    a, b = plain(lines[0]), plain(lines[1])
    same = a == b or difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.9
    return [lines[0], *lines[2:]] if a and same else lines


def lyric_groups(text, size=0):
    """가사를 자막 단위로 묶고, 똑같이 겹치는 발음 줄은 뺀다."""
    return [merge_same(g) for g in raw_groups(text, size)]


def raw_groups(text, size=0):
    """가사를 자막 단위로 묶는다: [[원문, 발음, 번역], ...]. size=0이면 자동.

    자동: 일본어가 있는 가사는 한글이 없는 줄을 원문으로 보고, 뒤따르는 한글 줄을
    두 개까지 발음과 번역으로 묶는다. 빈 줄은 무시한다. 일본어가 없으면 한 줄씩.
    """
    lines = lyric_lines(text)
    if size:
        return [lines[i:i + size] for i in range(0, len(lines), size)]
    # 세 줄(두 줄)씩 잘 맞아떨어지면 그대로 나눈다: 원문에는 한글이 없고 번역에는 있다
    for n in (3, 2):
        if len(lines) % n == 0:
            cut = [lines[i:i + n] for i in range(0, len(lines), n)]
            if all(not KO.search(g[0]) and KO.search(g[-1]) for g in cut):
                return cut
    if not re.search("[\u3040-\u30ff]", text):
        return [[s] for s in lines]
    out = []
    for s in lines:
        g = out[-1] if out else None
        # 영어 가사는 발음 줄도 영어로 똑같이 적는 일이 많다
        same = g and len(g) == 1 and plain(s) == plain(g[0]) and not KO.search(s)
        if g and len(g) < 3 and not KO.search(g[0]) and (same or KO.search(s)):
            g.append(s)
        else:
            out.append([s])
    return out


def plain(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum())


def line_roles(text):
    """줄마다 '원문', '발음', '번역' 중 무엇인지. 원문(+발음)+한글 번역 자막이 아니면 모두 '번역'처럼 다룬다."""
    lines = text.split("\n")
    n = len(lines)
    if n < 2 or KO.search(lines[0]) or not KO.search(lines[-1]):
        return ["main"] * n
    return ["orig"] + ["pron"] * (n - 2) + ["main"]


def line_scales(text, style):
    """줄별 글자 크기 비율. 원문(+발음)+한글 번역 자막만 줄마다 다르게 한다."""
    k = {"orig": style.orig / 100, "pron": style.pron / 100, "main": 1.0}
    if style.px > 0:  # px 단위면 원문, 발음도 정한 픽셀 그대로
        for role in ("orig", "pron"):
            v = getattr(style, role + "_px")
            if v > 0:
                k[role] = v / style.px
    return [k[r] for r in line_roles(text)]


def line_colors(text, style):
    """줄별 (글자색, 테두리색)."""
    pick = {"orig": (style.orig_color, style.orig_outline), "pron": (style.pron_color, style.pron_outline),
            "main": ("", "")}
    return [(pick[r][0] or style.color, pick[r][1] or style.outline_color) for r in line_roles(text)]


def lyric_lines(text):
    """빈 줄, [Verse 1] 같은 구간 표시, 블로그에서 딸려 온 출처 표시는 제외한다."""
    text = re.sub("[\u200b-\u200f\u2060\ufeff]", "", text).replace("\u00a0", " ")
    return [s.strip() for s in text.splitlines()
            if any(c.isalnum() for c in s) and not re.fullmatch(r"\s*\[.*\]\s*", s)
            and not re.match(r"\s*(\[출처\]|출처\s*[:：]|https?://)", s)]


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


INS, DEL, JUMP_LINE, JUMP_MID, JUMP_BACK = 0.7, 0.5, 3.0, 5.0, 5.0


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
            # 앞으로 건너뛰기는 그대로, 뒤로 돌아가기(반복)는 벌점을 더한다
            k = int(prev.argmin())
            best[t] = k
            back = np.where(np.arange(N) <= k, JUMP_BACK, 0.0)
            cand = np.stack([diag + sub, prev + INS, prev[k] + jump + back + sub])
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


def cues_from_lyrics(words, groups_of_lines, fill=True):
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

    starts = np.array(starts)
    path = align_path(heard, lyric, starts)
    cues = cues_from_path(path, times, owner, lines, full, groups_of_lines)
    # 가사에 한 번만 적힌 줄을 여러 번 부르면, 앞의 것은 '못 알아들은 소리'로 남는다.
    # 남은 덩어리를 따로 가사에 맞춰 보고, 한 줄과 잘 맞으면 그 줄을 한 번 더 넣는다.
    used = [any(c.start - 0.05 <= tm[0] and tm[1] <= c.end + 0.05 for c in cues) for tm in times]
    run = []
    for k, u in enumerate([*used, True]):
        if not u:
            run.append(k)
            continue
        if len(run) >= 4:
            sub = [heard[i] for i in run]
            extra = cues_from_path(align_path(sub, lyric, starts), [times[i] for i in run],
                                   owner, lines, full, groups_of_lines)
            cues += [c for c in extra if not c.review and c.hits >= 0.7 * c.size and c.size >= 3]
        run = []
    cues.sort(key=lambda c: c.start)
    cues = drop_echoes(cues)

    if not fill:
        return cues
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


def cues_from_path(path, times, owner, lines, full, groups_of_lines):
    """정렬 결과에서 같은 줄에 연속으로 대응된 글자들을 하나의 자막으로 묶는다."""
    groups, jumped = [], False
    for (j, jp, cost), tm in zip(path, times):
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
        cue.size = len(units(line))
        cue.hits = len(good)
        cues.append(cue)
    return cues


def drop_echoes(cues):
    """한 줄이 둘로 쪼개진 것은 합치고, 노래라기엔 너무 짧은 헛반복은 버린다."""
    out = []
    for c in cues:
        p = out[-1] if out else None
        if p and p.line == c.line and c.start - p.end < 1.5 and p.hits + c.hits <= 1.3 * c.size:
            p.end, p.hits, p.review = c.end, p.hits + c.hits, ""
            continue
        if c.end - c.start < 0.05 * c.size:
            continue
        if c.hits < 0.5 * c.size and any(q.line == c.line for q in out):
            continue
        out.append(c)
    return out


def restore_order(cues, groups):
    """가사에 같은 줄이 여러 번 있으면(후렴), 전체 순서가 가장 잘 이어지는 쪽으로 정한다."""
    same = {}
    for i, g in enumerate(groups):
        same.setdefault(plain(g[0]), []).append(i)
    best = []  # (점수, 자막 번호, 가사 줄, 앞 항목)
    for k, c in enumerate(cues):
        for line in same[plain(groups[c.line][0])]:
            top, via = 0.0, -1
            for j, (score, k0, line0, _) in enumerate(best):
                if k0 < k and line0 < line:
                    v = score + (0.1 if line == line0 + 1 else 0) - 0.002 * (line - line0)
                    if v > top:
                        top, via = v, j
            best.append((top + 1, k, line, via))
    j = max(range(len(best)), key=lambda i: best[i][0])
    chain = set()
    while j >= 0:
        _, k, line, j = best[j]
        chain.add(k)
        c = cues[k]
        if line != c.line:
            c.line = line
            if len(groups[line]) > 1:
                c.text = "\n".join(groups[line])
    # 순서에서 벗어난 줄은, 두 줄 이상 이어지거나 바로 옆줄의 반복일 때만 진짜 반복으로 본다
    keep = []
    for k, c in enumerate(cues):
        near = [i for i in (k - 1, k + 1) if 0 <= i < len(cues)]
        if k in chain or not c.review and any(cues[i].line == c.line or (i not in chain and cues[i].line - c.line == i - k)
                             for i in near):
            keep.append(c)
    cues[:] = keep


def make_cues(words, groups, vocals, everything=True, model=None, lang=None, top=None):
    """인식 결과와 가사로 자막을 만든다. everything이면 가사의 모든 줄이 한 번 이상 들어간다.

    words는 단어 목록 하나, 또는 여러 모델이 각각 들은 단어 목록들이다.
    """
    if words and isinstance(words[0], Word):
        words = [words]
    views = []
    for heard in words:
        cues = trim_first_word(cues_from_lyrics(heard, groups, fill=False), heard, vocals)
        if cues:
            restore_order(cues, groups)
            views.append(snap_starts(cues, vocals))
    if not views:
        return []
    sizes = [max(1, len(units(g[0]))) for g in groups]
    cues = join_halves(merge_views(views), sizes)
    if everything:
        fill_missing(cues, groups, vocals, model, lang)
    cues.sort(key=lambda c: c.start)
    fit_starts(cues, vocals, [sizes[c.line] for c in cues], top)
    return fit_ends(cues, vocals, top)


def join_halves(cues, sizes):
    """이웃한 두 자막이 같은 줄이면, 정말 두 번 부른 것인지 한 줄이 둘로 쪼개진 것인지 길이로 가린다."""
    pace = float(np.median([(c.end - c.start) / sizes[c.line] for c in cues]))
    out = []
    for c in cues:
        p = out[-1] if out else None
        twice = p and getattr(p, "hits", 0) + getattr(c, "hits", 0) > 1.5 * sizes[c.line]  # 글자가 두 번 다 들렸다
        if p and p.line == c.line and not twice and (
                p.review or c.review or c.end - p.start < 1.8 * pace * sizes[c.line]):
            p.end, p.review = max(p.end, c.end), ""
        else:
            out.append(c)
    return out


def merge_views(views):
    """여러 모델이 들은 결과를 합친다. 뒤쪽 모델의 시간을 기준으로 하고, 빠진 줄은 서로 채운다."""
    base = views[-1]
    for other in views[-2::-1]:
        mine = {}
        for c in base:
            mine.setdefault(c.line, c)
        for c in other:
            m = mine.get(c.line)
            if m is None:
                # 앞뒤 순서에 맞을 때만 받아들인다
                before = max((x.start for x in base if x.line < c.line), default=-1.0)
                after = min((x.start for x in base if x.line > c.line), default=float("inf"))
                if before < c.start < after:
                    base.append(c)
                    mine[c.line] = c
            elif abs(m.start - c.start) < 4:
                m.alts = [*getattr(m, "alts", []), c.start]
                if m.review and not c.review:
                    m.start, m.end, m.review, m.alts = c.start, c.end, "", [m.start]
        base.sort(key=lambda c: c.start)
    return base


def voice_curve(env, top=None):
    """(목소리 크기 dB, 큰 소리 기준 dB). 아주 조용한 곳은 한 값으로 눌러 둔다.

    짧은 구간만 볼 때는 노래 전체에서 잰 기준(top)을 넘겨야 같은 곳을 조용하다고 본다.
    """
    db = 20 * np.log10(env + 1e-6)
    if top is None:
        top = float(np.percentile(db, 90))
    return np.maximum(db, top - 36), top


def song_level(clip, shape, a, b):
    """a~b초 구간의 목소리(clip)와 노래 전체 파형(shape)으로, 노래 전체의 큰 소리 기준(dB)을 짐작한다."""
    top = voice_curve(loudness(clip))[1]
    if shape is None or not len(shape):
        return top
    part = shape[int(a / HOP):int(b / HOP)]
    here = float(np.percentile(part, 90)) if len(part) else 0.0
    return top + 20 * float(np.log10(float(np.percentile(shape, 90)) / here)) if here > 0.01 else top


def voice_onsets(db, top):
    """목소리가 커지기 시작하는 지점들: [(초, 세기 0~1)]"""
    n = len(db)
    if n < 30:
        return []
    total = np.concatenate([[0.0], np.cumsum(db)])
    i = np.arange(n)
    j = np.minimum(i + 10, n)
    after = (total[j] - total[i]) / (j - i)
    padded = np.concatenate([np.full(12, top - 36), db])
    before = np.lib.stride_tricks.sliding_window_view(padded, 12)[:n].min(1)  # 직전 0.12초 중 가장 조용한 곳
    rise = np.where(after > top - 20, after - before, 0)
    out, last = [], -10
    for k in np.flatnonzero(rise > 4):
        if rise[k] < rise[max(0, k - 8):k + 9].max() or k - last <= 6:
            continue
        last = k
        edge = before[k] + 0.35 * (after[k] - before[k])
        e = k
        while e < n - 1 and db[e] < edge:
            e += 1
        out.append((e * HOP, min(1.0, (float(rise[k]) - 4) / 16)))
    return out


def fit_starts(cues, vocals, sizes, top=None):
    """모든 줄의 시작을 목소리가 시작하는 지점에 한꺼번에 맞춘다.

    음성 인식이 알려 주는 시간은 1초 넘게 틀리기도 한다. 그래서 (1) 인식된 시간과 가깝고 (2) 목소리가
    뚜렷이 시작하며 (3) 줄 길이가 글자 수와 어울리는 조합을 노래 전체에서 찾는다.
    """
    db, top = voice_curve(loudness(vocals), top)
    onsets = voice_onsets(db, top)
    if not cues or not onsets:
        return cues
    times = np.array([t for t, _ in onsets])
    power = np.array([p for _, p in onsets])
    voiced = np.concatenate([[0.0], np.cumsum(db > top - 18)]) * HOP

    def sung(a, b):
        ia, ib = (min(len(voiced) - 1, max(0, int(t / HOP))) for t in (a, b))
        return max(0.05, float(voiced[ib] - voiced[ia]))

    # 줄은 보통 숨을 쉰 뒤에 시작한다: 직전 0.6초 안에 조용한 틈이 있었는지(0~1)
    quiet = np.array([top - float(db[max(0, int(t / HOP) - 60):max(1, int(t / HOP) - 3)].min()) for t in times])
    pause = np.clip((quiet - 8) / 14, 0, 1)
    rate = float(np.median([sung(a.start, b.start) / z for a, b, z in zip(cues, cues[1:], sizes)] or [0.2]))
    options = []
    for c in cues:
        guesses = [float(c.start), *map(float, getattr(c, "alts", []))]
        reach, soft = (4.0, 2.5) if c.review else (FIT_REACH, FIT_SOFT)
        far = np.min([np.abs(times - g) + (0.15 if k else 0) for k, g in enumerate(guesses)], axis=0)
        near = np.flatnonzero(far <= reach)
        options.append([(float(times[j]), FIT_ONSET * float(power[j]) + FIT_PAUSE * float(pause[j]) - float(far[j]) / soft)
                        for j in near]
                       + [(guesses[0], -0.2)])
    def step(i, u, t):  # i-1번 줄이 u에, i번 줄이 t에 시작할 때 줄 길이가 얼마나 어울리는지
        if t - u >= MIN_LEN:
            return -FIT_LENGTH * abs(float(np.log(sung(u, t) / (rate * sizes[i - 1]))))
        return -20.0  # 순서가 뒤집히는 조합은 다른 길이 없을 때만

    best = [[(score, -1) for _, score in options[0]]]
    for i in range(1, len(cues)):
        row = []
        for t, score in options[i]:
            top_v, top_j = -1e9, 0
            for j, ((u, _), (v, _)) in enumerate(zip(options[i - 1], best[-1])):
                v += step(i, u, t)
                if v > top_v:
                    top_v, top_j = v, j
            row.append((top_v + score, top_j))
        best.append(row)
    after = [[0.0] * len(o) for o in options]  # 이 줄 다음부터 끝까지 얻을 수 있는 가장 큰 점수
    for i in range(len(cues) - 2, -1, -1):
        for k, (u, _) in enumerate(options[i]):
            after[i][k] = max(step(i + 1, u, t) + score + after[i + 1][m]
                              for m, (t, score) in enumerate(options[i + 1]))
    j = max(range(len(best[-1])), key=lambda k: best[-1][k][0])
    total = best[-1][j][0]
    for i in range(len(cues) - 1, -1, -1):
        c, t = cues[i], options[i][j][0]
        j = best[i][j][1]
        # 다른 모델이 1초 넘게 다른 곳을 들었고, 그쪽으로 맞춰도 점수가 거의 같을 때만 확인을 부탁한다
        far = [g for g in getattr(c, "alts", []) if abs(g - t) > 1.0]
        rival = max([v + after[i][k] for k, ((u, _), (v, _)) in enumerate(zip(options[i], best[i]))
                     if any(abs(u - g) < 0.5 for g in far)] or [-1e9])
        if far and not c.review and total - rival < FIT_DOUBT:
            c.review = "시작 시간 확인"
        c.start = max(0.0, t - 0.05)  # 자막은 0.12초에 걸쳐 나타나므로 조금 먼저 띄운다
        c.end = max(c.end, c.start + MIN_LEN)
    for a, b in zip(cues, cues[1:]):
        b.start = max(b.start, a.start + MIN_LEN)
        b.end = max(b.end, b.start + MIN_LEN)
    return cues


FIT_ONSET, FIT_LENGTH, FIT_PAUSE, FIT_REACH, FIT_SOFT, FIT_DOUBT = 2.0, 1.5, 3.0, 2.5, 1.5, 2.0


def fit_ends(cues, vocals, top=None):
    """목소리가 끝날 때까지 자막을 둔다. 다음 줄이 곧 시작하면 거기까지 이어 붙인다."""
    db, top = voice_curve(loudness(vocals), top)
    quiet = np.convolve(db, np.ones(5) / 5, "same") < top - 19
    for c, n in zip(cues, cues[1:] + [None]):
        limit = n.start if n else len(db) * HOP
        # 마지막 글자 근처부터 보고, 0.35초 넘게 조용해지는 곳을 줄의 끝으로 삼는다
        a = int(max(c.start + MIN_LEN, min(c.end, limit) - 0.3) / HOP)
        rest = first_run(quiet[a:min(len(quiet), int(limit / HOP) + 35)], 35)
        voice_end = limit if rest is None else min(limit, (a + rest) * HOP)
        if n is None and rest is None:
            voice_end = min(limit, c.end + 5)
        want = max(voice_end + 0.35, c.start + 0.8)
        c.end = max(c.start + 0.05, want if n is None else n.start if n.start - voice_end < 1.2 else min(want, n.start))
    return cues


def realign(words, clip, groups, model=None, lang=None, top=None):
    """이 구간에서 groups가 차례로 한 번씩 불린다고 보고 다시 맞춘다. 줄마다 자막 하나를 돌려준다."""
    cues = make_cues(words, groups, clip, True, model, lang, top)
    if not cues:
        cues = fill_missing([], groups, clip, model, lang)
        fit_starts(cues, clip, [max(1, len(units(g[0]))) for g in groups], top)
        fit_ends(cues, clip, top)
    best = {}
    for c in cues:
        if c.line not in best or getattr(c, "hits", 0) > getattr(best[c.line], "hits", 0):
            best[c.line] = c
    out = [best[i] for i in range(len(groups))]
    for a, b in zip(out, out[1:]):
        if b.start < a.start + MIN_LEN:
            b.start, b.review = a.start + MIN_LEN, "인식 안 됨, 위치 추정"
        a.end = min(a.end, b.start)
        b.end = max(b.end, b.start + MIN_LEN)
    return out


def force_align(model, audio, lang, texts, a, b):
    """a~b초에서 texts가 차례로 불린다고 보고 각 줄의 (시작, 끝)을 찾는다. 실패하면 None."""
    if not 0.5 < b - a < 29.5:
        return None
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer
    clip = audio[int(a * 16000):int(b * 16000)]
    feats = model.feature_extractor(clip)
    enc = model.encode(pad_or_trim(feats, model.feature_extractor.nb_max_frames))
    tok = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=lang)
    pieces = [tok.encode(" " + t) for t in texts]
    if sum(map(len, pieces)) > 400:
        return None
    ws = model.find_alignment(tok, [sum(pieces, [])], enc, feats.shape[-1])[0]
    out, k, seen = [], 0, 0
    for p in pieces:
        seen += len(p)
        mine, count = [], sum(len(w["tokens"]) for w in ws[:k])
        while k < len(ws) and count < seen:
            mine.append(ws[k])
            count += len(ws[k]["tokens"])
            k += 1
        mine = [w for w in mine if w["word"].strip()]
        if not mine:
            return None
        out.append((a + float(mine[0]["start"]), a + float(mine[-1]["end"])))
    return out


def fill_missing(cues, groups, vocals, model=None, lang=None):
    """가사에 있는데 자막에 없는 줄을 모두 제자리에 넣는다."""
    have = {c.line for c in cues}
    runs = []
    for i in range(len(groups)):
        if i not in have:
            if runs and runs[-1][-1] == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
    env = loudness(vocals)
    total = len(env) * HOP
    floor = float(np.percentile(env, 10))
    loud = env > floor + 0.2 * (float(np.percentile(env, 90)) - floor)
    size = [max(1, len(units(g[0]))) for g in groups]

    def voiced(a, b):
        return float(loud[int(a / HOP):int(b / HOP)].sum()) * HOP

    for run in runs:
        # 앞줄과 뒷줄이 이어지는 자리를 찾는다. 반복 구간이 있으면 목소리가 가장 많이 비어 있는 곳
        spots = []
        for k in range(len(cues) + 1):
            p = cues[k - 1] if k else None
            n = cues[k] if k < len(cues) else None
            if (p is None or p.line < run[0]) and (n is None or n.line > run[-1]):
                near = (p is not None and p.line == run[0] - 1) + (n is not None and n.line == run[-1] + 1)
                spots.append((near, voiced(p.end if p else 0, n.start if n else total), -k))
        k = -max(spots)[2] if spots else len(cues)
        p, n = cues[k - 1] if k else None, cues[k] if k < len(cues) else None
        a, b = p.end if p else 0.0, n.start if n else total
        if b - a < 0.4 * len(run) and p:  # 자리가 없으면 앞줄과 시간을 나눈다
            a = p.start + (b - p.start) * size[p.line] / (size[p.line] + sum(size[i] for i in run))
            p.end = a
        texts = [groups[i][0] for i in run]
        need = sum(size[i] for i in run) * 0.12
        # 앞뒤가 긴 빈 구간이면 목소리가 나오는 부분으로 좁힌다
        on = np.flatnonzero(loud[int(a / HOP):int(b / HOP)])
        if len(on) * HOP > need * 0.5:
            a, b = a + max(0, on[0] * HOP - 0.1), min(b, a + on[-1] * HOP + 0.2)
        spans = None
        if model is not None and voiced(a, b) > need * 0.5:
            try:
                spans = force_align(model, vocals, lang, texts, a, b)
            except (RuntimeError, ValueError, IndexError):
                spans = None
        if spans is None:  # 목소리가 나오는 시간을 글자 수에 비례해 나눈다
            clock = np.cumsum(loud[int(a / HOP):int(b / HOP)].astype(float) + 0.02)
            marks = np.cumsum([0] + [size[i] for i in run]) / sum(size[i] for i in run) * clock[-1] if len(clock) else [0]
            at = [a + float(np.searchsorted(clock, m)) * HOP for m in marks] if len(clock) else [a] * (len(run) + 1)
            spans = list(zip(at, at[1:]))
        new, low = [], a
        for j, (i, (s, e)) in enumerate(zip(run, spans)):
            s = min(max(s, low), max(low, b - 0.2 * (len(run) - j)))
            c = Cue(s, max(s + 0.1, min(e, b)), "\n".join(groups[i]), "인식 안 됨, 위치 추정")
            c.line = i
            new.append(c)
            low = s + 0.2
        for x, y in zip(new, new[1:]):
            x.end = min(x.end, y.start)
        cues[k:k] = new
    return cues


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
                k = first_run(loud[a + gap:min(b, a + 250)], 6)
                if k:
                    c.start = (a + gap + k) * HOP
    return cues


def trim_first_word(cues, words, vocals):
    """줄 앞부분이 그 줄의 평소 빠르기보다 유난히 늘어져 있으면, 앞의 쉼을 먹은 것이므로 줄인다."""
    env = loudness(vocals)
    floor = float(np.percentile(env, 10))
    loud = env > floor + 0.22 * (float(np.percentile(env, 85)) - floor)
    for c in cues:
        ws = [(w, len(units(w.text))) for w in words if c.start - 0.02 <= w.start < c.end]
        ws = [(w, n) for w, n in ws if n]
        total = sum(n for _, n in ws)
        start, done = c.start, 0
        for k in range(1, len(ws) - 1):
            done += ws[k - 1][1]
            if k > 1 and done > 0.45 * total:
                break
            each = np.repeat([(w.end - w.start) / n for w, n in ws[k:]], [n for _, n in ws[k:]])
            if k == 1:
                each = [(w.end - w.start) / n for w, n in ws[1:]]
            want = float(np.median(each)) * done
            end = ws[k - 1][0].end
            if k == 1:
                if end - c.start > want * 1.6 + 0.15:
                    start = max(start, end - want)
            elif end - c.start > want * 1.8 + 0.6:
                # 여러 글자에 걸쳐 늘어진 것은 느리게 부른 것일 수도 있어, 실제로 조용했을 때만 줄인다
                if first_run(~loud[int(c.start / HOP):int(end / HOP)], 40) is not None:
                    start = max(start, end - want)
        c.start = start
    return cues


def load_peaks(video):
    """타임라인 파형용: 10ms마다의 최댓값(0~1)."""
    raw = ffmpeg(["-i", video, "-map", "0:a:0", *TIMED, "-f", "s16le", "-ac", 1, "-ar", 8000, "-"])
    return peaks(np.frombuffer(raw, np.int16).astype(np.float32) / 32768, 8000)


def peaks(mono, rate):
    n = int(rate * HOP)
    p = np.abs(mono[:len(mono) // n * n].reshape(-1, n)).max(1) if len(mono) >= n else np.zeros(1, np.float32)
    return p / max(float(np.percentile(p, 99.5)), 1e-4)


def polish(cues):
    """짧은 공백은 이어 붙이고, 겹침을 없앤다."""
    cues.sort(key=lambda c: c.start)
    for c, n in zip(cues, cues[1:]):
        n.start = max(n.start, c.start + 0.2)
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
            g = m.groups()
            s, e = (int(a) * 3600 + int(b) * 60 + int(c) + int(d[:3].ljust(3, "0")) / 1000
                    for a, b, c, d in (g[:4], g[4:8]))
            text = re.sub(r"</?(i|b|u|font)\b[^>]*>|\{\\[^}]*\}", "", m[9], flags=re.I).strip()
            if text and e > s:
                cues.append(Cue(s, e, text))
    return cues


def read_text(path):
    data = Path(path).read_bytes()
    encodings = ("utf-16",) if data[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp949")
    for enc in encodings:  # 메모장의 여러 저장 방식 대응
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


def video_fps(video):
    """영상의 초당 프레임 수. 알 수 없으면 30."""
    import av
    try:
        with av.open(str(video)) as f:
            v = f.streams.video[0]
            rate = v.average_rate or v.guessed_rate or v.base_rate
            fps = float(rate) if rate else 30.0
    except Exception:
        return 30.0
    return fps if 1 <= fps <= 240 else 30.0


SCRUB_SR = 32000


def load_scrub_audio(video, longest=1800):
    """끌 때 들려줄 소리(모노 32kHz). 30분이 넘는 영상은 메모리를 많이 써서 하지 않는다."""
    if (duration(video) or 0) > longest:
        return None
    raw = ffmpeg(["-i", str(video), "-vn", "-f", "s16le", "-ac", 1, "-ar", SCRUB_SR, "-"], timeout=600)
    return np.frombuffer(raw, np.int16)


@dataclass
class Style:
    font: str = "Malgun Gothic"
    size: int = 100           # %
    px: int = 0               # 0보다 크면 크기를 영상 픽셀로 정한다(size 대신)
    bold: bool = True
    color: str = "#ffffff"
    outline_color: str = "#101010"
    outline: int = 7          # 글자 크기 대비 %
    box: bool = False         # 글자 뒤 반투명 상자
    margin: float = 7.0       # 화면 아래에서 떨어진 높이 % (0.1 단위)
    soft: bool = False        # 테두리를 부드럽게 번지게
    orig: int = 70            # 번역 대비 원문 크기 %
    pron: int = 55            # 번역 대비 발음 크기 %
    orig_px: int = 0          # px 단위일 때 원문 줄 크기(영상 픽셀). 0이면 위의 % 비율을 따른다
    pron_px: int = 0          # px 단위일 때 발음 줄 크기
    orig_y: float = 0.0       # 원문 줄만 위로 더 올리는 높이(영상 높이 %, 0.1 단위, 음수면 아래로)
    pron_y: float = 0.0       # 발음 줄만 위로 더 올리는 높이
    # 원문/발음 줄의 글자색과 테두리색. 비어 있으면 위의 color, outline_color를 따른다
    orig_color: str = ""
    orig_outline: str = ""
    pron_color: str = ""
    pron_outline: str = ""


FONT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "fonts"
FONTS = {"Noto Serif CJK JP": "NotoSerifCJKjp-Bold.otf", "Noto Sans CJK JP": "NotoSansCJKjp-Bold.otf"}


SOFT = 0.045  # 번짐 세기(글자 크기 대비)


def font_px(size, style):
    """번역(기본) 줄의 글자 크기, 영상 픽셀 단위."""
    if style.px > 0:
        return float(style.px)
    return min(size) * 0.06 * style.size / 100


def line_px(style, role):
    """px 단위일 때 원문/발음 줄의 픽셀 크기."""
    return getattr(style, role + "_px") or max(4, round(style.px * getattr(style, role) / 100))


def line_scales_px(style, role):
    """번역 줄 대비 원문/발음 줄 비율."""
    return line_px(style, role) / style.px if style.px > 0 else getattr(style, role) / 100


def size_as_percent(size, px):
    """영상 크기 size에서 px 글자가 몇 %인지(5% 단위)."""
    return max(40, min(250, round(px / (min(size) * 0.06) * 100 / 5) * 5))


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

    def esc(s, show=None):
        """show가 있으면 그 역할의 줄만 보이게 하고 나머지는 투명하게 둔다(줄 배치는 그대로)."""
        s = s.replace("\\", "＼").replace("{", "(").replace("}", ")")
        parts = []
        for line, k, (c, o), role in zip(s.split("\n"), line_scales(s, style), line_colors(s, style), line_roles(s)):
            # 덮어쓴 투명도는 다음 줄로 이어지므로, 나눈 이벤트에서는 줄마다 다시 정한다
            if show is None:
                alpha = ""
            elif role not in show:
                alpha = "\\1a&HFF&\\3a&HFF&\\4a&HFF&"
            else:
                back = "&HFF&" if style.box and "main" not in show else "&H66&"
                alpha = f"\\1a&H00&\\3a&H00&\\4a{back}"
            parts.append(f"{{\\fs{fs * k:.1f}\\bord{fs * k * style.outline / 100:.1f}"
                         f"\\blur{fs * k * SOFT if style.soft else 0:.1f}\\c{ass_color(c)}&\\3c{ass_color(o)}&{alpha}}}{line}")
        return "\\N".join(parts)

    def events(c):
        """원문/발음 줄을 따로 올렸으면 줄 역할마다 이벤트를 나눠 높이(MarginV)만 다르게 준다.
        모든 이벤트가 같은 글을 담아(안 보이는 줄 포함) 줄바꿈과 배치가 똑같다."""
        roles = set(line_roles(c.text))
        shifts = {"orig": style.orig_y, "pron": style.pron_y}
        if not any(shifts[r] for r in roles if r in shifts):
            return [(0, esc(c.text))]
        groups = {}
        for r in roles:
            groups.setdefault(round(h * shifts.get(r, 0.0) / 100), set()).add(r)
        # 배경 상자는 번역 줄이 있는 이벤트에만 그린다(겹쳐 그려지지 않게)
        return [(dy, esc(c.text, show)) for dy, show in sorted(groups.items())]

    def line(c, dy, text, split):
        # 나눈 이벤트는 위치를 직접 준다(\pos). 그래야 libass가 겹친다고 서로 밀어내지 않는다
        pos = f"\\an2\\pos({w / 2:g},{h - round(h * style.margin / 100) - dy})" if split else ""
        return f"Dialogue: 0,{t(c.start)},{t(c.end)},D,,0,0,0,,{{{pos}\\fad(120,120)}}{text}\n"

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
""" + "".join(line(c, dy, text, len(ev) > 1) for c in cues for ev in [events(c)] for dy, text in ev), encoding="utf-8")


def duration(video):
    import av
    with av.open(str(video)) as f:
        return (f.duration or 0) / 1e6


ENCODERS = {  # 위에서부터 되는 것을 쓴다
    "NVIDIA 그래픽카드": ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"],
    "인텔 그래픽": ["-c:v", "h264_qsv", "-global_quality", "19"],
    "AMD 그래픽카드": ["-c:v", "h264_amf", "-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "20"],
}
CPU_ENCODER = ["-c:v", "libx264", "-crf", "18"]
_encoder = None


def find_encoder():
    """이 PC에서 실제로 되는 그래픽카드 인코더 이름. 없으면 빈 문자열."""
    global _encoder
    if _encoder is None:
        _encoder = ""
        for name, args in ENCODERS.items():
            try:
                ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=0.3", *args, "-pix_fmt", "yuv420p",
                        "-f", "null", "-"], timeout=30)
                _encoder = name
                break
            except (AppError, OSError, subprocess.TimeoutExpired):
                continue
    return _encoder


def burn(video, cues, out, style, progress=lambda p: None, fast=False):
    """자막을 입혀 저장하고, 쓴 인코더 이름을 돌려준다. 그래픽카드로 실패하면 CPU로 다시 한다."""
    name = find_encoder() if fast else ""
    if name:
        try:
            encode(video, cues, out, style, progress, ENCODERS[name])
            return name
        except AppError:
            if Path(out).resolve() == Path(video).resolve():
                raise
    encode(video, cues, out, style, progress, CPU_ENCODER)
    return "CPU"


def cut(video, start, end, out, progress=lambda p: None, fast=False):
    """영상의 start~end초를 잘라 저장한다(정확히 자르려고 다시 인코딩). 쓴 인코더 이름을 돌려준다."""
    name = find_encoder() if fast else ""
    tries = ([(ENCODERS[name], name)] if name else []) + [(CPU_ENCODER, "CPU")]
    for codec, used in tries:
        part = Path(out).with_name(Path(out).stem + ".part.mp4")
        _partial.add(part)
        try:
            with start_ffmpeg(["-progress", "pipe:1", "-ss", f"{start:.3f}", "-i", Path(video).resolve(),
                               "-t", f"{end - start:.3f}", "-map", "0:v:0?", "-map", "0:a?",
                               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *codec, "-pix_fmt", "yuv420p",
                               "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", part],
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
                with p.stdout:
                    for line in p.stdout:
                        if m := re.match(rb"out_time_us=(\d+)", line):
                            progress(min(1.0, int(m[1]) / 1e6 / max(end - start, 1)))
                code = p.wait()
            if code:
                raise AppError("영상을 자르지 못했습니다.")
            os.replace(part, out)
            return used
        except AppError:
            if used == "CPU":
                raise
        finally:
            Path(part).unlink(missing_ok=True)
            _partial.discard(part)
    return ""


def free_path(path):
    """이미 있는 파일을 덮어쓰지 않도록 비어 있는 이름을 고른다."""
    path, n = Path(path), 2
    while path.exists():
        path = path.with_name(re.sub(r" \(\d+\)$", "", path.stem) + f" ({n})" + path.suffix)
        n += 1
    return path


def encode(video, cues, out, style, progress, codec):
    video, out = Path(video).resolve(), Path(out).resolve()
    if out == video:
        raise AppError("원본 영상에는 덮어쓸 수 없습니다. 다른 이름으로 저장하세요.")
    total = duration(video) or 1
    # 다 만든 뒤에 이름을 바꾼다. 취소하거나 실패해도 같은 이름의 예전 영상이 그대로 남는다
    part = out.with_name(out.stem + ".part.mp4")
    with work_folder() as tmp:
        # 필터의 경로 이스케이프 문제를 피하려고 임시 폴더 안에서 실행
        write_ass(cues, tmp / "s.ass", video_size(video), style)
        (tmp / "fonts").mkdir()
        if style.font in FONTS:
            shutil.copy(FONT_DIR / FONTS[style.font], tmp / "fonts")
        _partial.add(part)
        try:
            with open(tmp / "err.txt", "w+b") as err:
                with start_ffmpeg(
                        ["-progress", "pipe:1", "-i", video,
                         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,ass=s.ass:fontsdir=fonts",
                         "-map", "0:v:0", "-map", "0:a?", *codec, "-pix_fmt", "yuv420p",
                         "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", part],
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, cwd=tmp) as p:
                    with p.stdout:
                        for line in p.stdout:
                            if m := re.match(rb"out_time_us=(\d+)", line):
                                progress(min(1.0, int(m[1]) / 1e6 / total))
                    code = p.wait()
                if code:
                    err.seek(0)
                    raise AppError("영상 저장 실패:\n" + err.read().decode("utf-8", "replace")[-800:])
            os.replace(part, out)
        finally:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            _partial.discard(part)


# ---------------------------------------------------------------- 자동 저장

def project_path(folder, video):
    """영상 이름과 크기로 찾으므로, 영상을 다른 폴더로 옮겨도 이어서 작업할 수 있다."""
    video = Path(video)
    key = f"{video.name.lower()}|{video.stat().st_size}"
    return Path(folder) / (hashlib.sha256(key.encode()).hexdigest()[:20] + ".json")


def save_vocals(project, vocals):
    """뽑아 둔 목소리를 작업 파일 옆에 둔다. 앱을 다시 켜도 '다시 맞추기'가 보컬 분리를 건너뛴다."""
    path = Path(project).with_suffix(".vox.npy")
    tmp = path.with_suffix(".tmp.npy")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(tmp, np.asarray(vocals, np.float16))
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)


def load_vocals(project):
    try:
        return np.load(Path(project).with_suffix(".vox.npy")).astype(np.float32)
    except (OSError, ValueError):
        return None


def save_project(path, data):
    """쓰다가 꺼져도 이전 파일이 남도록, 임시 파일에 다 쓴 뒤 바꿔치기한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_project(path):
    """저장된 작업. 없거나 깨졌으면 None."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        cues = [Cue(float(s), float(e), str(t), str(r)) for s, e, t, r in d["cues"]]
        lyrics = str(d.get("lyrics", ""))
        if not (cues or lyrics.strip()) or any(c.end <= c.start for c in cues):
            return None
        return {"cues": cues, "lyrics": lyrics, "version": str(d.get("version", "0")), "video": str(d.get("video", "")),
                "pos": float(d.get("pos", 0)), "voice": str(d.get("voice", "")), "time": float(d.get("time", 0)),
                "style": d.get("style") if isinstance(d.get("style"), dict) else None}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


# ---------------------------------------------------------------- 싱크 편집

MIN_LEN = 0.2


def place(cues, i, start=None, end=None, keep_length=True):
    """i번째 줄을 정확한 시각에 놓는다. 다른 줄의 시작 시간은 절대 바꾸지 않는다.

    싱크에서 중요한 것은 시작이므로, 겹치면 앞줄의 끝이나 이 줄의 끝을 줄인다.
    """
    c = cues[i]
    prev, nxt = cues[i - 1] if i else None, cues[i + 1] if i + 1 < len(cues) else None
    if start is not None and prev and nxt and nxt.start - prev.start < 2 * MIN_LEN:
        start = None  # 앞뒤 줄이 너무 붙어 있어 옮길 자리가 없다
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


def move_free(cues, rows, d, limit=float("inf")):
    """고른 줄들을 길이와 서로의 간격 그대로 d초 옮긴다. 다른 줄을 넘어가도 되고, 순서도 바뀔 수 있다.

    옮긴 줄이 우선이라, 겹치는 다른 줄은 겹친 부분만 잘린다. 거의 다 덮이는 줄은 옮긴 줄 바로 뒤로 밀린다(지우지 않는다).
    """
    moved = [cues[r] for r in sorted(set(rows)) if 0 <= r < len(cues)]
    if not moved:
        return
    d = max(-moved[0].start, min(d, max(0.0, limit - max(c.end for c in moved))))
    for c in moved:
        c.start += d
        c.end += d
    moved.sort(key=lambda c: c.start)
    mine = {id(c) for c in moved}
    least, prev = MIN_LEN - 1e-6, None
    for c in sorted((c for c in cues if id(c) not in mine), key=lambda c: c.start):
        s, e = c.start, c.end
        if prev is not None and s < prev.start + least:  # 앞줄이 밀려 왔으면 순서를 지켜 따라 밀린다
            s = prev.start + MIN_LEN
            e = max(e, s + MIN_LEN)
        for m in moved:
            if s >= m.end - 1e-6 or e <= m.start + 1e-6:
                continue
            if m.start - s >= least:
                e = m.start
                break
            s, e = m.end, e if e - m.end >= least else m.end + (e - s)
        c.start, c.end = s, e
        if prev is not None and prev.end > s:
            prev.end = s
        prev = c
    cues.sort(key=lambda c: c.start)


def move_group(cues, rows, d):
    """선택한 여러 줄을 함께 d초 옮긴다. 줄 사이 간격은 그대로 두고, 선택하지 않은 줄의 시작은 바꾸지 않는다.

    선택하지 않은 줄을 넘어가지 않게 d를 줄인다. 실제로 옮긴 초를 돌려준다.
    """
    rows = sorted(set(r for r in rows if 0 <= r < len(cues)))
    if not rows:
        return 0.0
    picked = set(rows)
    lo, hi = -cues[rows[0]].start, float("inf")
    for r in rows:
        c = cues[r]
        p = next((k for k in range(r - 1, -1, -1) if k not in picked), None)
        n = next((k for k in range(r + 1, len(cues)) if k not in picked), None)
        if p is not None:
            lo = max(lo, cues[p].start + MIN_LEN - c.start)
        if n is not None:
            hi = min(hi, cues[n].start - MIN_LEN - c.start)
    if lo > hi:
        return 0.0
    d = max(lo, min(hi, d))
    joined = {r for r in rows if r and r - 1 not in picked and abs(cues[r - 1].end - cues[r].start) < 0.005}
    for r in rows:
        cues[r].start += d
        cues[r].end += d
    for r in rows:
        c = cues[r]
        if r and r - 1 not in picked:  # 앞의 선택 안 한 줄이 덮이면 그 줄 끝을 줄인다
            p = cues[r - 1]
            if r in joined or p.end > c.start:
                p.end = max(p.start + MIN_LEN, c.start)
        if r + 1 < len(cues) and r + 1 not in picked and c.end > cues[r + 1].start:
            c.end = max(c.start + MIN_LEN, cues[r + 1].start)
    cues.sort(key=lambda c: c.start)
    return d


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
