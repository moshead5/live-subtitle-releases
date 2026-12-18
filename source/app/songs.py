"""라이브 풀영상에서 노래 부분을 찾아 곡마다 나누고, 곡 제목을 찾는다.

노래/말 구분: 프랑스 국립시청각연구소(INA)가 공개한 inaSpeechSegmenter의 '말, 음악, 잡음' 모델
(MIT 라이선스, https://github.com/ina-foss/inaSpeechSegmenter) 가중치를 받아 torch로 계산한다.
곡 제목: 부른 가사를 알아듣고, 무료 가사 데이터베이스 LRCLIB(https://lrclib.net)의 가사와 맞춰 본다.
"""
import json
import re
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass

import numpy as np

import core
from core import AppError

SR = 16000
HOP = 160                 # 특징 한 칸 = 10ms
PATCH = 68                # 모델 한 번에 보는 길이(0.68초)
STEP = 20                 # 0.2초마다 한 번씩 본다
MODEL_URL = "https://raw.githubusercontent.com/moshead5/live-subtitle-releases/main/models/ina_smn.npz"
MODEL_SHA = "3dc88069e0d972eb13db3596b9ef14919e8895f872fb02d943ff20b83fd3ea4c"
MIN_SONG = 60.0           # 이보다 짧은 음악은 곡으로 보지 않는다(배경음악, 효과음)
JOIN_GAP = 12.0           # 음악 사이 말이 이보다 짧으면 한 곡으로 이어 본다(간주 중 짧은 말)
PAD = 1.0                 # 자를 때 앞뒤로 남기는 여유


# ---------------------------------------------------------------- 특징(멜 스펙트럼)
def _mel_bank(n_fft=512, low=100.0, high=8000.0, bands=24):
    mel = lambda f: 2595 * np.log10(1 + f / 700.0)  # noqa: E731
    hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1)  # noqa: E731
    edges = hz(np.linspace(mel(low), mel(high), bands + 2))
    freqs = np.arange(n_fft) / n_fft * SR
    bank = np.zeros((bands, n_fft // 2 + 1), np.float32)
    for i in range(bands):
        lo, mid, hi = edges[i:i + 3]
        height = 2.0 / (hi - lo)
        up = np.arange(np.floor(lo * n_fft / SR) + 1, np.floor(mid * n_fft / SR) + 1, dtype=int)
        down = np.arange(np.floor(mid * n_fft / SR) + 1, min(np.floor(hi * n_fft / SR) + 1, n_fft), dtype=int)[:-1]
        bank[i, up] = height / (mid - lo) * (freqs[up] - lo)
        bank[i, down] = height / (hi - mid) * (hi - freqs[down])
    return bank


_BANK = None


def features(sig):
    """sig: 16kHz 모노(int16 크기의 float). (로그 멜 24칸, 로그 에너지)를 10ms마다."""
    global _BANK
    if _BANK is None:
        _BANK = _mel_bank()
    win = 400
    n = (len(sig) - win) // HOP + 1
    if n <= 0:
        return np.zeros((0, 24), np.float32), np.zeros(0, np.float32)
    frames = np.lib.stride_tricks.as_strided(sig, (n, win), (sig.strides[0] * HOP, sig.strides[0]))
    frames = frames - np.concatenate([frames[:, :1], frames[:, :-1]], 1) * 0.97
    energy = np.log((frames.astype(np.float64) ** 2).sum(1) + 1e-10).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * np.hanning(win), 512)) ** 2
    with np.errstate(divide="ignore"):
        mspec = np.log(spec @ _BANK.T).astype(np.float32)
    return mspec, energy


# ---------------------------------------------------------------- 말/음악/잡음 모델
_net = None
_lock = threading.Lock()


def _load_net(path):
    """inaSpeechSegmenter의 '말, 음악, 잡음' CNN을 torch로 다시 만든다(가중치는 원본 그대로)."""
    import torch
    from torch import nn
    f = torch.nn.functional
    w = np.load(path)
    convs = [("conv2d_12", 1, 64, (7, 4)), ("conv2d_13", 64, 128, (3, 3)),
             ("conv2d_14", 128, 128, (3, 3)), ("conv2d_15", 128, 256, (3, 3))]
    dense = ["dense_6", "dense_7", "dense_8", "dense_9", "dense_10"]
    norms = [f"batch_normalization_{i}" for i in range(15, 23)]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.ModuleList(nn.Conv2d(i, o, k) for _, i, o, k in convs)
            self.d = nn.ModuleList(nn.Linear(256, 256 if i < 4 else 3) for i in range(5))
            self.b = nn.ModuleList([*(nn.BatchNorm2d(o, eps=1e-3) for _, _, o, _ in convs),
                                    *(nn.BatchNorm1d(256, eps=1e-3) for _ in range(4))])

        def forward(self, x):  # x: (N, 68, 21) -> (N, 3) 말, 음악, 잡음 확률
            x = f.relu(self.b[0](self.c[0](x[:, None])))
            x = f.max_pool2d(f.pad(x, _same(x, (4, 2))), (4, 2))
            x = f.relu(self.b[1](self.c[1](x)))
            x = f.relu(self.b[2](self.c[2](x)))
            x = f.max_pool2d(f.pad(x, _same(x, (2, 2))), (2, 2))
            x = f.relu(self.b[3](self.c[3](x)))
            x = f.max_pool2d(x, (4, 1)).permute(0, 2, 3, 1).flatten(1)  # Keras(채널이 마지막) 순서로 펼친다
            for i in range(4):
                x = f.relu(self.b[4 + i](self.d[i](x)))
            return torch.softmax(self.d[4](x), 1)

    net = Net()
    with torch.no_grad():
        for (name, *_), conv in zip(convs, net.c):
            conv.weight.copy_(torch.from_numpy(w[f"{name}/kernel"]).permute(3, 2, 0, 1))
            conv.bias.copy_(torch.from_numpy(w[f"{name}/bias"]))
        for name, lin in zip(dense, net.d):
            lin.weight.copy_(torch.from_numpy(w[f"{name}/kernel"]).T)
            lin.bias.copy_(torch.from_numpy(w[f"{name}/bias"]))
        for name, b in zip(norms, net.b):
            b.weight.copy_(torch.from_numpy(w[f"{name}/gamma"]))
            b.bias.copy_(torch.from_numpy(w[f"{name}/beta"]))
            b.running_mean.copy_(torch.from_numpy(w[f"{name}/moving_mean"]))
            b.running_var.copy_(torch.from_numpy(w[f"{name}/moving_variance"]))
    return net.eval()


def _same(x, pool):
    """Keras 'same' 풀링처럼 모자란 만큼 위아래(왼쪽오른쪽)로 나눠 채운다. ReLU 뒤라 0으로 채워도 같다."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % pool[0], (-w) % pool[1]
    return (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)


def load_model(progress=lambda p: None):
    """처음 한 번 모델(약 3MB)을 받아 둔다."""
    global _net
    with _lock:
        if _net is None:
            import gpu
            path = gpu.ROOT / "ina_smn.npz"
            if not path.is_file():
                tmp = path.with_suffix(".part")
                tmp.unlink(missing_ok=True)
                gpu.ROOT.mkdir(parents=True, exist_ok=True)
                try:
                    gpu._fetch(MODEL_URL, MODEL_SHA, tmp, progress, 0, 3e6)
                except OSError as e:
                    raise AppError(f"노래 찾기 모델을 내려받지 못했습니다. 인터넷 연결을 확인하세요.\n({e})") from e
                tmp.replace(path)
            _net = _load_net(path)
    return _net


@dataclass
class Song:
    start: float
    end: float
    title: str = ""
    artist: str = ""
    score: float = 0.0        # 제목을 가사로 확인한 정도(0~1). 0이면 못 찾음
    heard: str = ""           # 알아들은 가사(제목 찾기에 씀)
    lyrics: str = ""          # 찾은 곡의 가사(LRCLIB)
    note: str = ""


def music_curve(video, progress, cancel=lambda: False):
    """0.2초마다 (음악일 확률, 소리 크기 dB). 긴 영상도 1분씩 나눠 읽어 메모리를 적게 쓴다."""
    import torch
    net = load_model()
    total = core.duration(video) or 1
    piece = 60.0
    probs, levels = [], []
    pos = 0.0
    tail = np.zeros(0, np.float32)  # 앞 조각의 끝(창이 걸치는 부분)
    while pos < total:
        if cancel():
            raise AppError("취소했습니다.")
        raw = core.ffmpeg(["-ss", f"{pos:.3f}", "-t", f"{piece:.3f}", "-i", str(video), "-vn", "-f", "s16le",
                           "-ac", 1, "-ar", SR, "-"], timeout=600)
        sig = np.frombuffer(raw, np.int16).astype(np.float32)
        if not len(sig):
            break
        sig = np.concatenate([tail, sig])
        mspec, energy = features(sig)
        # 창(0.68초)의 가운데가 0.2초 칸의 가운데에 오게 한다
        starts = np.arange(0, max(0, len(mspec) - PATCH) + 1, STEP)
        if len(starts):
            idx = starts[:, None] + np.arange(PATCH)[None]
            x = mspec[idx][:, :, :21]
            m = x.reshape(len(x), -1)
            x = (x - m.mean(1)[:, None, None]) / (m.std(1)[:, None, None] + 1e-8)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            with torch.no_grad():
                out = np.concatenate([net(torch.from_numpy(x[i:i + 2048])).numpy() for i in range(0, len(x), 2048)])
            probs.append(out[:, 1])
            e = energy[idx].mean(1)
            levels.append(10 / np.log(10) * e)  # 로그 에너지 -> dB
        used = len(starts) * STEP * HOP
        tail = sig[used:]
        pos += piece
        progress(min(1.0, pos / total))
    if not probs:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(probs), np.concatenate(levels)


def find_songs(prob, level, step=STEP * HOP / SR):
    """음악 확률 곡선에서 곡 구간을 찾는다. [(시작초, 끝초)]"""
    if not len(prob):
        return []
    quiet = level < np.percentile(level, 90) - 45  # 아주 조용한 곳은 판단하지 않는다
    p = np.where(quiet, 0.5, np.clip(prob, 1e-4, 1 - 1e-4))
    # 두 상태(말, 음악) 비터비: 자주 바뀌지 않게 바꿀 때마다 벌점
    stay, switch = np.log(0.995), np.log(0.005)
    em = np.stack([np.log(1 - p), np.log(p)], 1)
    score = em[0].copy()
    back = np.zeros((len(p), 2), np.int8)
    for t in range(1, len(p)):
        a = score[:, None] + np.array([[stay, switch], [switch, stay]])  # a[from, to]
        back[t] = a.argmax(0)
        score = a.max(0) + em[t]
    state = np.zeros(len(p), np.int8)
    state[-1] = score.argmax()
    for t in range(len(p) - 1, 0, -1):
        state[t - 1] = back[t, state[t]]
    runs, i = [], 0
    while i < len(state):
        j = i
        while j < len(state) and state[j] == state[i]:
            j += 1
        if state[i]:
            runs.append([i * step, j * step])
        i = j
    joined = []
    for a, b in runs:  # 간주 중 짧은 말이나 숨은 한 곡으로 잇는다
        if joined and a - joined[-1][1] < JOIN_GAP:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    out = []
    for a, b in joined:
        if b - a >= MIN_SONG:
            out += split_medley(a, b, level, step)
    return [(max(0.0, a - PAD), b + PAD) for a, b in out]


def split_medley(a, b, level, step):
    """쉬지 않고 이어 부른 곡들을 곡 사이의 짧은 조용한 틈에서 나눈다."""
    if b - a < 2 * MIN_SONG + 30:
        return [(a, b)]
    lv = level[int(a / step):int(b / step)]
    loud = np.percentile(lv, 70)
    quiet = lv < loud - 20
    # 1.5초 넘게 조용한 곳의 가운데. 곡 앞뒤 1분 안의 틈은 곡 안의 쉼일 가능성이 커서 보지 않는다
    gaps, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * step >= 1.5:
                gaps.append((a + (i + j) / 2 * step, (j - i) * step))
            i = j
        else:
            i += 1
    cuts = []
    for t, length in sorted(gaps, key=lambda g: -g[1]):  # 긴 틈부터
        if all(abs(t - c) >= MIN_SONG for c in cuts) and t - a >= MIN_SONG and b - t >= MIN_SONG:
            cuts.append(t)
    cuts.sort()
    edges = [a, *cuts, b]
    return [(edges[k], edges[k + 1]) for k in range(len(edges) - 1)]


# ---------------------------------------------------------------- 곡 제목 찾기
UA = "LiveSubtitleMaker (https://github.com/moshead5/live-subtitle-releases)"
SURE = 0.30               # 알아들은 가사의 조각 중 이만큼 이상이 그 곡 가사에 있으면 그 곡으로 본다
_cache = {}


def lyric_grams(text, n=3):
    """비교용 글자 n개 묶음. 일본어는 읽는 소리(가타카나)로 바꿔서 한자/가나 차이를 없앤다."""
    out = set()
    for line in text.splitlines():
        if re.search(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]", line):
            u = [c for c, _ in core.units(line)]
            out.update("".join(u[i:i + n]) for i in range(len(u) - n + 1))
        else:  # 영어 등은 흔한 글자 조합이 많이 겹치므로 단어 두 개씩 본다
            w = re.findall(r"[a-z0-9']+", line.lower())
            out.update(" ".join(w[i:i + 2]) for i in range(len(w) - 1))
    return out


def match(heard, lyrics):
    """알아들은 가사 조각이 그 곡 가사에 얼마나 들어 있는지(0~1)."""
    h = lyric_grams(heard)
    if len(h) < 12 or not lyrics:
        return 0.0
    return len(h & lyric_grams(lyrics)) / len(h)


def lrclib(**query):
    """LRCLIB 검색. q=아무 말(제목, 가수, 앨범 이름에서 찾는다) 또는 track_name=, artist_name="""
    key = tuple(sorted(query.items()))
    if key not in _cache:
        url = "https://lrclib.net/api/search?" + urllib.parse.urlencode(query)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                _cache[key] = [x for x in json.loads(r.read().decode("utf-8")) if x.get("plainLyrics")]
        except (OSError, ValueError):
            _cache[key] = None  # 인터넷 문제: 다음에 다시 시도
            return []
    return _cache[key] or []


def phrases(heard, limit=8):
    """가사에서 제목일 만한 말: 되풀이되는 줄(후렴)과 그 줄의 앞부분."""
    lines = [re.sub(r"[\s\u3000]+", " ", x).strip(" 、。,.!?！？「」『』()（）") for x in heard.splitlines()]
    lines = [x for x in lines if 2 <= len(x) <= 40]
    count = {}
    for x in lines:
        count[x] = count.get(x, 0) + 1
    out = []
    for x, _ in sorted(count.items(), key=lambda kv: -kv[1]):
        for cand in (x, " ".join(x.split()[:3]) if " " in x else x[:8]):
            if cand and cand not in out:
                out.append(cand)
    return out[:limit]


def parse_setlist(text):
    """'제목 / 가수', '제목 - 가수', '1. 제목' 같은 곡 목록 한 줄씩. [(제목, 가수)]"""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(\d+[.)]\s*|[-*•]\s*|\d{1,2}:\d{2}(:\d{2})?\s*)", "", line).strip()
        if not line:
            continue
        m = re.match(r"(.+?)\s+[/／\-–—]\s+(.+)", line)
        out.append((m.group(1).strip(), m.group(2).strip()) if m else (line, ""))
    return out


def best_track(heard, tracks):
    """후보 곡들 중 알아들은 가사와 가장 잘 맞는 곡과 점수."""
    best, score = None, 0.0
    for t in tracks:
        sc = match(heard, t.get("plainLyrics", ""))
        if sc > score:
            best, score = t, sc
    return best, score


def identify(songs, setlist, progress, cancel=lambda: False):
    """곡마다 제목을 찾는다. setlist: [(제목, 가수)] (없어도 된다)."""
    pool = []  # 곡 목록에서 찾은 후보
    for i, (title, artist) in enumerate(setlist):
        if cancel():
            return
        progress(f"곡 목록 확인 중 {i + 1}/{len(setlist)}: {title}")
        found = lrclib(track_name=title, artist_name=artist) if artist else []
        pool.append((title, artist, found or lrclib(q=f"{title} {artist}".strip())))
    for k, song in enumerate(songs):
        if cancel():
            return
        progress(f"곡 제목 찾는 중 {k + 1}/{len(songs)}")
        cands = []
        for title, artist, tracks in pool:
            t, sc = best_track(song.heard, tracks)
            cands.append((sc, title, artist, t))
        if not cands or max(c[0] for c in cands) < SURE:  # 목록에 없으면 가사 속 말로 찾아본다
            for q in phrases(song.heard):
                t, sc = best_track(song.heard, lrclib(q=q))
                if t:
                    cands.append((sc, t["trackName"], t["artistName"], t))
                if sc >= 0.6:
                    break
        cands.sort(key=lambda c: -c[0])
        if cands and cands[0][0] >= (SURE if cands[0][3] is None or not pool else SURE * 0.7):
            sc, song.title, song.artist, t = cands[0]
            song.score, song.lyrics = sc, t.get("plainLyrics", "") if t else ""
            song.note = ""
        else:
            song.note = "제목을 찾지 못했습니다"
    # 곡 목록이 있는데 못 찾은 곡은 목록 순서로 빈자리를 채운다(확인 필요로 표시)
    if setlist:
        used = {s.title for s in songs if s.title}
        left = [t for t, _, _ in pool if t not in used]
        for song in songs:
            if not song.title and left:
                song.title = left.pop(0)
                song.note = "목록 순서로 추정"


def hear(model, vocals, lang=None):
    """목소리(16kHz)에서 가사를 알아듣는다. 한 줄에 한 구절."""
    segs, info = model.transcribe(vocals, language=lang, beam_size=5, temperature=0.0,
                                  condition_on_previous_text=False, vad_filter=False)
    return "\n".join(s.text.strip() for s in segs if s.text.strip())
