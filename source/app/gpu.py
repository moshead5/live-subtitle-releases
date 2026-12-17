"""NVIDIA GPU 가속: 필요한 DLL을 처음 한 번만 받아 두고, 안전하게 되는지 확인한 뒤 사용한다."""
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from core import AppError

# PyPI에 있는 NVIDIA 공식 패키지. cuDNN은 ctranslate2에 든 버전과 반드시 같아야 한다.
_HOST = "https://files.pythonhosted.org/packages/"
PACKAGES = [
    (_HOST + "70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/"
     "nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
     "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af", 568),
    (_HOST + "3d/90/0bd6e586701b3a890fd38aa71c387dab4883d619d6e5ad912ccbd05bfd67/"
     "nvidia_cudnn_cu12-9.10.2.21-py3-none-win_amd64.whl",
     "c6288de7d63e6cf62988f0923f96dc339cea362decb1bf5b3141883392a7d65e", 693),
]
ROOT = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "LiveSubtitleMaker"
DLLS = ROOT / "cuda12.8-cudnn9.10"
LOG = ROOT / "gpu_error.log"
_loaded = False


def log(text):
    try:
        ROOT.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")
    except OSError:
        pass


def available():
    """NVIDIA 드라이버가 있고 쓸 수 있는 GPU가 있는지."""
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def installed():
    return DLLS.is_dir()


def install(progress):
    """DLL을 받아 검증하고 푼다. 끝까지 성공했을 때만 설치된 것으로 친다."""
    ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 5e9:
        raise AppError("GPU 가속 파일을 설치하려면 C 드라이브에 5GB 이상의 여유 공간이 필요합니다.")
    part = ROOT / "download.part"
    tmp = ROOT / "dll.part"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    total, got = sum(p[2] for p in PACKAGES) * 1e6, 0
    try:
        for url, sha, _ in PACKAGES:
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
                    progress(min(1.0, got / total))
            if h.hexdigest() != sha:
                raise AppError("내려받은 GPU 파일이 손상되었습니다. 다시 시도하세요.")
            with zipfile.ZipFile(part) as z:
                for n in z.namelist():
                    if n.lower().endswith(".dll"):
                        with z.open(n) as src, open(tmp / Path(n).name, "wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
        tmp.rename(DLLS)
    except OSError as e:
        raise AppError(f"GPU 가속 파일 설치에 실패했습니다. 인터넷 연결을 확인하세요.\n({e})") from e
    finally:
        part.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)


def load_dlls():
    global _loaded
    if _loaded:
        return
    os.environ["PATH"] = f"{DLLS}{os.pathsep}{os.environ.get('PATH', '')}"
    os.add_dll_directory(str(DLLS))
    import ctranslate2  # noqa: F401  (내장 cudnn64_9.dll이 먼저 올라와야 한다)
    for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
        ctypes.WinDLL(str(DLLS / name))
    _loaded = True


def run_probe(model, compute):
    """자식 프로세스용: 실제 모델로 짧은 소리를 끝까지 처리해 본다."""
    load_dlls()
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cuda", compute_type=compute)
    t = np.arange(16000 * 5) / 16000
    segs, _ = m.transcribe((0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
                           language="ko", word_timestamps=True, beam_size=5)
    list(segs)


def pick_compute(model):
    """이 GPU에서 되는 계산 방식을 찾는다. 없으면 None.

    GPU 라이브러리는 문제가 생기면 예외 없이 프로그램을 통째로 죽일 수 있어서
    별도 프로세스에서 먼저 시험한다. 성공 기록은 다음 실행 때 재사용한다.
    """
    memo = ROOT / f"gpu_ok_{model}.txt"
    if memo.is_file():
        compute = memo.read_text().strip()
        memo.unlink()  # 이번에 죽으면 다음에는 다시 시험하도록 지워 둔다
        return compute
    from faster_whisper import download_model
    download_model(model)  # 시험 시간 제한에 다운로드 시간이 들어가지 않게 먼저 받는다
    LOG.unlink(missing_ok=True)
    base = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, sys.argv[0]]
    for compute in ("float16", "int8_float16", "int8"):
        try:
            p = subprocess.run([*base, "--gpuprobe", model, compute], timeout=300,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if p.returncode == 0:
                return compute
            log(f"[{model} / {compute}] 종료 코드 {p.returncode}")
        except (OSError, subprocess.TimeoutExpired) as e:
            log(f"[{model} / {compute}] {e}")
    return None


def remember(model, compute):
    (ROOT / f"gpu_ok_{model}.txt").write_text(compute)
