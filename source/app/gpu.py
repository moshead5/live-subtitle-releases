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


# ---------------------------------------------------------------- 보컬 분리 GPU (DirectML)
# DirectML은 Windows에 들어 있는 GPU 기능이라 NVIDIA, AMD, Intel 그래픽카드에서 모두 돈다.
# onnxruntime의 DirectML판(PyPI)과, 보컬 분리 모델(htdemucs)의 핵심부를 ONNX로 바꾼 파일을 받아 쓴다.
DML_PACKAGE = (_HOST + "88/ea/33814eb0ec96775eda4c1d30b0d86e91d7d2cd0d84c66d3915aef0e06fa3/"
               "onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl",
               "f2ecb68b7b7b259d2ef3112ae760149f9b5a1e7c0fbb73d539da6250a648a614", 25)
_MODEL_HOST = "https://raw.githubusercontent.com/moshead5/live-subtitle-releases/main/models/"
DML_MODEL_PARTS = [
    (_MODEL_HOST + "htdemucs_core4.onnx.000", "e68c1845eb7d6523fc16802d03729ff8daa2235936f78053e927c870d532693b", 90),
    (_MODEL_HOST + "htdemucs_core4.onnx.001", "8b657b446f2b8ebab06435ebe8c4ac48ba491fa07e081d1d76d1c39893ab87d1", 84),
]
DML_MODEL_SHA = "29114049e7c8a6c81531ba682826d3a2d6ed6a8a55b6899c2a4528c57fad905e"
DML = ROOT / "directml-1.24.4"
DML_MODEL = DML / "htdemucs_core4.onnx"  # 정규화(GroupNorm 등)를 기본 연산으로 풀어 쓴 판(DirectML에서 틀어져서)
DML_OK, DML_BAD = ROOT / "dml_ok6.txt", ROOT / "dml_bad6.txt"
_session = None


def dml_installed():
    return (DML / "onnxruntime").is_dir() and DML_MODEL.is_file()


def dml_package_ready():
    return (DML / "onnxruntime").is_dir()


def dml_usable():
    """설치되어 있고, 이 PC에서 시험을 통과했거나 아직 시험 전이며, 실패한 적이 없는지."""
    return sys.platform == "win32" and dml_installed() and not DML_BAD.is_file()


def _fetch(url, sha, out, progress, done, total):
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as r, open(out, "ab") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            progress(min(1.0, done / total))
    if h.hexdigest() != sha:
        raise AppError("내려받은 GPU 파일이 손상되었습니다. 다시 시도하세요.")
    return done


def install_dml(progress):
    """보컬 분리용 GPU 파일(약 200MB)을 받는다. 끝까지 성공했을 때만 설치된 것으로 친다."""
    ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 1e9:
        raise AppError("보컬 분리 GPU 파일을 설치하려면 C 드라이브에 1GB 이상의 여유 공간이 필요합니다.")
    tmp, part = ROOT / "dml.part", ROOT / "dml_download.part"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    total = (DML_PACKAGE[2] + sum(p[2] for p in DML_MODEL_PARTS)) * 1e6
    try:
        part.unlink(missing_ok=True)
        if dml_package_ready():  # 예전에 받은 것이 있으면 모델만 새로 받는다
            shutil.copytree(DML / "onnxruntime", tmp / "onnxruntime")
            done = DML_PACKAGE[2] * 1e6
        else:
            done = _fetch(DML_PACKAGE[0], DML_PACKAGE[1], part, progress, 0, total)
            with zipfile.ZipFile(part) as z:
                z.extractall(tmp, [n for n in z.namelist() if n.startswith("onnxruntime/")])
            part.unlink()
        model = tmp / DML_MODEL.name
        for url, sha, _ in DML_MODEL_PARTS:
            done = _fetch(url, sha, model, progress, done, total)
        h = hashlib.sha256()
        with open(model, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        if h.hexdigest() != DML_MODEL_SHA:
            raise AppError("내려받은 GPU 파일이 손상되었습니다. 다시 시도하세요.")
        shutil.rmtree(DML, ignore_errors=True)
        tmp.rename(DML)
        DML_BAD.unlink(missing_ok=True)
    except OSError as e:
        raise AppError(f"보컬 분리 GPU 파일 설치에 실패했습니다. 인터넷 연결을 확인하세요.\n({e})") from e
    finally:
        part.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)


def dml_session(mode=None):
    """DirectML로 보컬 분리 모델을 연다. GPU에서 돌지 못하면 예외.

    mode: (계산 최적화 단계 99/1/0, 제조사 전용 가속 사용 여부). 시험을 통과한 것을 dml_ok에 적어 둔다.
    """
    global _session
    if _session is None or mode is not None:
        if str(DML) not in sys.path:
            sys.path.insert(0, str(DML))
        import onnxruntime as ort
        if Path(ort.__file__).resolve().parent.parent != DML.resolve():
            raise AppError("다른 onnxruntime이 이미 올라와 있어 DirectML을 쓸 수 없습니다.")
        if mode is None:
            try:
                level, meta = (int(v) for v in DML_OK.read_text().split())
            except (OSError, ValueError):
                level, meta = 99, 1
        else:
            level, meta = mode
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False  # DirectML이 요구하는 설정
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = {99: ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                                         1: ort.GraphOptimizationLevel.ORT_ENABLE_BASIC}.get(
                                             level, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
        opts.log_severity_level = 3
        dml = {} if meta else {"disable_metacommands": "1"}
        s = ort.InferenceSession(str(DML_MODEL), opts, providers=[("DmlExecutionProvider", dml)])
        if s.get_providers()[0] != "DmlExecutionProvider":
            raise AppError("DirectML을 쓸 수 없는 그래픽카드입니다.")
        _session = s
    return _session


def run_dml_probe():
    """자식 프로세스용: GPU로 한 조각을 분리해 CPU 결과와 비교한다. 맞는 설정을 찾으면 그 설정으로 끝낸다."""
    import numpy as np
    import torch
    import core
    model = core.demucs_model()
    m = model.models[0] if hasattr(model, "models") else model
    g = torch.Generator().manual_seed(1)
    mix = torch.randn(1, 2, int(m.segment * m.samplerate), generator=g) * 0.2
    with torch.no_grad():
        want = m(mix)
    for mode in ((99, 1), (0, 1)):
        try:
            got = core.onnx_forward(m, dml_session(mode))(mix)
            err = float((want - got).abs().max()) / (float(want.abs().max()) + 1e-6)
            log(f"[DirectML] 설정 {mode}: 오차 {err:.5f}, 최대 {float(got.abs().max()):.3g} (정상 {float(want.abs().max()):.3g})")
        except Exception as e:
            log(f"[DirectML] 설정 {mode}: {e}")
            continue
        if np.isfinite(err) and err < 0.02:
            DML_OK.write_text(f"{mode[0]} {mode[1]}")
            sys.exit(0)
    try:  # 기본 계산 하나하나를 GPU와 CPU로 비교해 남긴다(다음 수정에 쓴다)
        import onnxruntime as ort
        diag = ROOT / "dml_diag.onnx"
        diag.unlink(missing_ok=True)
        _fetch(_MODEL_HOST + "diag.onnx", "dc56f23624324e9fcf710dff603511f2f0a81f92b68a455ec62ca0e8fed3dc40", diag,
               lambda p: None, 0, 1)
        r = np.random.default_rng(0)
        feed = {"xn": r.standard_normal((1, 4, 2048, 336), np.float32),
                "xtn": r.standard_normal((1, 2, 343980), np.float32), "v": r.standard_normal(48000, np.float32)}
        ref = ort.InferenceSession(str(diag), providers=["CPUExecutionProvider"])
        names = [o.name for o in ref.get_outputs()]
        want = ref.run(None, feed)
        for dev in (0, 1):
            try:
                opts = ort.SessionOptions()
                opts.enable_mem_pattern = False
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                sess = ort.InferenceSession(str(diag), opts, providers=[("DmlExecutionProvider", {"device_id": str(dev)})])
                got = sess.run(None, feed)
                log(f"[DirectML] 기본 계산 비교(장치 {dev}): " + ", ".join(
                    f"{n}={float(np.abs(x - y).max() / (np.abs(y).max() + 1e-6)):.3g}" for n, x, y in zip(names, got, want)))
            except Exception as e:
                log(f"[DirectML] 장치 {dev}: {e}")
    except Exception as e:
        log(f"[DirectML] 기본 계산 비교 실패: {e}")
    try:  # 어느 층에서 틀어지는지 남긴다(다음 수정에 쓴다)
        import onnxruntime as ort
        feed = core.onnx_forward(m, None, feed_only=True)(mix)
        cpu = ort.InferenceSession(str(DML_MODEL), providers=["CPUExecutionProvider"])
        names = [o.name for o in cpu.get_outputs()]
        a, b = dml_session((0, 1)).run(None, feed), cpu.run(None, feed)
        log("[DirectML] 층별 오차: " + ", ".join(
            f"{n}={float(np.abs(x - y).max() / (np.abs(y).max() + 1e-6)):.3g}" for n, x, y in zip(names, a, b)))
    except Exception as e:
        log(f"[DirectML] 층별 비교 실패: {e}")
    sys.exit(3)


def dml_checked():
    """처음 한 번은 별도 프로세스에서 시험한다(드라이버 문제로 프로그램이 통째로 꺼질 수 있어서)."""
    if DML_OK.is_file():
        return True
    if DML_BAD.is_file():
        return False
    base = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, sys.argv[0]]
    try:
        p = subprocess.run([*base, "--dmlprobe"], timeout=600, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ok = p.returncode == 0
        if not ok:
            log(f"[DirectML] 시험 실패, 종료 코드 {p.returncode}")
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"[DirectML] {e}")
        ok = False
    if not ok:
        try:
            DML_BAD.write_text("1")
        except OSError:
            pass
    return ok and DML_OK.is_file()
