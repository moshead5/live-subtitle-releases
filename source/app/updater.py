"""자동 업데이트. 평소에는 작은 코드 묶음만, 부품이 바뀔 때만 exe 전체를 받는다."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from version import RUNTIME, VERSION

BASE = os.environ.get("LSM_UPDATE_URL") or \
    "https://raw.githubusercontent.com/moshead5/live-subtitle-releases/main/"
CODE = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "LiveSubtitleMaker" / "code"


class UpdateError(Exception):
    pass


def number(v):
    return tuple(int(x) for x in v.split("."))


def fetch(url, path, sha, progress=lambda p: None):
    h, got = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=30) as r, open(path, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while chunk := r.read(1 << 18):
            f.write(chunk)
            h.update(chunk)
            got += len(chunk)
            if total:
                progress(min(1.0, got / total))
    if h.hexdigest() != sha:
        raise UpdateError("받은 업데이트 파일이 손상되었습니다. 잠시 뒤 다시 시도하세요.")


def check():
    """새 버전 정보를 돌려준다. 최신이면 None."""
    req = urllib.request.Request(BASE + "latest.json", headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=15) as r:
        info = json.loads(r.read(1 << 20))
    if not re.fullmatch(r"\d+(\.\d+){1,3}", info["version"]):
        raise UpdateError("업데이트 정보를 읽을 수 없습니다.")
    if number(info["version"]) <= number(VERSION):
        return None
    info["full"] = info["runtime"] != RUNTIME
    if not info["full"] and (CODE / info["version"] / "fails").is_file():
        return None  # 이 PC에서 시작하지 못한 버전은 다시 권하지 않는다
    return info


def install_code(info):
    """코드 묶음을 받아 설치한다. 다음 실행부터 launcher가 사용한다."""
    d = CODE / info["version"]
    if (d / "info.json").is_file():
        return
    CODE.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="part-", dir=CODE))
    try:
        fetch(BASE + info["file"], tmp / "code.zip", info["sha256"])
        with zipfile.ZipFile(tmp / "code.zip") as z:
            for n in z.namelist():
                if not re.fullmatch(r"\w+\.py", n):
                    raise UpdateError("업데이트 파일의 구성이 올바르지 않습니다.")
                (tmp / n).write_bytes(z.read(n))
        (tmp / "code.zip").unlink()
        (tmp / "info.json").write_text(json.dumps(
            {"version": info["version"], "runtime": info["runtime"]}), encoding="utf-8")
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def install_exe(info, progress):
    """실행 중인 exe를 새 exe로 바꾼다. Windows는 실행 중인 파일도 이름은 바꿀 수 있다."""
    exe = Path(sys.executable)
    new, old = exe.with_name(exe.name + ".new"), exe.with_name(exe.name + ".old")
    if not info["exe_url"].startswith(("https://", BASE)):
        raise UpdateError("업데이트 주소가 올바르지 않습니다.")
    try:
        fetch(info["exe_url"], new, info["exe_sha256"], progress)
        old.unlink(missing_ok=True)
        exe.rename(old)
        try:
            new.rename(exe)
        except OSError:
            old.rename(exe)
            raise
    except PermissionError as e:
        raise UpdateError("이 폴더에는 새 파일을 쓸 수 없습니다.\n프로그램을 바탕 화면이나 문서 폴더로 옮긴 뒤 "
                          "다시 시도하세요.") from e
    finally:
        new.unlink(missing_ok=True)


def restart():
    env = dict(os.environ, PYINSTALLER_RESET_ENVIRONMENT="1")
    cmd = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, sys.argv[0]]
    subprocess.Popen(cmd, env=env, close_fds=True)


def started_ok():
    """창이 정상적으로 떴음을 기록하고, 지난 버전과 교체된 exe를 치운다."""
    here = CODE / VERSION
    try:
        (here / "fails").unlink(missing_ok=True)
        for d in CODE.glob("*") if CODE.is_dir() else ():
            if d.name.startswith("part-") or number(d.name) < number(VERSION):
                shutil.rmtree(d, ignore_errors=True)
        if getattr(sys, "frozen", False):
            Path(sys.executable + ".old").unlink(missing_ok=True)
    except (OSError, ValueError):
        pass
