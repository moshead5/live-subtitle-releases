"""exe의 시작점. 내려받은 새 코드가 있으면 그것을, 문제가 있으면 exe에 든 코드를 실행한다.

이 파일은 자동 업데이트로 바뀌지 않으므로 최대한 단순하게 유지한다.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import version as builtin

ROOT = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "LiveSubtitleMaker"
CODE = ROOT / "code"
MODULES = ("app", "core", "ui", "gpu", "updater", "version")
MAX_FAILS = 2  # 이만큼 연속으로 시작에 실패한 버전은 쓰지 않는다


def number(v):
    return tuple(int(x) for x in v.split("."))


def fails(d):
    try:
        return int((d / "fails").read_text())
    except (OSError, ValueError):
        return 0


def pick(skip):
    best, best_v = None, number(builtin.VERSION)
    for d in CODE.glob("*") if CODE.is_dir() else ():
        try:
            info = json.loads((d / "info.json").read_text(encoding="utf-8"))
            v = number(info["version"])
            if info["runtime"] == builtin.RUNTIME and v > best_v and fails(d) < MAX_FAILS and d not in skip:
                best, best_v = d, v
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return best


def start(d, count):
    if d:
        if count:  # 창이 정상적으로 뜨면 app이 이 기록을 지운다
            (d / "fails").write_text(str(fails(d) + 1))
        sys.path.insert(0, str(d))
    for m in MODULES:  # 다른 버전의 코드가 섞이지 않게 비우고 새로 읽는다
        sys.modules.pop(m, None)
    importlib.invalidate_caches()
    return importlib.import_module("app")


def main():
    broken = []
    while True:
        d = pick(broken)
        try:
            app = start(d, count=len(sys.argv) == 1)
            break
        except Exception:  # 이 버전을 빼고 그다음으로 새로운 버전을 쓴다
            if not d:
                raise
            broken.append(d)
            sys.path.remove(str(d))
            try:
                (d / "fails").write_text(str(MAX_FAILS))
            except OSError:
                pass
    app.main()


if __name__ == "__main__":
    main()
