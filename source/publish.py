"""업데이트 묶음 만들기: python publish.py <배포 저장소 폴더> "바뀐 점" [--exe-url URL --exe 파일]"""
import argparse, hashlib, json, re, sys, zipfile  # noqa: E401
from pathlib import Path
APP = Path(__file__).parent / "app"
a = argparse.ArgumentParser(); a.add_argument("repo", type=Path); a.add_argument("notes")  # noqa: E702
a.add_argument("--exe", type=Path); a.add_argument("--exe-url"); a = a.parse_args()  # noqa: E702
v = {}
exec((APP / "version.py").read_text(encoding="utf-8"), v)
old = a.repo / "latest.json"
prev = json.loads(old.read_text(encoding="utf-8")) if old.is_file() else {}
if prev and prev["runtime"] != v["RUNTIME"] and not a.exe:
    sys.exit("RUNTIME이 바뀌었으므로 --exe 와 --exe-url 이 필요합니다.")
name = f"app-{v['VERSION']}.zip"
with zipfile.ZipFile(a.repo / name, "w", zipfile.ZIP_DEFLATED) as z:
    for m in ("app", "core", "ui", "gpu", "updater", "version"):
        z.write(APP / f"{m}.py", f"{m}.py")
info = {"version": v["VERSION"], "runtime": v["RUNTIME"], "file": name, "notes": a.notes,
        "sha256": hashlib.sha256((a.repo / name).read_bytes()).hexdigest(),
        "exe_url": a.exe_url or prev.get("exe_url", ""),
        "exe_sha256": hashlib.sha256(a.exe.read_bytes()).hexdigest() if a.exe else prev.get("exe_sha256", "")}
old.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(info["version"], name)
