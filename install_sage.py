#!/usr/bin/env python3
"""
SageAttention2 для Google Colab — установка готовых сборок и сборка при их
отсутствии.

    python install_sage.py            # поставить сборку под текущий рантайм
    python install_sage.py --test     # то же + прогон ядра на GPU
    python install_sage.py --list     # что уже собрано
    python install_sage.py --build    # собрать и опубликовать (нужен токен)
    python install_sage.py --local x.zip

Лицензия: Apache-2.0 (для кода установщика и сборок SageAttention),
см. LICENSE и NOTICE рядом.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# ─────────────────────────── кто мы и где мы ───────────────────────────
OWNER = "vibesnow23"
REPO = "sageattention2-colab"
TAG = "artifacts"
UPSTREAM = "https://github.com/thu-ml/SageAttention"
UA = "sageattention2-colab/1.0 (+github.com/%s/%s)" % (OWNER, REPO)

RELEASE_URL = "https://github.com/{o}/{r}/releases/download/{t}/{n}"
API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"

MIN_ARCH = (8, 0)  # SageAttention2 рассчитан на Ampere и новее

ARCH_NAMES = {
    (7, 0): "V100", (7, 5): "T4", (8, 0): "A100", (8, 6): "A10/A40",
    (8, 9): "L4/L40/4090", (9, 0): "H100", (10, 0): "B200", (12, 0): "5090",
}


# ─────────────────────────── вывод ───────────────────────────
class _C:
    on = os.environ.get("NO_COLOR") is None

    @classmethod
    def _w(cls, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if cls.on else text

    @classmethod
    def dim(cls, t): return cls._w("2", t)
    @classmethod
    def bold(cls, t): return cls._w("1", t)
    @classmethod
    def cyan(cls, t): return cls._w("36", t)
    @classmethod
    def green(cls, t): return cls._w("32", t)
    @classmethod
    def yellow(cls, t): return cls._w("33", t)
    @classmethod
    def red(cls, t): return cls._w("31", t)
    @classmethod
    def magenta(cls, t): return cls._w("35", t)


def ok(msg: str) -> None:
    print(f"  {_C.green('✓')} {msg}")


def info(msg: str) -> None:
    print(f"  {_C.cyan('·')} {msg}")


def warn(msg: str) -> None:
    print(f"  {_C.yellow('!')} {msg}")


def fail(msg: str) -> None:
    print(f"  {_C.red('✗')} {msg}")


def step(n: int, total: int, title: str) -> None:
    print(f"\n{_C.dim(f'[{n}/{total}]')} {_C.bold(title)}")


def banner() -> None:
    print()
    print(f"  {_C.magenta('SageAttention2')} {_C.dim('·')} prebuilt runtimes for Colab")
    print(f"  {_C.dim(f'unofficial builds by {OWNER} · github.com/{OWNER}/{REPO}')}")


def field(name: str, value: str) -> None:
    print(f"      {_C.dim(f'{name:<7}')} {value}")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


# ─────────────────────────── окружение ───────────────────────────
def rc() -> dict:
    """Ключ рантайма: cp312-torch2.9.0_cu126-sm90."""
    import torch

    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    tv = torch.__version__.split("+")[0]
    cu = (torch.version.cuda or "cpu").replace(".", "")
    arch = None
    gpu = None
    if torch.cuda.is_available():
        maj, minr = torch.cuda.get_device_capability()
        arch = (maj, minr)
        gpu = torch.cuda.get_device_name(0)
    key = f"{py}-torch{tv}_cu{cu}" + (f"-sm{arch[0]}{arch[1]}" if arch else "")
    return {"py": py, "torch": tv, "cuda": torch.version.cuda, "arch": arch,
            "gpu": gpu, "key": key, "torchver": torch.__version__}


def build_name(r: dict) -> str:
    return f"sageattention2-{r['key']}.zip"


def site_packages() -> Path:
    for p in sys.path:
        if p.endswith(("site-packages", "dist-packages")):
            return Path(p)
    return Path(sysconfig.get_path("purelib"))


def gh_token() -> str:
    for env in ("GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(env, "").strip():
            return os.environ[env].strip()
    try:
        from google.colab import userdata  # type: ignore

        for name in ("GH_TOKEN", "GITHUB_TOKEN"):
            try:
                val = (userdata.get(name) or "").strip()
                if val:
                    return val
            except Exception:
                pass
    except Exception:
        pass
    return ""


# ─────────────────────────── сеть ───────────────────────────
def _get(url: str, dest: Path = None, quiet: bool = False) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            sink = open(dest, "wb") if dest else None
            done = 0
            try:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    if sink:
                        sink.write(chunk)
                    done += len(chunk)
                    if not quiet and total:
                        _bar(done, total, t0)
            finally:
                if sink:
                    sink.close()
    except urllib.error.HTTPError as e:
        if not quiet:
            print()
        if e.code == 404:
            return False
        raise RuntimeError(f"HTTP {e.code} на {url}")
    except urllib.error.URLError as e:
        if not quiet:
            print()
        raise RuntimeError(f"сеть недоступна: {e.reason}")
    if not quiet and total:
        print()
    return True


def _bar(done: int, total: int, t0: float) -> None:
    width = 28
    frac = min(done / total, 1.0)
    filled = int(width * frac)
    speed = done / max(time.time() - t0, 0.001)
    bar = "█" * filled + "░" * (width - filled)
    sys.stdout.write(
        f"\r      {_C.dim('▕')}{_C.cyan(bar)}{_C.dim('▏')} "
        f"{human(done)} / {human(total)}  {_C.dim(human(speed) + '/s')}")
    sys.stdout.flush()


def api(method: str, path: str, payload=None, token: str = None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", UA)
    if data:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
            return r.status, (json.loads(body) if body else None)
    except urllib.error.HTTPError as e:
        return e.code, None


def upload_asset(token: str, release: dict, path: Path, name: str) -> bool:
    url = f"{UPLOADS}/repos/{OWNER}/{REPO}/releases/{release['id']}/assets?name={name}"
    size = path.stat().st_size
    with open(path, "rb") as f:
        req = urllib.request.Request(url, data=f, method="POST")
        req.add_header("User-Agent", UA)
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Content-Type", "application/octet-stream")
        req.add_header("Content-Length", str(size))
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                return r.status in (200, 201)
        except urllib.error.HTTPError as e:
            fail(f"загрузка {name}: HTTP {e.code}")
            body = e.read()[:300]
            print(f"      {_C.dim(body.decode('utf-8', 'replace'))}")
            return False


# ─────────────────────────── хеши ───────────────────────────
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(root: Path, manifest: Path) -> None:
    lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {p.relative_to(root).as_posix()}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_tree(root: Path, manifest: Path) -> tuple[bool, str]:
    """Проверка каждого файла + отсутствие лишних."""
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        expected[rel.strip().lstrip("*")] = digest.lower()

    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}

    extra = actual - set(expected) - {"MANIFEST.sha256"}
    if extra:
        return False, f"лишние файлы в архиве: {', '.join(sorted(extra)[:3])}"

    missing = set(expected) - actual
    if missing:
        return False, f"нет файлов: {', '.join(sorted(missing)[:3])}"

    for rel, digest in expected.items():
        if sha256_file(root / rel) != digest:
            return False, f"не совпал SHA256: {rel}"
    return True, ""


# ─────────────────────────── установка ───────────────────────────
def install_zip(zip_path: Path, target: Path, sidecar: Path = None) -> bool:
    if sidecar and sidecar.exists():
        want = sidecar.read_text(encoding="utf-8").split()[0].strip().lower()
        got = sha256_file(zip_path)
        if got != want:
            fail(f"архив повреждён: sha256 {got[:16]}… ≠ {want[:16]}…")
            return False
        ok(f"sha256 архива совпал {_C.dim(got[:16] + '…')}")
    elif sidecar:
        warn("рядом нет .sha256 — сверяю только содержимое")

    tmp = Path(tempfile.mkdtemp(prefix="sa2-unpack-"))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            bad = zf.testzip()
            if bad:
                fail(f"битая запись в архиве: {bad}")
                return False
            zf.extractall(tmp)

        manifest = tmp / "MANIFEST.sha256"
        if not manifest.exists():
            fail("в архиве нет MANIFEST.sha256 — отказываюсь ставить")
            return False

        good, why = verify_tree(tmp, manifest)
        if not good:
            fail(f"проверка не прошла: {why}")
            return False
        count = len([p for p in (tmp / "sageattention").rglob("*") if p.is_file()])
        ok(f"проверено файлов: {count}")

        src = tmp / "sageattention"
        if not src.is_dir():
            fail("в архиве нет пакета sageattention/")
            return False

        dst = target / "sageattention"
        if dst.exists():
            shutil.rmtree(dst)
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        for so in dst.rglob("*.so"):
            os.chmod(so, 0o755)

        rec = tmp / "record.json"
        if rec.exists():
            meta = json.loads(rec.read_text(encoding="utf-8"))
            field("собрано", f"{meta.get('built_at', '?')} на {meta.get('gpu') or 'CPU'}")
            field("upstream", (meta.get("upstream_commit") or "?")[:12])
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def smoke() -> bool:
    code = (
        "import torch\n"
        "from sageattention import sageattn\n"
        "q = torch.randn(1, 8, 512, 128, dtype=torch.float16, device='cuda')\n"
        "o = sageattn(q, q, q, tensor_layout='HND')\n"
        "torch.cuda.synchronize()\n"
        "print('ok', tuple(o.shape), o.dtype)\n"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode == 0:
        ok(f"ядро работает {_C.dim(p.stdout.strip().splitlines()[-1])}")
        return True
    fail("ядро не запустилось:")
    for line in (p.stdout + p.stderr).strip().splitlines()[-6:]:
        print(f"      {_C.dim(line)}")
    return False


# ─────────────────────────── сборка ───────────────────────────
def _run(cmd, cwd=None, env=None, log: Path = None) -> int:
    print(f"      {_C.dim('$ ' + ' '.join(str(c) for c in cmd))}")
    fh = open(log, "a", encoding="utf-8") if log else None
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1,
                         encoding="utf-8", errors="replace")
    for line in p.stdout:
        line = line.rstrip()
        print(f"      {_C.dim(line)}")
        if fh:
            fh.write(line + "\n")
    p.wait()
    if fh:
        fh.close()
    return p.returncode


def build(r: dict, log: Path) -> tuple[Path, dict] | tuple[None, None]:
    if shutil.which("nvcc") is None:
        fail("nvcc не найден — собрать из исходников не выйдет")
        return None, None

    work = Path(tempfile.mkdtemp(prefix="sa2-build-"))
    try:
        src = work / "SageAttention"
        info(f"клонирую {UPSTREAM}")
        if _run(["git", "clone", "--depth", "1", UPSTREAM, str(src)], log=log):
            fail("git clone не удался")
            return None, None
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True,
                                text=True).stdout.strip()

        if not shutil.which("ninja"):
            info("ставлю ninja")
            _run([sys.executable, "-m", "pip", "install", "-q", "ninja"], log=log)

        setup_py = src / "setup.py"
        patched = False
        if setup_py.exists():
            text = setup_py.read_text(encoding="utf-8")
            if "-std=c++17" in text:
                setup_py.write_text(text.replace("-std=c++17", "-std=c++20"), encoding="utf-8")
                patched = True
                info("setup.py: -std=c++17 → -std=c++20 (torch ≥ 2.13)")

        env = os.environ.copy()
        env["MAX_JOBS"] = str(min(8, os.cpu_count() or 4))
        if patched:
            for k in ("CXX_APPEND_FLAGS", "NVCC_APPEND_FLAGS"):
                env[k] = (env.get(k, "") + " -std=c++20").strip()
        if r["arch"]:
            env["TORCH_CUDA_ARCH_LIST"] = f"{r['arch'][0]}.{r['arch'][1]}"

        info(f"компилирую под sm{r['arch'][0]}{r['arch'][1]} (MAX_JOBS={env['MAX_JOBS']}) — это долго")

        target = site_packages()
        dst = target / "sageattention"
        pkg = src / "sageattention"
        built_ok = False

        if _run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=src, env=env, log=log) == 0 and list(pkg.glob("*.so")):
            ok("собрано (build_ext)")
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(pkg, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            built_ok = True
        else:
            warn("build_ext не сработал, пробую pip install")
            if _run([sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation",
                     "--no-deps", "--force-reinstall", "."], cwd=src, env=env, log=log) == 0 and list(dst.glob("*.so")):
                ok("собрано (pip install)")
                built_ok = True

        if not built_ok:
            fail(f"сборка не удалась, лог: {log}")
            return None, None

        for so in dst.rglob("*.so"):
            os.chmod(so, 0o755)

        stage = work / "stage"
        stage.mkdir()
        shutil.copytree(dst, stage / "sageattention", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("LICENSE", "NOTICE"):
            local = Path(__file__).resolve().parent / name
            if local.exists():
                shutil.copy(local, stage / name)
        if not (stage / "LICENSE").exists():
            _get("https://raw.githubusercontent.com/thu-ml/SageAttention/main/LICENSE",
                 stage / "LICENSE", quiet=True)

        meta = {
            "name": "SageAttention2",
            "key": r["key"],
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "torch": r["torchver"],
            "cuda": r["cuda"],
            "arch": f"sm{r['arch'][0]}{r['arch'][1]}" if r["arch"] else None,
            "gpu": r["gpu"],
            "upstream_commit": commit,
            "modifications": "setup.py: -std=c++17 -> -std=c++20" if patched else "none",
            "built_by": OWNER,
        }
        (stage / "record.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        write_manifest(stage, stage / "MANIFEST.sha256")

        out_dir = Path(os.environ.get("SAGE_OUT_DIR", "/content")) if os.path.isdir("/content") else Path.cwd()
        zip_path = out_dir / build_name(r)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(stage).as_posix())
        ok(f"упаковано: {zip_path.name} ({human(zip_path.stat().st_size)})")
        return zip_path, meta
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ─────────────────────────── публикация ───────────────────────────
def publish(zip_path: Path, meta: dict) -> bool:
    token = gh_token()
    if not token:
        warn("нет GH_TOKEN — пропускаю публикацию")
        return False

    st, rel = api("GET", f"/repos/{OWNER}/{REPO}/releases/tags/{TAG}", token=token)
    if st == 404:
        info("создаю релиз " + TAG)
        st, rel = api("POST", f"/repos/{OWNER}/{REPO}/releases", {
            "tag_name": TAG,
            "name": "Prebuilt SageAttention2 for Colab",
            "body": ("Готовые сборки под рантаймы Google Colab.\n\n"
                     "Ставятся через `install_sage.py`, вручную качать не обязательно.\n"
                     f"Каждая сборка проверяется по SHA256, список файлов — в `MANIFEST.sha256`.\n\n"
                     f"Собрано `{OWNER}`, Apache-2.0, см. LICENSE/NOTICE в архиве."),
        }, token=token)
    if not rel:
        fail(f"не смог получить релиз (HTTP {st})")
        return False

    sidecar = zip_path.with_suffix(zip_path.suffix + ".sha256")
    sidecar.write_text(f"{sha256_file(zip_path)}  {zip_path.name}\n", encoding="utf-8")

    for path, name in ((zip_path, zip_path.name), (sidecar, sidecar.name)):
        existing = next((a for a in rel.get("assets", []) if a["name"] == name), None)
        if existing:
            api("DELETE", f"/repos/{OWNER}/{REPO}/releases/assets/{existing['id']}", token=token)
        if upload_asset(token, rel, path, name):
            ok(f"опубликовано {name}")

    info(f"github.com/{OWNER}/{REPO}/releases/tag/{TAG}")
    return True


# ─────────────────────────── прочее ───────────────────────────
def list_builds() -> None:
    st, rel = api("GET", f"/repos/{OWNER}/{REPO}/releases/tags/{TAG}")
    if st == 404 or not rel:
        warn("релиза ещё нет — ничего не собрано")
        return
    assets = [a for a in rel.get("assets", []) if a["name"].endswith(".zip")]
    if not assets:
        warn("в релизе нет сборок")
        return
    print()
    for a in sorted(assets, key=lambda x: x["name"]):
        key = a["name"].removeprefix("sageattention2-").removesuffix(".zip")
        print(f"  {_C.cyan(key.ljust(38))} {_C.dim(human(a['size']))}")
    print(f"\n  {_C.dim(f'всего: {len(assets)} · github.com/{OWNER}/{REPO}/releases/tag/{TAG}')}")


def check_colab(r: dict, force: bool) -> bool:
    if sys.platform != "linux":
        warn(f"платформа {sys.platform} — сборки рассчитаны на Linux/Colab")
        if not force:
            return False
    if not r["arch"]:
        warn("CUDA недоступна: включи GPU в Colab (Среда выполнения → Сменить тип)")
        return False
    if r["arch"] < MIN_ARCH:
        name = ARCH_NAMES.get(r["arch"], "?")
        warn(f"{name} (sm{r['arch'][0]}{r['arch'][1]}) старее Ampere — "
             "SageAttention2 рассчитан на sm80+")
        if not force:
            info("если всё же надо — добавь --force")
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="install_sage.py",
        description="SageAttention2 для Colab: prebuilt-first, сборка как фолбэк.")
    ap.add_argument("--build", action="store_true", help="собрать заново и опубликовать")
    ap.add_argument("--no-publish", action="store_true", help="собрать без загрузки на GitHub")
    ap.add_argument("--no-build", action="store_true", help="только готовая сборка")
    ap.add_argument("--test", action="store_true", help="прогнать ядро на GPU")
    ap.add_argument("--list", action="store_true", help="список готовых сборок")
    ap.add_argument("--local", default=None, help="локальный zip вместо скачивания")
    ap.add_argument("--target", default=None, help="папка установки")
    ap.add_argument("--force", action="store_true", help="игнорировать проверки окружения")
    ap.add_argument("--no-color", action="store_true", help="без ANSI-цветов")
    args = ap.parse_args()

    if args.no_color:
        _C.on = False

    banner()
    if args.list:
        list_builds()
        return

    r = rc()
    target = Path(args.target) if args.target else site_packages()
    name = build_name(r)

    step(1, 3, "окружение")
    field("python", sys.version.split()[0])
    field("torch", r["torchver"])
    field("cuda", r["cuda"] or "нет")
    field("gpu", f"{r['gpu']} (sm{r['arch'][0]}{r['arch'][1]})" if r["arch"] else "нет")
    field("ключ", _C.cyan(r["key"]))

    if not check_colab(r, args.force):
        fail("окружение не подходит — выхожу")
        sys.exit(2)

    step(2, 3, "готовая сборка")
    ok_install = False
    if args.local:
        ok_install = install_zip(Path(args.local), target)
    elif not args.build:
        tmp = Path(tempfile.mkdtemp(prefix="sa2-get-"))
        zp = tmp / name
        side = tmp / (name + ".sha256")
        url = RELEASE_URL.format(o=OWNER, r=REPO, t=TAG, n=name)
        info(f"ищу {name}")
        try:
            if _get(url, zp):
                _get(url + ".sha256", side)
                ok_install = install_zip(zp, target, side)
            else:
                info("такой сборки пока нет")
        except RuntimeError as e:
            warn(str(e))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    if not ok_install:
        if args.no_build:
            fail("готовой сборки нет, а сборка запрещена (--no-build)")
            sys.exit(3)
        step(3, 3, "сборка из исходников")
        log = Path("/content/sage_build.log") if os.path.isdir("/content") else Path("sage_build.log")
        zp, meta = build(r, log)
        if not zp:
            sys.exit(4)
        if not args.no_publish:
            publish(zp, meta)
        ok("установлено")

    if args.test and not smoke():
        sys.exit(5)

    print()
    print(f"  {_C.green('Готово.')} {_C.dim('from sageattention import sageattn')}")
    print(f"  {_C.dim(f'сборки: github.com/{OWNER}/{REPO} · вопросы: {OWNER}')}")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n  прервано")
        sys.exit(130)