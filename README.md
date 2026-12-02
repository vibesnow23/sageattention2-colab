# SageAttention2 for Google Colab

Prebuilt [SageAttention2](https://github.com/thu-ml/SageAttention) binaries for
Google Colab runtimes — no need to wait 20–40 minutes for compilation every time
Colab updates its PyTorch version.

> **Unofficial.** Builds are maintained by [vibesnow23](https://github.com/vibesnow23)
> and are not affiliated with the SageAttention authors or Tsinghua University.
> Licensed under Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Installation

```bash
!wget -q https://raw.githubusercontent.com/vibesnow23/sageattention2-colab/main/install_sage.py -O install_sage.py \
  && python install_sage.py --test
```

The installer detects your runtime (`python` + `torch` + `CUDA` + GPU architecture),
downloads the matching build, verifies the SHA256 of every file, and installs it.
If no prebuilt archive exists yet, it falls back to building from source **locally**.
A normal install never uploads or publishes anything.

```text
$ python install_sage.py

  SageAttention2 · prebuilt runtimes for Colab
  unofficial builds by vibesnow23 · github.com/vibesnow23/sageattention2-colab

[1/3] environment
      python  3.12.11
      torch   2.9.0+cu126
      cuda    12.6
      gpu     NVIDIA L4 (sm89)
      key     cp312-torch2.9.0_cu126-sm89

[2/3] prebuilt
  · looking for sageattention2-cp312-torch2.9.0_cu126-sm89.zip
  · ▕████████████████████████████▏ 15.4 MB / 15.4 MB  18.2 MB/s
  ✓ archive sha256 matched 9f2c1a3d8b7e4c05…
  ✓ verified files: 23
  ✓ built 2026-11-18T09:41:02Z on NVIDIA L4
  ✓ kernel ok (1, 8, 512, 128) torch.float16

  Done. from sageattention import sageattn
```

## CLI Options

| Command | Description |
|---|---|
| `python install_sage.py` | Install prebuilt binary; if missing, build locally (never publish) |
| `--test` | Also run a GPU smoke test |
| `--list` | List available prebuilt archives |
| `python install_sage.py --build` | Build and publish to Releases (maintainer action; requires `GH_TOKEN`) |
| `python install_sage.py --build --no-publish` | Build locally without publishing |
| `--no-build` | Install prebuilt only, fail if not found |
| `--local file.zip` | Install from a local archive |
| `--force` | Bypass environment/architecture checks |

## How It Works

No binaries are stored in git — keeping `git clone` fast and lightweight.
Archives live in [Releases](https://github.com/vibesnow23/sageattention2-colab/releases/tag/artifacts)
under deterministic names:

```text
sageattention2-<python>-torch<version>_cu<cuda>-sm<arch>.zip
sageattention2-cp312-torch2.9.0_cu126-sm89.zip
```

Checking whether a build exists is a simple `GET` request to that URL (`404` means not built yet).
If it is missing, the installer compiles and installs locally. It does not publish the result.

## Integrity & Trust

- Each archive has a `<file>.zip.sha256` sidecar in the release.
- Inside each archive, `MANIFEST.sha256` lists the SHA256 of **every** file.
- The installer verifies the archive hash, extracts to a temporary directory,
  checks every file hash and ensures **no extra files** are present before copying
  into `site-packages`.
- `record.json` inside the archive records the exact upstream commit and any modifications.

**Honest caveat:** SHA256 protects against corrupted downloads and CDN/mirror tampering,
not against a malicious repository owner. Trust still rests with whoever publishes the builds.
If you want independent verification, compare the release `sha256sum` against a local `--build`.

## Supported Runtimes

Built for actual Colab runtimes, one archive per `python + torch + cuda + arch` tuple.
SageAttention2 targets **Ampere and newer** (`sm80+`): A100, L4, L40, 4090, H100.
On older GPUs (T4/V100), the installer will warn and exit unless `--force` is passed.

## Building Yourself

For a normal user, a missing prebuilt archive is compiled locally automatically; no token is needed
and nothing is uploaded. Maintainers can explicitly build and publish a new archive with:

```python
import os
os.environ["GH_TOKEN"] = "..."  # or Colab Secrets -> GH_TOKEN (Contents: RW)
```

```bash
!python install_sage.py --build
```

To build locally without uploading, use `!python install_sage.py --build --no-publish`.
The script packages the archive with `MANIFEST.sha256` and, only for the explicit publishing
command, uploads it and its SHA256 sidecar to the `artifacts` release.

## License

Both the installer and the prebuilt SageAttention2 binaries are licensed under
the Apache License, Version 2.0 — see [LICENSE](LICENSE), [NOTICE](NOTICE),
and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Credits to the SageAttention authors: Jintao Zhang, Jia Wei, Haofeng Huang,
Pengle Zhang, Jun Zhu, and Jianfei Chen.
