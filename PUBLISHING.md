# Publishing Builds

For the repository maintainer only. Regular users do not need this.

A normal installer run may build from source when no matching archive exists, but
that build is local only: it is installed in the current environment and is never
uploaded. Publishing is performed only by the explicit `--build` maintainer command.

## One-Time Setup

1. GitHub → Settings → Developer settings → Personal access tokens →
   **Fine-grained tokens** → New token.
2. Repository access: `sageattention2-colab` only.
3. Permissions → Repository permissions → **Contents: Read and write**.
4. In Google Colab: Secrets (key icon) → add `GH_TOKEN` with your token.

## Building & Uploading

Run this only as the maintainer, from the intended GPU/Colab runtime:

```bash
!python install_sage.py --build
```

This builds for the current runtime, packages `MANIFEST.sha256`, and uploads
two assets to the `artifacts` release:

```text
sageattention2-<key>.zip
sageattention2-<key>.zip.sha256
```

If an asset with the same name already exists, it is **deleted and re-uploaded**
(GitHub Releases does not support overwriting assets in place).

To build and install locally without publishing, run:

```bash
!python install_sage.py --build --no-publish
```

Do not provide a publishing token to regular users. The installer should only read
the token for the explicit publishing operation, after the build has completed.

## Verification

```bash
!python install_sage.py --list        # list published builds
!python install_sage.py --no-build    # test installing your own build as a user
```

## Release Tag

All builds live in a single rolling release tagged `artifacts` so the UI stays
clean and URLs remain predictable:

```text
https://github.com/vibesnow23/sageattention2-colab/releases/download/artifacts/<file>
```

## GitHub Limits

- Up to 1,000 assets per release, up to 2 GiB per file (plenty for ~15 MB archives).
- Do **not** use Git LFS for archives (1 GB storage / 1 GB bandwidth monthly limit).
