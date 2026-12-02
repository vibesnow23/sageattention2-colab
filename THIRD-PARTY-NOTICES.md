# Third-Party Notices

The compiled extensions (`*.so`) link against the libraries listed below.
Their respective licenses apply to the corresponding parts of the binaries.

| Component | License | Source |
|---|---|---|
| SageAttention | Apache-2.0 | https://github.com/thu-ml/SageAttention |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch |
| Triton | MIT | https://github.com/triton-lang/triton |
| CUTLASS | BSD-3-Clause | https://github.com/NVIDIA/cutlass |
| CUDA Toolkit / runtime | NVIDIA CUDA EULA | https://docs.nvidia.com/cuda/eula/ |
| CPython | PSF-2.0 | https://docs.python.org/3/license.html |

PyTorch, Triton, and CUDA are not bundled in the release archives — they are
expected to be present in the Colab runtime. Each archive contains only the
SageAttention2 package and project license/notice files.

See [LICENSE](LICENSE) for the Apache-2.0 text and [NOTICE](NOTICE) for
attribution and modification details.