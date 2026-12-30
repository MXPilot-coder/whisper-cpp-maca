# whisper.cpp v1.7.6 on MACA

[English](README.md) · [简体中文](README.zh-CN.md)

## Migration scope

The GGML mcBLAS adaptation was verified through command-line transcription on the C500.

- Pinned upstream: [a8d002cfd879315632a579e73f0148d06959de36](https://github.com/ggml-org/whisper.cpp/tree/a8d002cfd879315632a579e73f0148d06959de36)
- Evaluation, test fixtures and pass criteria: [EVALUATION.md](EVALUATION.md)
- [migration.patch](migration.patch)
- [evaluation.json](evaluation.json)
- [evaluate.py](evaluate.py)
- [LICENSE](LICENSE)
- [ggml/src/ggml-blas/CMakeLists.txt](ggml/src/ggml-blas/CMakeLists.txt)
- [ggml/src/ggml-blas/ggml-blas.cpp](ggml/src/ggml-blas/ggml-blas.cpp)
- [ggml/src/ggml-blas/ggml-blas-maca.h](ggml/src/ggml-blas/ggml-blas-maca.h)

## Coverage limits

One fixed English clip and one tiny.en checkpoint were evaluated. Other languages, WER corpora, server requests and speed were outside this trial.
