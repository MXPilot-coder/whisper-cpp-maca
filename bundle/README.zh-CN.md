# whisper.cpp v1.7.6 沐曦适配

[English](README.md) · [简体中文](README.zh-CN.md)

## 迁移范围

使用 C500 对命令行语音转录执行评测，验证 GGML mcBLAS 适配。

- 上游版本: [a8d002cfd879315632a579e73f0148d06959de36](https://github.com/ggml-org/whisper.cpp/tree/a8d002cfd879315632a579e73f0148d06959de36)
- 评测方法、测试集与通过标准: [EVALUATION.zh-CN.md](EVALUATION.zh-CN.md)
- [migration.patch](migration.patch)
- [evaluation.json](evaluation.json)
- [evaluate.py](evaluate.py)
- [LICENSE](LICENSE)
- [ggml/src/ggml-blas/CMakeLists.txt](ggml/src/ggml-blas/CMakeLists.txt)
- [ggml/src/ggml-blas/ggml-blas.cpp](ggml/src/ggml-blas/ggml-blas.cpp)
- [ggml/src/ggml-blas/ggml-blas-maca.h](ggml/src/ggml-blas/ggml-blas-maca.h)

## 覆盖限制

只测试一段固定英文录音和 tiny.en 检查点，未覆盖其他语言、WER 语料、服务接口或速度。
