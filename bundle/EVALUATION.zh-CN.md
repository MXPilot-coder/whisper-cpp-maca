# whisper.cpp v1.7.6 沐曦适配 · 评测

[English](EVALUATION.md) · [简体中文](EVALUATION.zh-CN.md)

## 测试输入

固定输入是上游 JFK WAV 和 tiny.en 模型。CPU 与 MACA 使用相同贪心参数和音频。

- 机器可读测试清单: [test-suite.json](test-suite.json)
- 评测入口: [evaluate.py](evaluate.py)
- 原始结果: [evaluation.json](evaluation.json)

## 如何评测

设置 DELIVERY、UPSTREAM 和 MODEL，分别指向本交付、固定上游源码及 tiny.en 文件。评测工作目录需要 source/samples/jfk.wav。

```sh
git -C "$UPSTREAM" apply "$DELIVERY/migration.patch"
export MACA_HOME=/opt/maca MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/lib64:${LD_LIBRARY_PATH:-}
cmake -S "$UPSTREAM" -B "$UPSTREAM/build" -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=MetaX -DGGML_CPU_REPACK=OFF
cmake --build "$UPSTREAM/build" --target whisper-cli -j 8
mkdir -p "$PWD/whisper-evaluation/artifacts" "$PWD/whisper-evaluation/source/samples"
cp "$UPSTREAM/samples/jfk.wav" "$PWD/whisper-evaluation/source/samples/"
cp "$DELIVERY/migration.patch" "$PWD/whisper-evaluation/artifacts/"
python3 "$DELIVERY/evaluate.py" "$UPSTREAM/build/bin/whisper-cli" "$MODEL" "$PWD/whisper-evaluation/artifacts"
```

## 通过标准

- `known_audio_transcription` — 规范化文本包含固定 JFK 短语。
- `cpu_gpu_transcription_parity` — CPU 与 MACA 规范化转录完全一致。
- `segment_timestamps` — 分段时间偏移列表完全一致。
- `maca_encoder_gemm` — C500 有 mcBLAS 调用，CPU 对照调用为零。

## 覆盖限制

只测试一段固定英文录音和 tiny.en 检查点，未覆盖其他语言、WER 语料、服务接口或速度。
