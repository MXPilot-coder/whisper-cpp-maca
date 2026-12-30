# whisper.cpp v1.7.6 on MACA · Evaluation

[English](EVALUATION.md) · [简体中文](EVALUATION.zh-CN.md)

## Test inputs

The fixed inputs are the upstream JFK WAV and the tiny.en model. The script uses the same greedy settings and input for CPU and MACA.

- Machine-readable test manifest: [test-suite.json](test-suite.json)
- Evaluator: [evaluate.py](evaluate.py)
- Raw results: [evaluation.json](evaluation.json)

## How to evaluate

Set DELIVERY, UPSTREAM and MODEL to this release, the pinned source checkout and the tiny.en file. The evaluator expects source/samples/jfk.wav next to the artifacts directory.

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

## Pass criteria

- `known_audio_transcription` — The normalized transcript contains the expected JFK phrase.
- `cpu_gpu_transcription_parity` — Normalized CPU and MACA transcripts are identical.
- `segment_timestamps` — The segment offset lists agree exactly.
- `maca_encoder_gemm` — The C500 profile records mcBLAS calls and the CPU profile records zero.

## Coverage limits

One fixed English clip and one tiny.en checkpoint were evaluated. Other languages, WER corpora, server requests and speed were outside this trial.
