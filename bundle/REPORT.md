# whisper.cpp v1.7.6 on MetaX C500

This trial reused the llama.cpp GGML BLAS patch on the identical upstream BLAS source. Acceptance transcribed the upstream JFK WAV with the pinned Whisper tiny.en model using `whisper-cli`. The C500 run recorded mcBLAS SGEMM calls. The normalized transcript and segment offsets matched the CPU baseline. The result covers this English sample and supported FP32 SGEMM. Other languages, larger models, the server and speed were outside the trial.

Apply `migration.patch` to pinned v1.7.6, configure `GGML_BLAS=ON`, `GGML_BLAS_VENDOR=MetaX`, `GGML_CPU_REPACK=OFF`, `MACA_ROOT=/opt/maca`, then build `whisper-cli`. Model revision `5359861c739e955e79d9a303bcbc70fb988958b1`. Use `evaluate.py` and `evaluation.json` to reproduce and inspect the result.
