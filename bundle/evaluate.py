"""Independent fixed-model and fixed-audio Whisper CLI acceptance on CPU and MACA."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


EXPECTED_PHRASE = "ask not what your country can do for you ask what you can do for your country"
AUDIO_SHA = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"


def transcribe(binary, model, audio, workspace, device):
    env = {**os.environ, "GGML_MACA_BLAS_TRACE": "1"}
    env.pop("GGML_MACA_BLAS_DISABLE", None)
    if device == "cpu":
        env["GGML_MACA_BLAS_DISABLE"] = "1"
    prefix = workspace / (device + "-whisper")
    log = prefix.with_suffix(".log")
    with log.open("wb") as output:
        subprocess.run([str(binary), "-m", str(model), "-f", str(audio), "-l", "en", "-t", "4",
            "-bo", "1", "-bs", "1", "-tp", "0", "-nf", "-oj", "-of", str(prefix)],
            env=env, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=45)
    result = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    segments = result["transcription"]
    text = " ".join(re.findall(r"[a-z]+", " ".join(row["text"] for row in segments).lower()))
    timestamps = [row["offsets"] for row in segments]
    return {"text": text, "timestamps_ms": timestamps,
            "sgemm_calls": log.read_text(errors="replace").count("MXPILOT_MCBLAS_SGEMM ")}


def checksum(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main(binary, model, artifacts):
    workspace = artifacts.parent
    audio = workspace / "source/samples/jfk.wav"
    if checksum(audio) != AUDIO_SHA:
        raise RuntimeError("fixed audio fixture changed")
    (workspace / "acceptance.progress.json").write_text('{"step":"checking_cpu_gpu"}', encoding="utf-8")
    cpu = transcribe(binary, model, audio, workspace, "cpu")
    gpu = transcribe(binary, model, audio, workspace, "gpu")
    smi = subprocess.check_output(["mx-smi"], text=True, timeout=8)
    version = re.search(r"MACA Version:\s*([0-9.]+)", smi)
    device = re.search(r"\|\s*0\s+(MetaX [\w-]+)\s*\|[^\n]*\n[^\n]+?/\s*(\d+)\s*MiB", smi)
    if not device or not version:
        raise RuntimeError("could not identify the measured MACA device")
    checks = {
        "known_audio_transcription": {"passed": EXPECTED_PHRASE in gpu["text"], "required_phrase": EXPECTED_PHRASE},
        "cpu_gpu_transcription_parity": {"passed": cpu["text"] == gpu["text"], "cpu": cpu["text"], "maca": gpu["text"]},
        "segment_timestamps": {"passed": bool(gpu["timestamps_ms"]) and cpu["timestamps_ms"] == gpu["timestamps_ms"],
                               "cpu_ms": cpu["timestamps_ms"], "maca_ms": gpu["timestamps_ms"]},
        "maca_encoder_gemm": {"passed": gpu["sgemm_calls"] > 0 and cpu["sgemm_calls"] == 0,
                             "gpu_sgemm_calls": gpu["sgemm_calls"], "cpu_sgemm_calls": cpu["sgemm_calls"]},
    }
    result = {"passed": all(check["passed"] for check in checks.values()),
              "patch_sha256": checksum(artifacts / "migration.patch"), "device": device[1],
              "visible_vram_bytes": int(device[2]) * 1024**2, "maca_version": version[1],
              "framework": "whisper.cpp-v1.7.6", "model_sha256": checksum(model), "audio_sha256": AUDIO_SHA, "checks": checks}
    (artifacts / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"device": result["device"], "checks": {key: check["passed"] for key, check in checks.items()}}), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
