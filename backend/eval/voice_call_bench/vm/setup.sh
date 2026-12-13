#!/usr/bin/env bash
# One-time setup of the voice benchmark on the VM. Everything lives under /skit/voicebench (the 100 GB disk).
# Same package versions as the laptop's backend venv where the VM's Python allows; CPU-only PyTorch.
set -euo pipefail
ROOT=/skit/voicebench
cd "$ROOT"
echo "python: $(python3 --version)  cpus: $(nproc)  ram: $(free -g | awk '/Mem:/{print $2}') GB"

if [ ! -x venv/bin/python ]; then
  python3 -m venv venv 2>/dev/null || { apt-get install -y -qq python3-venv >/dev/null && python3 -m venv venv; }
fi
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q torch==2.15.0 torchaudio --index-url https://download.pytorch.org/whl/cpu \
  || venv/bin/pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -q "transformers==5.24.1" "funasr==1.4.29" "faster-whisper==1.2.1" "onnxruntime==1.32.0" \
  soundfile scipy numpy safetensors huggingface_hub rapidfuzz python-dotenv modelscope librosa
venv/bin/python - <<'EOF'
import importlib
for m in ("torch", "torchaudio", "transformers", "funasr", "faster_whisper", "onnxruntime", "rapidfuzz", "soundfile"):
    print(f"{m:<15} {importlib.import_module(m).__version__}")
EOF
mkdir -p audio words clips out hf
echo "setup done"
