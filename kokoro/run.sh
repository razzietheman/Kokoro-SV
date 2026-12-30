#!/usr/bin/env bash
set -euo pipefail

OPTIONS_FILE="/data/options.json"

opt_str() {
  key="$1"
  default="$2"
  if [ -f "$OPTIONS_FILE" ]; then
    jq -r --arg k "$key" --arg d "$default" \
      'if has($k) and .[$k] != null then (.[$k]|tostring) else $d end' \
      "$OPTIONS_FILE" 2>/dev/null || echo "$default"
  else
    echo "$default"
  fi
}

export HF_HOME=/data/hf-cache
export TORCH_HOME=/data/torch-cache
export PYTHONUNBUFFERED=1
export WYOMING_PORT=10200
export UI_PORT=8099
export KOKORO_SV_VOICES="$(opt_str voices_repo 'Joakim/kokoro-sv-voices')"
export KOKORO_LOG_LEVEL="$(opt_str log_level 'info')"

mkdir -p "$HF_HOME" "$TORCH_HOME" /data

echo "[kokoro-addon] Startar Kokoro SV TTS"
echo "[kokoro-addon] Röstrepo: $KOKORO_SV_VOICES"
echo "[kokoro-addon] Cache: $HF_HOME"
echo "[kokoro-addon] Wyoming: tcp://0.0.0.0:$WYOMING_PORT"
echo "[kokoro-addon] Webbpanel: http://0.0.0.0:$UI_PORT"

exec python3 /app/kokoro_tts.py
