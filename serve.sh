#!/usr/bin/env bash
# Serve one model of the study in the foreground: serve.sh MODEL [PORT]
# Everything comes from study.json. VLLM_ENV is the folder of the environment built from requirements-server.txt.
set -euo pipefail
cd "$(dirname "$0")"
model=${1:?model name from study.json}; port=${2:-8000}; env=${VLLM_ENV:?folder of the server environment}
get() { "$env/bin/python" -c 'import json,sys; v=json.load(open("study.json"))
for k in sys.argv[1:]: v=v[k]
print(v)' "$@"; }
repo=$(get models "$model" repo); revision=$(get models "$model" revision)
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
template=$(mktemp -d)/chat_template.jinja
"$env/bin/python" chat_template.py "$repo" "$revision" "$(get server template_date)" "$template"
extra=(); [[ -f "$template" ]] && extra=(--chat-template "$template")
# --generation-config vllm: use the sampling settings of the request, not defaults from the model's repository.
exec "$env/bin/vllm" serve "$repo" --revision "$revision" --tokenizer-revision "$revision" --served-model-name "$model" \
  --host 127.0.0.1 --port "$port" --dtype "${SMOKE_DTYPE:-$(get server dtype)}" --max-model-len "$(get server max_model_len)" \
  --max-num-seqs "$(get server max_num_seqs)" --gpu-memory-utilization "$(get server gpu_memory_utilization)" \
  --generation-config vllm --seed 0 "${extra[@]}"
