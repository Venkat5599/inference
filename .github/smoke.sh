#!/usr/bin/env bash
# Checks a running server over HTTP. Usage: SPECDEC_API_KEY=... smoke.sh http://127.0.0.1:8000
set -euo pipefail
url=$1

for _ in $(seq 120); do
  curl -fsS "$url/readyz" >/dev/null 2>&1 && break
  sleep 2
done
curl -fsS "$url/readyz" >/dev/null

chat() {
  curl -fsS "$url/v1/chat/completions" -H "Authorization: Bearer $SPECDEC_API_KEY" \
    -H "Content-Type: application/json" -d "$1"
}
body() {
  echo "{\"messages\": [{\"role\": \"user\", \"content\": \"Copy this text exactly: The cat sat on the mat. The cat sat on the mat. The cat sat on the mat.\"}],
    \"max_tokens\": 48, \"temperature\": 0, \"speculation\": \"$1\", \"stream\": $2}"
}
text() { python -c "import json, sys; print(json.load(sys.stdin)['choices'][0]['message']['content'])"; }

status=$(curl -s -o /dev/null -w '%{http_code}' "$url/v1/models")
[ "$status" = 401 ] || { echo "expected 401 without a key, got $status"; exit 1; }

plain=$(chat "$(body none false)" | text)
copied=$(chat "$(body copy false)" | text)
[ -n "$plain" ] || { echo "empty reply"; exit 1; }
[ "$plain" = "$copied" ] || { echo "speculation changed the output: '$plain' / '$copied'"; exit 1; }

stream=$(chat "$(body copy true)")
grep -q '^data: \[DONE\]' <<<"$stream" || { echo "the stream did not finish"; exit 1; }
metrics=$(curl -fsS "$url/metrics")
grep -q '^specdec_accepted_tokens_total{mode="copy"} [1-9]' <<<"$metrics" \
  || { echo "no drafted token was accepted"; exit 1; }
echo "ok: $plain"
