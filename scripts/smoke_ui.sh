#!/usr/bin/env bash
set -u
B=http://127.0.0.1:8920
docker rm -f ui_test >/dev/null 2>&1
docker run -d --rm --name ui_test -p 8920:8000 --gpus device=2 \
  -v /home/eli/models/.artifacts/huggingface/ebb8e91d7e9b0e8da4bda023959000f70685cbf10d95d300af54cab8cd477a19/snapshot:/models/qwen3-asr-1.7b:ro \
  -v /home/eli/meeting-asr-service/cache:/cache \
  -v /home/eli/meeting-asr-service/data:/data \
  meeting-asr-service:v1.0 >/dev/null
sleep 20

echo "=== pages ==="
curl -s -o /dev/null -w "GET /     -> %{http_code}\n" "$B/"
curl -s -o /dev/null -w "GET /ui/  -> %{http_code}\n" "$B/ui/"
printf 'health: '; curl -s "$B/v1/health"; echo

echo "=== upload 3-min slice ==="
ffmpeg -y -v error -i /home/eli/meeting-test/meeting_16k.wav -t 180 -ar 16000 -ac 1 /tmp/clip.wav
JOB=$(curl -s -X POST "$B/v1/web/transcribe" -F "file=@/tmp/clip.wav" -F "max_speakers=6" \
      | python3 -c 'import json,sys;print(json.load(sys.stdin)["job_id"])')
echo "job: $JOB"

for i in $(seq 1 45); do
  curl -s "$B/v1/jobs/$JOB?include_result=false" > /tmp/j.json
  python3 -c '
import json
d=json.load(open("/tmp/j.json"))
print("  %-8s %-40s %ss" % (d["status"], d["stage"], d["elapsed_sec"]))
'
  ST=$(python3 -c 'import json;print(json.load(open("/tmp/j.json"))["status"])')
  [ "$ST" = "done" ] && break
  [ "$ST" = "error" ] && break
  sleep 5
done

curl -s "$B/v1/jobs/$JOB" > /tmp/job.json
python3 - <<'PY'
import json
d = json.load(open("/tmp/job.json"))
r = d.get("result") or {}
print("speakers:", r.get("num_speakers"), "turns:", len(r.get("turns") or []))
print("lexicon :", r.get("lexicon_changes"))
print("cleanup :", r.get("cleanup_stats"))
t = (r.get("turns") or [])[:2]
for x in t:
    print("  [%.1fs] %s: %s" % (x["start"], x["speaker_label"], x["text"][:48]))
PY
