#!/bin/bash
# Run from the dedicated GPU workspace, once per release. Never launch a second active detection array.
set -euo pipefail
umask 077
exec 9>submit.lock
flock -n 9
test -f revision.txt && test -s release/tools/h2/run.sh
common=(--parsable --export=NONE --job-name=batch --account=pi_zkang --cpus-per-task=4 --mem=20G)
submit() {
  local record="$1"
  shift
  if [[ ! -f "$record.id" ]]; then
    sbatch "${common[@]}" "$@" > "$record.tmp"
    grep -Eq '^[0-9]+$' "$record.tmp"
    mv "$record.tmp" "$record.id"
  fi
  cat "$record.id"
}
requires=''
for entry in "probe:gate.json" "meta:meta/ready.json" "data:../../data/download.done"; do
  job=${entry%%:*}
  if [[ ! -f "${entry#*:}" ]]; then
    dep=$(cat "$job.id")
    state=$(sacct -X -n -j "$dep" -o State -P | head -1)
    case "$state" in
      RUNNING|PENDING|COMPLETING|CONFIGURING) requires="$requires:$dep" ;;
      COMPLETED) test -f "${entry#*:}" ;;
      *) echo "Invalid dependency $job $dep $state" >&2; exit 1 ;;
    esac
  fi
done
deps=()
if [[ -n "$requires" ]]; then deps=("--dependency=afterok$requires"); fi
gpu=$(submit detect --time=12:00:00 --array=0-84%2 --gres=gpu:1 \
  '--constraint=GTX1080Ti|RTX2080Ti|V100|A100|A6000|L40S|H100|H200' \
  --output=logs/detect-%A-%a.log "${deps[@]}" release/tools/h2/run.sh detect)
echo "CUDA array $gpu"
cpu=$(submit post --time=24:00:00 --array=0-84%10 --dependency="aftercorr:$gpu" \
  --output=logs/post-%A-%a.log release/tools/h2/run.sh post)
echo "CPU consumers $cpu"
check=$(submit verify --time=02:00:00 --dependency="afterok:$cpu" --output=logs/verify-%j.log release/tools/h2/run.sh verify)
echo "Verify $check"
