#!/usr/bin/env bash
# Fetch the public per-instance leaderboard results this paper analyses.
# ~30 MB after sparse checkout; no authentication required.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf data/experiments && mkdir -p data
git clone --filter=blob:none --no-checkout --depth 1 \
  https://github.com/SWE-bench/experiments.git data/experiments
cd data/experiments
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone \
  '/evaluation/verified/*/results/results.json' \
  '/evaluation/verified/*/metadata.yaml' \
  '/evaluation/lite/*/results/results.json' \
  '/evaluation/multimodal/*/results/results.json' \
  '/evaluation/test/*/results/results.json'
git checkout
echo "done:"
for s in verified lite multimodal test; do
  printf "  %-12s %s submissions\n" "$s" "$(ls evaluation/$s 2>/dev/null | wc -l | tr -d ' ')"
done
