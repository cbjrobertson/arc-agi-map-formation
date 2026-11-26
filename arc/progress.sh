#!/bin/bash
# Print latest "step N, level L" seen per game transcript of a run dir.
for f in "$1"/transcripts/*.txt; do
  last=$(grep -oE "Current state: step [0-9]+, level [0-9]+" "$f" | tail -1)
  echo "$(basename "$f" .txt): ${last:-no state yet}"
done
