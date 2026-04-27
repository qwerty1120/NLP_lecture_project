#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="/data/hai_lim/Koach"
SCRIPT_PATH="$BASE_DIR/koach.py"
PROMPT_DIR="$BASE_DIR/prompt/component"

PROVIDER="anthropic"
MODEL="claude-sonnet-4-5-20250929"

if [[ ! -f "$SCRIPT_PATH" ]]; then
  echo "Error: koach.py not found at $SCRIPT_PATH"
  exit 1
fi

if [[ ! -d "$PROMPT_DIR" ]]; then
  echo "Error: prompt directory not found at $PROMPT_DIR"
  exit 1
fi

shopt -s nullglob
PROMPT_FILES=("$PROMPT_DIR"/*.txt)

if [[ ${#PROMPT_FILES[@]} -eq 0 ]]; then
  echo "Error: no .txt files found in $PROMPT_DIR"
  exit 1
fi

echo "Found ${#PROMPT_FILES[@]} prompt files."
echo

for prompt_file in "${PROMPT_FILES[@]}"; do
  rel_path="${prompt_file#$BASE_DIR/prompt/}"
  echo "========================================"
  echo "Running: $rel_path"
  python "$SCRIPT_PATH" \
    --provider "$PROVIDER" \
    --model "$MODEL" \
    --prompt_path "$rel_path"
  echo
done

echo "All component prompts completed."