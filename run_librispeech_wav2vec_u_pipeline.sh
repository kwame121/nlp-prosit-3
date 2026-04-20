#!/bin/bash
# Chain LibriSpeech preprocessing (run_wav2vec.sh), GAN training (run_gans.sh), and
# optional decoding (run_eval.sh) if MODEL_PATH is set.
#
# Same optional args as run_wav2vec.sh (train, val, test roots, unpaired text file).
# After train_gans, set MODEL_PATH to your Hydra checkpoint, e.g.:
#   export MODEL_PATH=/path/to/multirun/.../checkpoint_best.pt
# Then run: bash run_eval.sh "$MODEL_PATH"

set -e
set -o pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

bash "$ROOT/run_wav2vec.sh" "$@"
bash "$ROOT/run_gans.sh"

if [ -n "${MODEL_PATH:-}" ] && [ -f "$MODEL_PATH" ]; then
    bash "$ROOT/run_eval.sh"
else
    echo "GAN training finished. Decode with Viterbi after setting MODEL_PATH, e.g.:"
    echo "  export MODEL_PATH=/path/to/checkpoint_best.pt"
    echo "  bash $ROOT/run_eval.sh \"\$MODEL_PATH\""
fi
