#!/bin/bash

# Source the function definitions

source "$(dirname "$0")/eval_functions.sh"

# Optional first argument: checkpoint (.pt). Absolute path, or relative to project root (DIR_PATH).
if [ -n "${1:-}" ]; then
  if [[ "$1" == /* ]]; then
    export MODEL_PATH="$1"
  else
    export MODEL_PATH="$DIR_PATH/$1"
  fi
fi

create_dirs
activate_venv

# Trained checkpoints from train_gans (Hydra multirun) are often under multirun/.../checkpoint_best.pt
# (see utils.sh MODEL_PATH). Decode valid and test separately for downstream HMM / scoring.

transcription_gans_viterbi valid
transcription_gans_viterbi test
