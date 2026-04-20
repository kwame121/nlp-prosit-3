#!/bin/bash

# This script runs the entire evaluation of the fairseq wav2vec unsupervised pipeline
# with checkpointing to allow resuming from any step

set -e  # Exit on error
set -o pipefail  # Exit if any command in a pipe fails

# ==================== CONFIGURATION ====================
# Set these variables according to your environment and needs

source "$(dirname "$0")/utils.sh"

# MODEL_PATH: set in utils.sh, export before running, or pass a checkpoint path as first
# argument to run_eval.sh (absolute path or relative to project root DIR_PATH).


# ==================== HELPER FUNCTIONS ====================

# Create directories if they don't exist
#============================ model evaLuation =======================

transcription_gans_viterbi() {
   local subset="${1:?transcription_gans_viterbi: pass gen_subset (e.g. valid or test)}"
   local results_path="${2:-$GANS_OUTPUT_PHONES/$subset}"

   if [ -z "$MODEL_PATH" ]; then
        log "ERROR: MODEL_PATH is empty. Export MODEL_PATH to your checkpoint_best.pt or run: bash run_eval.sh path/to/checkpoint_best.pt"
        exit 1
   fi
   if [ ! -f "$MODEL_PATH" ]; then
        log "ERROR: MODEL_PATH is not a file: $MODEL_PATH"
        exit 1
   fi

   export HYDRA_FULL_ERROR=1
   export FAIRSEQ_ROOT=$FAIRSEQ_ROOT
   export KENLM_ROOT="$KENLM_ROOT"
   export PYTHONPATH=$FAIRSEQ_ROOT:$PYTHONPATH

   mkdir -p "$results_path"

   log "Viterbi decode subset=$subset -> $results_path (checkpoint=$MODEL_PATH)"

python "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/w2vu_generate.py" --config-dir "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/config/generate" \
 --config-name viterbi fairseq.common.user_dir="$FAIRSEQ_ROOT/examples/wav2vec/unsupervised" \
  fairseq.task.data="$CLUSTERING_DIR/precompute_pca512_cls128_mean_pooled" \
  fairseq.common_eval.path="$MODEL_PATH" \
  fairseq.dataset.gen_subset="$subset" \
  results_path="$results_path" \
  fairseq.task.text_data="$TEXT_OUTPUT/phones/" \
  fairseq.dataset.batch_size=1 \
  fairseq.dataset.num_workers=0 \
  fairseq.dataset.required_batch_size_multiple=1
}


