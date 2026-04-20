#!/bin/bash
# Wav2Vec-U preprocessing: manifests, VAD, no-silence audio, prepare_audio, prepare_text.
#
# Optional positional args (override utils.sh LibriSpeech defaults):
#   $1 train audio root   (default: dataset/train-clean-100/LibriSpeech/train-clean-100)
#   $2 val audio root     (default: dataset/dev-clean/LibriSpeech/dev-clean)
#   $3 test audio root    (optional; default: skip test if unset)
#   $4 unpaired text file (default: build/use data/librispeech_books_concat.txt from original-books)
#
#Limit LibriSpeech size (optional, see utils.sh):
  export MANIFEST_MAX_TRAIN_FILES=3000 MANIFEST_MAX_VAL_FILES=500
  export MANIFEST_MAX_TRAIN_HOURS=2.5
  export MANIFEST_SEED=42

source "$(dirname "$0")/wav2vec_functions.sh"

create_dirs
clear_stale_checkpoint_in_progress

if [ ! -d "$TRAIN_DATASETS" ]; then
    log "ERROR: Train audio directory not found: $TRAIN_DATASETS"
    exit 1
fi
if [ ! -d "$VAL_DATASETS" ]; then
    log "ERROR: Validation audio directory not found: $VAL_DATASETS"
    exit 1
fi

activate_venv
setup_path

log "Starting wav2vec unsupervised pipeline for $DATASET_NAME"
log "Train root: $TRAIN_DATASETS"
log "Val root: $VAL_DATASETS"
log "Test root: ${TEST_DATASETS:-skipped}"
log "Unpaired text: $UNLABELLED_TEXT"

create_manifests_train
create_manifests_val
create_manifests_test

create_rVADfast
remove_silence
create_manifests_nonsil_train
create_manifests_nonsil_val

prepare_audio
prepare_text

log "Pipeline completed successfully!"
