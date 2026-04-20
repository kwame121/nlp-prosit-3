#!/bin/bash

# Wav2Vec Unsupervised Pipeline Runner
# This script runs the entire fairseq wav2vec unsupervised pipeline
# with checkpointing to allow resuming from any step

set -e  # Exit on error
set -o pipefail  # Exit if any command in a pipe fails

source "$(dirname "$0")/utils.sh"

# Positional overrides when sourced from run_wav2vec.sh: train, val, test (optional), unpaired_text (optional)
TRAIN_DATASETS="${1:-$LIBRISPEECH_TRAIN_AUDIO}"
VAL_DATASETS="${2:-$LIBRISPEECH_VAL_AUDIO}"
TEST_DATASETS="${3:-$LIBRISPEECH_TEST_AUDIO}"
UNLABELLED_TEXT="${4:-$UNLABELLED_TEXT_CONCAT}"

# Populate MANIFEST_EXTRA with --max-files / --max-hours for wav2vec_manifest.py ($1: train|val|test|nonsil_train|nonsil_val).
manifest_extra_args() {
    MANIFEST_EXTRA=()
    case "${1:-}" in
        train|nonsil_train)
            [ -n "${MANIFEST_MAX_TRAIN_FILES:-}" ] && MANIFEST_EXTRA+=(--max-files "${MANIFEST_MAX_TRAIN_FILES}")
            [ -n "${MANIFEST_MAX_TRAIN_HOURS:-}" ] && MANIFEST_EXTRA+=(--max-hours "${MANIFEST_MAX_TRAIN_HOURS}")
            ;;
        val|nonsil_val)
            [ -n "${MANIFEST_MAX_VAL_FILES:-}" ] && MANIFEST_EXTRA+=(--max-files "${MANIFEST_MAX_VAL_FILES}")
            [ -n "${MANIFEST_MAX_VAL_HOURS:-}" ] && MANIFEST_EXTRA+=(--max-hours "${MANIFEST_MAX_VAL_HOURS}")
            ;;
        test)
            [ -n "${MANIFEST_MAX_TEST_FILES:-}" ] && MANIFEST_EXTRA+=(--max-files "${MANIFEST_MAX_TEST_FILES}")
            [ -n "${MANIFEST_MAX_TEST_HOURS:-}" ] && MANIFEST_EXTRA+=(--max-hours "${MANIFEST_MAX_TEST_HOURS}")
            ;;
    esac
    return 0
}

# Bash clears PIPESTATUS before `local var=${PIPESTATUS[0]}` reads it; save PIPESTATUS[0] first (no `local` on that line).


# ==================== HELPER FUNCTIONS ====================


# updating code in SPEECHPROCS to return outputs that are compatible with code change in vads.py
fixing_sflux() {
    TARGET_FILE="$SPEECHPROCS"

    # Check if the file exists
    if [ -f "$TARGET_FILE" ]; then
        echo "Updating sflux() to return two values in $TARGET_FILE..."
        
        # Find and modify the return statement inside sflux()
        sed -i '/def sflux/,/return/ s/^ *return .*/    return s_flatness, n_frames/' "$TARGET_FILE"
        
        # Confirm the fix by printing the modified return statement
        echo "Updated return statement in sflux():"
        grep "return " "$TARGET_FILE"
        
        echo "Fix applied successfully!"
    else
        echo "Error: $TARGET_FILE not found!"
        exit 1
    fi
}


#update is done in add-self-loop-simple.cc to replace std::endl with "\n" since std::endl is not compatible with pykaldi installation for text preprocessing
replace_std_endl() {
    local input_file="$1"
    
    if [[ ! -f "$input_file" ]]; then
        echo "Error: File '$input_file' not found!"
        return 1
    fi

    # Use sed to replace std::endl with \n and save the output
    sed -i 's/std::endl/"\\n"/g' "$input_file"

    echo "Replacement done in '$input_file'"
}


# Update sample_pct in the file 'prepare_audio'-- the variable measures the amount of audio dataset
#to us in generating k-mean clusters 
update_sample_pct(){
# This regex matches '--sample-pct' followed by any whitespace and a number (integer or decimal)
# and replaces it with '--sample-pct' followed by the new value.
    sed -i.bak -E "s/(--sample-pct[[:space:]]+)[0-9]*\.?[0-9]+/\1${NEW_SAMPLE_PCT}/g" $PREPARE_AUDIO
    echo "Updated '--sample-pct' to ${NEW_SAMPLE_PCT} in 'prepare_audio'. Backup saved as 'prepare_audio.bak'."

}

# Update batch_size in the file 'prepare_audio'
update_batch_size()
{
    sed -i.bak -E "s/(--batch-size[[:space:]]+)[0-9]+/\1${NEW_BATCH_SIZE}/g" $PREPARE_AUDIO
    echo "Updated '--batch-size' to ${NEW_BATCH_SIZE} in 'prepare_audio'. Backup saved as 'prepare_audio.bak'."

}



# ==================== MAIN STEPS ====================

# Step 1: Create data manifests
# Step 1: Create data manifests - Modified Functions

create_manifests_train() {

    local step_name="create_manifests_train" 

    if is_completed "$step_name"; then
        log "Skipping train manifest creation (already completed)"
        return 0
    fi

    log "Creating TRAIN data manifest..."
    mark_in_progress "$step_name"

    log "Running wav2vec_manifest.py on train audio under $TRAIN_DATASETS (may take several minutes)..."
    manifest_extra_args train
    set +e
    python "$FAIRSEQ_ROOT/examples/wav2vec/wav2vec_manifest.py" \
        "$TRAIN_DATASETS" \
        --dest "$MANIFEST_DIR" \
        --ext flac \
        --seed "$MANIFEST_SEED" \
        --valid-percent 0 \
        "${MANIFEST_EXTRA[@]}" \
        2>&1 | tee -a "$LOG_DIR/wav2vec_manifest_train.log"
    _w2v_pipe0=${PIPESTATUS[0]}
    local train_manifest_ec
    train_manifest_ec=$_w2v_pipe0
    unset _w2v_pipe0
    set -e
    if [ "$train_manifest_ec" -ne 0 ]; then
        log "ERROR: TRAIN manifest creation failed (exit $train_manifest_ec); see $LOG_DIR/wav2vec_manifest_train.log"
        exit 1
    fi
    mark_completed "$step_name"
    log "TRAIN manifest creation completed successfully"
}

create_manifests_val() {

    local step_name="create_manifests_val" 

    if is_completed "$step_name"; then
        log "Skipping validation manifest creation (already completed)"
        return 0
    fi

    log "Creating VALIDATION data manifest..."
    mark_in_progress "$step_name"

    # Create a temporary directory for the validation manifest generation
    local TEMP_VAL_DIR
    TEMP_VAL_DIR=$(mktemp -d "$MANIFEST_DIR/val_manifest.XXXXXX")
    log "Using temporary directory for validation manifest: $TEMP_VAL_DIR"

    log "Running wav2vec_manifest.py on validation audio under $VAL_DATASETS (may take several minutes)..."
    manifest_extra_args val
    set +e
    python "$FAIRSEQ_ROOT/examples/wav2vec/wav2vec_manifest.py" \
        "$VAL_DATASETS" \
        --dest "$TEMP_VAL_DIR" \
        --ext flac \
        --seed "$MANIFEST_SEED" \
        --valid-percent 1.0 \
        "${MANIFEST_EXTRA[@]}" \
        2>&1 | tee -a "$LOG_DIR/wav2vec_manifest_val.log"
    _w2v_pipe0=${PIPESTATUS[0]}
    local python_exit_code
    python_exit_code=$_w2v_pipe0
    unset _w2v_pipe0
    set -e

    if [ "$python_exit_code" -ne 0 ]; then
        log "ERROR: VALIDATION manifest creation failed (exit $python_exit_code); see $LOG_DIR/wav2vec_manifest_val.log"
        rm -rf "$TEMP_VAL_DIR"
        exit 1
    fi
    if [ ! -f "$TEMP_VAL_DIR/valid.tsv" ]; then
        log "ERROR: Expected valid.tsv not found in temporary directory $TEMP_VAL_DIR"
        rm -rf "$TEMP_VAL_DIR"
        exit 1
    fi
    mv "$TEMP_VAL_DIR/valid.tsv" "$MANIFEST_DIR/valid.tsv"
    log "Moved validation manifest to $MANIFEST_DIR/valid.tsv"
    rm -rf "$TEMP_VAL_DIR"
    log "Cleaned up temporary directory $TEMP_VAL_DIR"
    mark_completed "$step_name"
    log "VALIDATION manifest creation completed successfully"
}

create_manifests_test() {

    local step_name="create_manifests_test"

    if [ -z "$TEST_DATASETS" ] || [ ! -d "$TEST_DATASETS" ]; then
        log "Skipping test manifest (TEST_DATASETS empty or not a directory: ${TEST_DATASETS:-unset})"
        return 0
    fi

    if is_completed "$step_name"; then
        log "Skipping test manifest creation (already completed)"
        return 0
    fi

    log "Creating Test data manifest..."
    mark_in_progress "$step_name"
    MANIFEST_TEST_DIR=$DATA_ROOT/manifest_test

    mkdir -p "$MANIFEST_TEST_DIR"
    mkdir -p "$MANIFEST_NONSIL_DIR"

    log "Running wav2vec_manifest.py on test audio (may take several minutes)..."
    manifest_extra_args test
    set +e
    python "$FAIRSEQ_ROOT/examples/wav2vec/wav2vec_manifest.py" \
        "$TEST_DATASETS" \
        --dest "$MANIFEST_TEST_DIR" \
        --ext flac \
        --seed "$MANIFEST_SEED" \
        --valid-percent 0 \
        "${MANIFEST_EXTRA[@]}" \
        2>&1 | tee -a "$LOG_DIR/wav2vec_manifest_test.log"
    _w2v_pipe0=${PIPESTATUS[0]}
    local test_manifest_ec
    test_manifest_ec=$_w2v_pipe0
    unset _w2v_pipe0
    set -e
    if [ "$test_manifest_ec" -ne 0 ]; then
        log "ERROR: TEST manifest creation failed (exit $test_manifest_ec); see $LOG_DIR/wav2vec_manifest_test.log"
        rm -rf "$MANIFEST_TEST_DIR"
        exit 1
    fi
    cp "$MANIFEST_TEST_DIR/train.tsv" "$MANIFEST_NONSIL_DIR/test.tsv" || {
        log "ERROR: cp test manifest to $MANIFEST_NONSIL_DIR/test.tsv failed (exit $?)"
        rm -rf "$MANIFEST_TEST_DIR"
        exit 1
    }
    rm -rf "$MANIFEST_TEST_DIR"
    mark_completed "$step_name"
    log "TEST manifest creation completed successfully"
}

# --- In your main function ---
# Step 2: create vads files out of the audios 
create_rVADfast() { 
    
    local step_name="create_rVADfast"
    # # fixing certain code errors in the rvads  
    fixing_sflux #this script changes the sflux function to return both ft and n_frames

    if is_completed "$step_name"; then
        log "Skipping audio silence removal (already completed)"
        return 0
    fi
    
    
    log "Running vads.py on train and validation manifests..."
    mark_in_progress "$step_name"
    python "$DIR_PATH/vads.py" -r $RVAD_ROOT < "$MANIFEST_DIR/train.tsv" > "$MANIFEST_DIR/train.vads" || {
        log "ERROR: vads.py failed on train.tsv (exit $?)"
        exit 1
    }
    python "$DIR_PATH/vads.py" -r $RVAD_ROOT < "$MANIFEST_DIR/valid.tsv" > "$MANIFEST_DIR/valid.vads" || {
        log "ERROR: vads.py failed on valid.tsv (exit $?)"
        exit 1
    }
    mark_completed "$step_name"
    log "silence removed successfully"
}

# Step 3: Remove silence from audios with vads files 
remove_silence() {

    local step_name="remove_silence"

   if is_completed "$step_name"; then
        log "Skipping audio silence removal1 (already completed)"
        return 0
    fi
    
    
    log "Running remove_silence.py on train and validation (writes FLAC under $NONSIL_AUDIO)..."
    mark_in_progress "$step_name"

    python "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/scripts/remove_silence.py" --tsv "$MANIFEST_DIR/train.tsv" --vads "$MANIFEST_DIR/train.vads" --out "$NONSIL_AUDIO/train" || {
        log "ERROR: remove_silence.py failed on train (exit $?)"
        exit 1
    }
    python "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/scripts/remove_silence.py" --tsv "$MANIFEST_DIR/valid.tsv" --vads "$MANIFEST_DIR/valid.vads" --out "$NONSIL_AUDIO/val" || {
        log "ERROR: remove_silence.py failed on val (exit $?)"
        exit 1
    }
    mark_completed "$step_name"
    log "silence1 removed successfully"

}

#Step 4: create new manifest files for train and validation set with no silence 
create_manifests_nonsil_train() {
    local step_name="create_manifests_nonsil_train"
    if is_completed "$step_name"; then
        log "Skipping nonsil manifest creation (already completed)"
        return 0
    fi
    
    log "Creating nonsil train manifest (scanning $NONSIL_AUDIO/train)..."
    mark_in_progress "$step_name"
    
    manifest_extra_args nonsil_train
    set +e
    python "$FAIRSEQ_ROOT/examples/wav2vec/wav2vec_manifest.py" \
        "$NONSIL_AUDIO/train" \
        --dest "$MANIFEST_NONSIL_DIR" \
        --ext flac \
        --seed "$MANIFEST_SEED" \
        --valid-percent 0 \
        "${MANIFEST_EXTRA[@]}" \
        2>&1 | tee -a "$LOG_DIR/wav2vec_manifest_nonsil_train.log"
    _w2v_pipe0=${PIPESTATUS[0]}
    local nonsil_train_ec
    nonsil_train_ec=$_w2v_pipe0
    unset _w2v_pipe0
    set -e
    if [ "$nonsil_train_ec" -ne 0 ]; then
        log "ERROR: nonsil train manifest failed (exit $nonsil_train_ec); see $LOG_DIR/wav2vec_manifest_nonsil_train.log"
        exit 1
    fi
    mark_completed "$step_name"
    log "nonsil Manifest creation completed successfully"
}

create_manifests_nonsil_val() {
    local step_name="create_manifests_nonsil_val"
    
    if is_completed "$step_name"; then
        log "Skipping nonsil validation manifest creation (already completed)"
        return 0
    fi
    
    log "Creating nonsil validation manifests..."
    mark_in_progress "$step_name"

    local TEMP_VAL_DIR
    TEMP_VAL_DIR=$(mktemp -d "$MANIFEST_NONSIL_DIR/val_manifest.XXXXXX")
    log "Using temporary directory for validation manifest: $TEMP_VAL_DIR"

    log "Running wav2vec_manifest.py on nonsil validation audio..."
    manifest_extra_args nonsil_val
    set +e
    python "$FAIRSEQ_ROOT/examples/wav2vec/wav2vec_manifest.py" \
        "$NONSIL_AUDIO/val" \
        --dest "$TEMP_VAL_DIR" \
        --ext flac \
        --seed "$MANIFEST_SEED" \
        --valid-percent 1.0 \
        "${MANIFEST_EXTRA[@]}" \
        2>&1 | tee -a "$LOG_DIR/wav2vec_manifest_nonsil_val.log"
    _w2v_pipe0=${PIPESTATUS[0]}
    local python_exit_code
    python_exit_code=$_w2v_pipe0
    unset _w2v_pipe0
    set -e

    if [ "$python_exit_code" -ne 0 ]; then
        log "ERROR: nonsil VALIDATION manifest failed (exit $python_exit_code); see $LOG_DIR/wav2vec_manifest_nonsil_val.log"
        rm -rf "$TEMP_VAL_DIR"
        exit 1
    fi
    if [ ! -f "$TEMP_VAL_DIR/valid.tsv" ]; then
        log "ERROR: Expected valid.tsv not found in temporary directory $TEMP_VAL_DIR"
        rm -rf "$TEMP_VAL_DIR"
        exit 1
    fi
    mkdir -p "$MANIFEST_NONSIL_DIR"
    mv "$TEMP_VAL_DIR/valid.tsv" "$MANIFEST_NONSIL_DIR/valid.tsv"
    log "Moved validation manifest to $MANIFEST_NONSIL_DIR/valid.tsv"
    rm -rf "$TEMP_VAL_DIR"
    mark_completed "$step_name"
    log "nonsil VALIDATION manifest creation completed successfully"
}

#Step 5: Prepare audio file
prepare_audio() {

   local step_name="prepare_audio"
   export FAIRSEQ_ROOT=$FAIRSEQ_ROOT
   # export KALDI_ROOT=$KALDI_ROOT
   # export KALDI_ROOT="$DIR_PATH/pykaldi/tools/kaldi"
   export KENLM_ROOT="$KENLM_ROOT"

   update_sample_pct #personal scripts added to change sample_pct variable in prepare_audio.sh
   update_batch_size #personal scripts added to change batch_size variable in prepare_audio.sh  


   export KENLM_ROOT="$KENLM_ROOT"


   if is_completed "$step_name"; then
        log "Skipping audio preparation (already completed)"
        return 0
    fi
    
    log "Running prepare_audio.sh (clustering / precompute; may take a long time)..."
    mark_in_progress "$step_name"

    set +e
    zsh "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/scripts/prepare_audio.sh" "$MANIFEST_NONSIL_DIR" $CLUSTERING_DIR $MODEL 512 14 \
        2>&1 | tee -a "$LOG_DIR/prepare_audio.log"
    _w2v_pipe0=${PIPESTATUS[0]}
    local prepare_audio_ec
    prepare_audio_ec=$_w2v_pipe0
    unset _w2v_pipe0
    set -e
    if [ "$prepare_audio_ec" -ne 0 ]; then
        log "ERROR: audio preparation failed (exit $prepare_audio_ec); see $LOG_DIR/prepare_audio.log"
        exit 1
    fi
    mark_completed "$step_name"
    log "audio preparation successfully"

}

#======================Text preparation =================================
# Default unpaired file: UNLABELLED_TEXT_CONCAT (concatenated LibriSpeech original-books UTF-8).
# Alternative: OpenSLR 11 LM text — pass as 4th arg to run_wav2vec.sh.

# prepare_text.sh only binarizes unpaired phones as train.{idx,bin}. The task checks valid.idx for
# the same pool; symlink valid → train unless a real held-out text split exists.
ensure_phone_valid_symlinks_for_task() {
    local d="$TEXT_OUTPUT/phones"
    if [ ! -f "$d/train.idx" ] || [ ! -f "$d/train.bin" ]; then
        return 0
    fi
    if [ ! -e "$d/valid.idx" ] || [ ! -e "$d/valid.bin" ]; then
        (cd "$d" && ln -sf train.idx valid.idx && ln -sf train.bin valid.bin)
        log "Linked valid.{idx,bin} → train.* in $d (unpaired text valid split for Fairseq)"
    fi
}

verify_text_phones_outputs() {
    local d="$TEXT_OUTPUT/phones"
    log "Text phones outputs under $d:"
    local f
    for f in dict.txt train.idx train.bin valid.idx valid.bin lm.phones.filtered.04.bin; do
        if [ -e "$d/$f" ]; then
            log "  OK: $f"
        else
            log "  MISSING: $f"
        fi
    done
}

# Latest modification time (epoch) among book text files under LIBRISPEECH_BOOKS_ROOT (GNU find).
_books_tree_newest_epoch() {
    local root="$1"
    find "$root" \( -path '*/ascii/*' -o -path '*/utf-8/*' \) -type f \( -name '*.txt' -o -name '*.txt.utf-8' \) -printf '%T@\n' 2>/dev/null | sort -n | tail -1
}

_unpaired_concat_needs_rebuild() {
    local out="$1"
    [ "${LIBRISPEECH_BOOKS_CONCAT_REBUILD:-}" = "1" ] && return 0
    [ ! -d "${LIBRISPEECH_BOOKS_ROOT:-}" ] && return 1
    local newest
    newest="$(_books_tree_newest_epoch "$LIBRISPEECH_BOOKS_ROOT")"
    [ -z "$newest" ] && return 1
    local oepoch
    oepoch=$(stat -c '%Y' "$out" 2>/dev/null) || return 1
    awk -v n="$newest" -v o="$oepoch" 'BEGIN { exit !(n > o) }'
}

_concat_book_files_to() {
    local find_dir="$1"
    local out="$2"
    local desc="${3:-}"
    mkdir -p "$(dirname "$out")"
    local tmp nfiles
    tmp="$(mktemp)"
    nfiles=$(find "$find_dir" -type f \( -name '*.txt' -o -name '*.txt.utf-8' \) -print0 | tr -cd '\0' | wc -c)
    if [ "${nfiles:-0}" -eq 0 ]; then
        log "ERROR: No book text files (*.txt / *.txt.utf-8) under $find_dir"
        rm -f "$tmp"
        exit 1
    fi
    find "$find_dir" -type f \( -name '*.txt' -o -name '*.txt.utf-8' \) -print0 \
        | LC_ALL=C sort -z \
        | xargs -0 cat > "$tmp"
    mv -f "$tmp" "$out"
    local sz
    sz=$(wc -c < "$out")
    log "Built unpaired text $out $desc: $nfiles files, $sz bytes"
    if [ ! -s "$out" ]; then
        log "ERROR: Concatenated unpaired text is empty: $out"
        exit 1
    fi
}

_concat_librispeech_books_root_to() {
    local root="$1"
    local out="$2"
    mkdir -p "$(dirname "$out")"
    local tmp nfiles
    tmp="$(mktemp)"
    nfiles=$(
        find "$root" \( -path '*/ascii/*' -o -path '*/utf-8/*' \) -type f \( -name '*.txt' -o -name '*.txt.utf-8' \) -print0 \
            | tr -cd '\0' | wc -c
    )
    if [ "${nfiles:-0}" -eq 0 ]; then
        log "ERROR: No book text files under $root in ascii/ or utf-8/ subtrees"
        rm -f "$tmp"
        exit 1
    fi
    log "Building unpaired text at $out from $root (ascii + utf-8, $nfiles files)"
    find "$root" \( -path '*/ascii/*' -o -path '*/utf-8/*' \) -type f \( -name '*.txt' -o -name '*.txt.utf-8' \) -print0 \
        | LC_ALL=C sort -z \
        | xargs -0 cat > "$tmp"
    mv -f "$tmp" "$out"
    local sz
    sz=$(wc -c < "$out")
    log "Concatenated LibriSpeech original-books into $out: $nfiles files, $sz bytes"
    if [ ! -s "$out" ]; then
        log "ERROR: Concatenated unpaired text is empty: $out"
        exit 1
    fi
}

ensure_unpaired_text() {
    local out="$UNLABELLED_TEXT"
    if [ "$out" != "$UNLABELLED_TEXT_CONCAT" ]; then
        if [ -f "$out" ] && [ -s "$out" ]; then
            log "Using unpaired text (explicit path): $out"
            return 0
        fi
        if [ -d "$LIBRISPEECH_BOOKS_ROOT" ]; then
            log "Building explicit unpaired text at $out from $LIBRISPEECH_BOOKS_ROOT"
            _concat_librispeech_books_root_to "$LIBRISPEECH_BOOKS_ROOT" "$out"
            return 0
        fi
        if [ -d "$LIBRISPEECH_BOOKS_UTF8" ]; then
            log "WARN: LIBRISPEECH_BOOKS_ROOT missing; building $out from utf-8-only legacy path"
            _concat_book_files_to "$LIBRISPEECH_BOOKS_UTF8" "$out" "(utf-8 subtree only)"
            return 0
        fi
        log "ERROR: Unpaired text missing ($out) and no book tree under $LIBRISPEECH_BOOKS_ROOT"
        exit 1
    fi
    if [ -f "$out" ] && [ -s "$out" ] && ! _unpaired_concat_needs_rebuild "$out"; then
        log "Using unpaired text: $out (set LIBRISPEECH_BOOKS_CONCAT_REBUILD=1 to force rebuild from books)"
        return 0
    fi
    if [ -d "$LIBRISPEECH_BOOKS_ROOT" ]; then
        _concat_librispeech_books_root_to "$LIBRISPEECH_BOOKS_ROOT" "$out"
        return 0
    fi
    if [ -d "$LIBRISPEECH_BOOKS_UTF8" ]; then
        log "WARN: LIBRISPEECH_BOOKS_ROOT not found ($LIBRISPEECH_BOOKS_ROOT); using utf-8-only legacy path (small subset)"
        _concat_book_files_to "$LIBRISPEECH_BOOKS_UTF8" "$out" "(utf-8 subtree only)"
        return 0
    fi
    log "ERROR: Missing unpaired text ($out) and book dirs ($LIBRISPEECH_BOOKS_ROOT). Set UNLABELLED_TEXT or add dataset/original-books."
    exit 1
}

prepare_text() {
   local step_name="prepare_text"
   export FAIRSEQ_ROOT=$FAIRSEQ_ROOT
   export KENLM_ROOT="$KENLM_ROOT"

   local phn_dict="$TEXT_OUTPUT/phones/dict.txt"
   local phn_lm="$TEXT_OUTPUT/phones/lm.phones.filtered.04.bin"
   if is_completed "$step_name" && [ -f "$phn_dict" ] && [ -f "$phn_lm" ]; then
        log "Skipping text preparation (already completed)"
        ensure_phone_valid_symlinks_for_task
        verify_text_phones_outputs
        return 0
    fi
   if is_completed "$step_name"; then
        log "WARN: Checkpoint said prepare_text was done but outputs missing (e.g. $phn_dict). Re-running prepare_text."
    fi

    ensure_unpaired_text

    log "Text preparation (phonemize + LM binaries)"
    mark_in_progress "$step_name"
    replace_std_endl $ADD_SELF_LOOP_SIMPLE  # this replaces the fixes error caused by the old script std::endl with \n
    if ! zsh "$FAIRSEQ_ROOT/examples/wav2vec/unsupervised/scripts/prepare_text.sh" $LANG $UNLABELLED_TEXT $TEXT_OUTPUT $MIN_PHONES $PHONEMIZER "$FASTTEXT_LIB_MODEL" 0.25; then
        log "ERROR: text preparation failed (prepare_text.sh exit non-zero)"
        exit 1
    fi
    if [ ! -f "$phn_dict" ]; then
        log "ERROR: prepare_text.sh exited 0 but phone dictionary missing: $phn_dict"
        exit 1
    fi
    if [ ! -f "$phn_lm" ]; then
        log "ERROR: prepare_text.sh exited 0 but KenLM binary missing: $phn_lm"
        exit 1
    fi
    ensure_phone_valid_symlinks_for_task
    verify_text_phones_outputs
    mark_completed "$step_name"
    log "text preparation successfully"

}
