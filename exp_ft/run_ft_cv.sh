#!/usr/bin/env bash
# The whole fine-tuning arm, stage by stage (see README.md).
#
#   bash exp_ft/run_ft_cv.sh check                 # folders, venv, GPU, data; no GPU work
#   bash exp_ft/run_ft_cv.sh dry                   # 20 training iterations: speed and GPU memory
#   nohup bash exp_ft/run_ft_cv.sh all > $ME/voxtell_ft.out 2>&1 &
#
# Stages (each can be run alone, in this order; finished work is skipped on a rerun):
#   splits prepare lr train seeds curve eval-tum eval-ext eval-pelvis benchmark analyse  ("all" = every stage)
#   analyse-dedup: the analysis without scans that are in a cohort twice, into new folders
#   sens: sensitivity analysis with the clinicians' preferred terms (exp_ft/ft_sensitivity.py); sens-compare: its tables
#
# TUM pelvis (forgetting check on other anatomy), once the 5 main folds are trained, also next to a running 'all':
#   EVAL_GPUS=4,5,6 nohup bash exp_ft/run_ft_cv.sh eval-pelvis > $ME/voxtell_ft_pelvis.out 2>&1 &
# waits until the 5 main folds are trained (checks every WAIT_EVERY s, gives up after WAIT_MAX_H h), then runs
# zero-shot + the 5 fold adapters on all pelvis patients, the jobs spread over EVAL_GPUS (zero-shot first, it also
# embeds the new prompts once); OARs, prompts and the slices-only scoring come from prompts/pelvis. Ends with
# the benchmark check and the pelvis analysis in $ROOT/analysis_pelvis (report_tum_pelvis.md, tables, figures).
# Settings: environment variables below.
set -u

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ME=${ME:?set ME to a work folder (data, results, caches)}
TUM=${TUM:-$ME/voxtell_tum_hn}                     # benchmark work folder of the TUM H&N cohort
TUM_DATA=${TUM_DATA:-$TUM/data}                    # HaN-Seg layout (converted from DICOM-RT; not included)
HANSEG=${HANSEG:-$ME/voxtell_hanseg}               # benchmark work folder of HaN-Seg
HANSEG_DATA=${HANSEG_DATA:-$ME/HaN-Seg/set_1}
RADCURE_DATA=${RADCURE_DATA:-}                     # optional, HaN-Seg layout, same OAR keys
PELVIS=${PELVIS:-$ME/voxtell_pelvis_tum}           # benchmark work folder of the TUM pelvis cohort
PELVIS_DATA=${PELVIS_DATA:-$PELVIS/data}            # TUM pelvis in the HaN-Seg layout
PELVIS_PROMPTS=${PELVIS_PROMPTS:-$REPO/prompts/pelvis}
# OARs = the keys of the pelvic prompt set; scored only on their GT slices = structures_crop_z.txt (as the benchmark)
PELVIS_STRUCTURES=${PELVIS_STRUCTURES:-$(python3 -c "import json,sys;print(','.join(json.load(open(sys.argv[1]))['prompts']))" "$PELVIS_PROMPTS/en_n2.json" 2>/dev/null)}
PELVIS_CROPZ=${PELVIS_CROPZ:-$(tr ',' ' ' < "$PELVIS_PROMPTS/structures_crop_z.txt" 2>/dev/null)}
PELVIS_SCOPE=${PELVIS_SCOPE:-$PELVIS/results/scope_pooled.txt}   # patient scope of the pooled pelvic analyses
EVAL_GPUS=${EVAL_GPUS:-}                           # eval-ext, eval-pelvis: one worker per entry (default: GPU)
EVAL_SHARDS=${EVAL_SHARDS:-1}                      # eval-ext, eval-pelvis: chunks per adapter (more = better balance)
WAIT_EVERY=${WAIT_EVERY:-900}                      # eval-pelvis: seconds between checks while training runs
WAIT_MAX_H=${WAIT_MAX_H:-96}                       # eval-pelvis: give up after this many hours of waiting
PELVIS_SITES=${PELVIS_SITES:-"prostate primary=PROSTATE_PRIMARY;prostate bed=PROSTATE_BED;anal=ANAL;rectal=RECTAL;endometrium=ENDOMETRIUM;cervix=CERVIX"}   # group name=label in case_groups.csv
ROOT=${ROOT:-$ME/voxtell_ft}                       # results of the fine-tuning arm
VENV=${VENV:-$ME/voxtell_env}
GPU=${GPU:-0}
WORKERS=${WORKERS:-4}
BATCH=${BATCH:-2}                                  # BATCH=1 ACCUM=2 on GPUs with < 24 GB
ACCUM=${ACCUM:-1}
SEEDS_EXTRA=${SEEDS_EXTRA:-"1 2"}                  # extra seeds on fold 0
CURVE_K=${CURVE_K:-"25 50 100"}                    # learning curve (fold 0); "" to skip
SETS=${SETS:-EN_C2,EN_C3,DE_C2,DE_C3,ES_C2,ES_C3,FA_C2,FA_C3,TG263}
export HF_HOME=${HF_HOME:-$ME/hf_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TMPDIR=${VOXTELL_TMP:-$ME/tmp}
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$TMPDIR" "$ROOT"

say() { echo "[$(date '+%F %T')] $*"; }
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
cd "$REPO" || exit 1
PY=${FT_PY:-"python3 -u exp_ft/exp_ft.py"}          # FT_PY: tests only
TRAIN_ARGS="--workers $WORKERS --batch-size $BATCH --accumulate $ACCUM"
# the benchmark's prompt vectors, so zero-shot here uses exactly the same embeddings
CACHES=$(ls "$TUM"/results/exp_n2_*/text_embeddings.json "$HANSEG"/results/exp_n2_*/text_embeddings.json \
          "$PELVIS"/results/exp_n2_*/text_embeddings.json 2>/dev/null | tr '\n' ' ')
EMB="--embedding-cache $CACHES"
MAIN_RUNS() { local lr; lr=$(python3 -c "import json;print('%g'%json.load(open('$ROOT/lr_choice.json'))['lr'])");
              echo "fold0_seed0_lr$lr,fold1_seed0_lr$lr,fold2_seed0_lr$lr,fold3_seed0_lr$lr,fold4_seed0_lr$lr"; }

pelvis_analysis_args() {   # -> array PA: patient scope and tumour sites of the pelvic cohort, when available
    PA=()
    [ -f "$PELVIS_SCOPE" ] && PA+=(--exclude-pairs "tum_pelvis=@$PELVIS_SCOPE")
    [ -f "$PELVIS_DATA/_prep/case_groups.csv" ] && \
        PA+=(--groups "tum_pelvis=@$PELVIS_DATA/_prep/case_groups.csv" --group-rules "$PELVIS_SITES")
    return 0
}

par_eval() {   # par_eval TAG COHORT ARGS...: zero-shot + the 5 main folds on ${EVAL_GPUS:-$GPU}; logs $ROOT/logs/TAG_*.log
    # Each adapter's cases are split into EVAL_SHARDS chunks (--shard i/n); one worker per entry of EVAL_GPUS takes
    # the next free chunk from a shared queue until none is left (list a GPU twice for two workers on it).
    # Zero-shot (one process) starts first and alone until its first case is logged (new prompts are embedded once).
    local tag=$1 co=$2; shift 2
    local runs G jobs_ pids i r k q nsh=${EVAL_SHARDS:-1}
    runs=$(MAIN_RUNS)
    IFS=',' read -ra G <<< "${EVAL_GPUS:-$GPU}"
    jobs_=()
    for k in $(seq 0 $(( nsh - 1 ))); do for r in ${runs//,/ }; do jobs_+=("$r@$k"); done; done
    mkdir -p "$ROOT/logs"
    say "$co: zero-shot + 5 adapters x $nsh chunk(s) = $(( ${#jobs_[@]} + 1 )) jobs, workers on GPUs ${EVAL_GPUS:-$GPU}; logs $ROOT/logs/${tag}_*.log"
    CUDA_VISIBLE_DEVICES=${G[0]} $PY eval --root "$ROOT" --cohort "$co" "$@" --models zs $EMB \
        > "$ROOT/logs/${tag}_zs.log" 2>&1 &
    pids=($!)
    for _ in $(seq 360); do
        grep -q "contours, mean Dice\|done earlier\|Error\|ERROR" "$ROOT/logs/${tag}_zs.log" 2>/dev/null && break
        kill -0 "${pids[0]}" 2>/dev/null || break; sleep 10
    done
    q=$(mktemp -d "$ROOT/logs/.queue_${tag}_XXXXXX")
    for i in "${!G[@]}"; do
        ( for j in "${jobs_[@]}"; do
              mkdir "$q/$j" 2>/dev/null || continue                    # taken by another worker
              r=${j%@*}; k=${j##*@}
              if [ "$nsh" -gt 1 ]; then sh=(--shard "$k/$nsh"); log="$ROOT/logs/${tag}_${r}_chunk$((k + 1))of$nsh.log"
              else sh=(); log="$ROOT/logs/${tag}_$r.log"; fi
              say "GPU ${G[$i]}: $r${sh[1]:+ chunk $((k + 1))/$nsh}"
              CUDA_VISIBLE_DEVICES=${G[$i]} $PY eval --root "$ROOT" --cohort "$co" "$@" --models ft --run "$r" \
                  ${sh[@]+"${sh[@]}"} $EMB > "$log" 2>&1
          done ) &
        pids+=($!)
    done
    wait "${pids[@]}"
    rm -rf "$q"
    for f in "$ROOT/logs/${tag}"_*.log; do
        echo "  $(basename "$f"): $(grep -c 'contours, mean Dice' "$f") patients, $(grep -c 'errors, will be redone' "$f") with errors"
    done
}

wait_pelvis_eval() {   # a pelvis evaluation still running (e.g. a separate eval-pelvis): wait, so the analysis is complete
    while pgrep -f "exp_ft.py eval .*--cohort tum_pelvis" > /dev/null; do
        say "a pelvis evaluation is still running: waiting (next check in ${WAIT_POLL:-300} s)"; sleep "${WAIT_POLL:-300}"
    done
}

stage() {
    case "$1" in
    check)
        say "repo $REPO, results $ROOT"
        for d in "$TUM_DATA" "$HANSEG_DATA" "$VENV" "$HF_HOME" ${RADCURE_DATA:+"$RADCURE_DATA"} ${PELVIS_DATA:+"$PELVIS_DATA"}; do
            [ -e "$d" ] && echo "  ok       $d" || echo "  MISSING  $d"
        done
        echo "  benchmark embedding caches: $(echo $CACHES | wc -w)"
        python3 -c "import voxtell, torch; print('  voxtell', voxtell.__file__.split('/site-packages')[0][-40:], \
'| torch', torch.__version__, '| GPUs', torch.cuda.device_count(), \
'| bf16', torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  GPU /'
        python3 -m pytest -q exp_ft/tests/test_units.py 2>&1 | tail -1 | sed 's/^/  unit tests: /'
        ;;
    splits)  $PY splits --root "$ROOT" --data "$TUM_DATA" ;;
    prepare) $PY prepare --root "$ROOT" --embed --sets "$SETS" $EMB ;;
    dry)     $PY train --root "$ROOT" --fold 0 --lr 5e-4 $TRAIN_ARGS --dry-run 20 $EMB ;;
    lr)      [ -f "$ROOT/lr_choice.json" ] && { say "LR already chosen: $(cat "$ROOT/lr_choice.json" | head -2 | tail -1)"; return; }
             $PY lr-sanity --root "$ROOT" --fold 0 $TRAIN_ARGS $EMB ;;
    train)   for k in 0 1 2 3 4; do $PY train --root "$ROOT" --fold $k --lr auto $TRAIN_ARGS $EMB; done ;;
    seeds)   [ -n "$SEEDS_EXTRA" ] && $PY train --root "$ROOT" --fold 0 --lr auto --seeds $SEEDS_EXTRA $TRAIN_ARGS $EMB ;;
    curve)   for K in $CURVE_K; do $PY train --root "$ROOT" --fold 0 --lr auto --n-train "$K" $TRAIN_ARGS $EMB; done ;;
    eval-tum)
        lr=$(python3 -c "import json;print('%g'%json.load(open('$ROOT/lr_choice.json'))['lr'])")
        for r in $(ls "$ROOT/runs" | grep "_lr${lr}\(_\|$\)"); do    # runs at the chosen LR only
            [ -f "$ROOT/runs/$r/adapter_best.pt" ] || continue
            $PY eval --root "$ROOT" --cohort tum --run "$r" --sets "$SETS" $EMB
        done ;;
    eval-ext)                                       # TUM pelvis: stage eval-pelvis
        par_eval hanseg hanseg --data "$HANSEG_DATA" --cases all --sets "$SETS"
        [ -n "$RADCURE_DATA" ] && par_eval radcure radcure --data "$RADCURE_DATA" --cases all --sets "$SETS"
        true ;;
    eval-pelvis)
        [ -d "$PELVIS_DATA" ] || { say "no pelvis data ($PELVIS_DATA)"; return 1; }
        # wait until the LR is chosen and the 5 main folds have finished (adapter_final.pt is written when a run
        # ends; adapter_best.pt exists already during training)
        t_wait=$(date +%s)
        while :; do
            missing=""
            if [ ! -f "$ROOT/lr_choice.json" ]; then missing="lr_choice.json"
            else runs=$(MAIN_RUNS); for r in ${runs//,/ }; do
                     [ -f "$ROOT/runs/$r/adapter_final.pt" ] || missing="$missing $r"; done; fi
            [ -z "$missing" ] && break
            if [ $(( $(date +%s) - t_wait )) -ge $(( WAIT_MAX_H * 3600 )) ]; then
                say "gave up after ${WAIT_MAX_H} h: still not finished:$missing"; return 1; fi
            say "waiting for training to finish:$missing (next check in $(( WAIT_EVERY / 60 )) min)"
            sleep "$WAIT_EVERY"
        done
        say "the 5 main folds are trained: $runs"
        say "pelvis OARs $PELVIS_STRUCTURES; GT-slices only: ${PELVIS_CROPZ:-none}"
        par_eval pelvis tum_pelvis --data "$PELVIS_DATA" --cases all --sets "$SETS" --structures "$PELVIS_STRUCTURES" \
            --prompt-dir "$PELVIS_PROMPTS" ${PELVIS_CROPZ:+--crop-z $PELVIS_CROPZ}
        [ -d "$PELVIS/results" ] && $PY compare-benchmark --root "$ROOT" --cohort tum_pelvis --bench "$PELVIS/results"
        say "pelvis analysis -> $ROOT/analysis_pelvis"
        pelvis_analysis_args
        $PY analyse --root "$ROOT" --cohorts tum_pelvis --out "$ROOT/analysis_pelvis" ${PA[@]+"${PA[@]}"} \
            && say "report: $ROOT/analysis_pelvis/report_tum_pelvis.md"
        true ;;
    analyse-dedup)                                  # the analysis without scans that are in a cohort twice (not in "all")
        # DUP_HN=<duplicates_hn.csv> DUP_PELVIS=<duplicates_pelvis.csv> bash exp_ft/run_ft_cv.sh analyse-dedup
        # (tables of duplicate scans). Head and neck: both cases of a pair are left out, because each was scored
        # with an adapter that had the other in training. Pelvis: one case per pair. New folders, nothing overwritten.
        : "${DUP_HN:?set DUP_HN to duplicates_hn.csv}" "${DUP_PELVIS:?set DUP_PELVIS to duplicates_pelvis.csv}"
        DD=${DEDUP_OUT:-$ROOT/analysis_dedup}; DDP=${DEDUP_OUT_PELVIS:-$ROOT/analysis_pelvis_dedup}
        XC=(--exclude-cases "tum=@$DUP_HN:${DUP_HN_MODE:-all}" "tum_pelvis=@$DUP_PELVIS:surplus")
        $PY compare-benchmark --root "$ROOT" --cohort tum --bench "$TUM/results" --out "$DD" "${XC[@]}"
        [ -d "$HANSEG/results" ] && $PY compare-benchmark --root "$ROOT" --cohort hanseg --bench "$HANSEG/results" --out "$DD"
        [ -d "$PELVIS/results" ] && $PY compare-benchmark --root "$ROOT" --cohort tum_pelvis --bench "$PELVIS/results" \
            --out "$DD" "${XC[@]}"
        pelvis_analysis_args
        $PY analyse --root "$ROOT" --out "$DD" ${PA[@]+"${PA[@]}"} "${XC[@]}" || return 1
        mkdir -p "$DDP"; cp "$DD/benchmark_check_tum_pelvis.csv" "$DDP/" 2>/dev/null
        $PY analyse --root "$ROOT" --cohorts tum_pelvis --out "$DDP" ${PA[@]+"${PA[@]}"} "${XC[@]}" || return 1
        say "analysis without duplicate scans: $DD and $DDP" ;;
    sens)                                           # sensitivity analysis: clinician-preferred terms (not in "all")
        # ALT_CSV=<table of alternatives> [SENS=<folder>] bash exp_ft/run_ft_cv.sh sens
        # Nothing under $ROOT is written: every variant gets a results root of its own (exp_ft/ft_sensitivity.py).
        SENS=${SENS:-$ME/voxtell_ft_sens}; : "${ALT_CSV:?set ALT_CSV to the table of alternatives}"
        PRIMARY=$ROOT
        python3 exp_ft/ft_sensitivity.py build --csv "$ALT_CSV" --root "$PRIMARY" --out "$SENS" || return 1
        for v in preferred latin; do
            [ -d "$SENS/$v/root" ] || continue
            ROOT=$SENS/$v/root                      # par_eval and its logs use $ROOT
            if [ -f "$SENS/$v/sets_hn.txt" ]; then
                sets=$(cat "$SENS/$v/sets_hn.txt"); pd="$SENS/$v/prompts_hn"
                say "$v: TUM head and neck, sets $sets"
                # the five folds side by side, one worker per entry of EVAL_GPUS (the first fold starts alone until
                # its first patient is logged, because it embeds the new prompts once)
                IFS=',' read -ra SG <<< "${EVAL_GPUS:-$GPU}"; mkdir -p "$ROOT/logs"; spids=(); si=0
                for r in $(tr ',' ' ' < "$SENS/main_runs.txt"); do
                    slog="$ROOT/logs/sens_${v}_tum_$r.log"
                    CUDA_VISIBLE_DEVICES=${SG[$(( si % ${#SG[@]} ))]} $PY eval --root "$ROOT" --cohort tum --run "$r" \
                        --sets "$sets" --prompt-dir "$pd" $EMB > "$slog" 2>&1 &
                    spids+=($!)
                    if [ "$si" -eq 0 ]; then
                        for _ in $(seq 360); do
                            grep -q "contours, mean Dice\|done earlier\|Error\|ERROR" "$slog" 2>/dev/null && break
                            kill -0 "${spids[0]}" 2>/dev/null || break; sleep 10
                        done
                    fi
                    si=$(( si + 1 ))
                done
                srv=0; for sp_ in "${spids[@]}"; do wait "$sp_" || srv=1; done
                for f in "$ROOT/logs/sens_${v}_tum_"*.log; do
                    echo "  $(basename "$f"): $(grep -c 'contours, mean Dice' "$f") patients, $(grep -c 'errors, will be redone' "$f") with errors"
                done
                [ "$srv" -eq 0 ] || { say "a head and neck evaluation failed: see $ROOT/logs/sens_${v}_tum_*.log"; ROOT=$PRIMARY; return 1; }
                say "$v: HaN-Seg, sets $sets"
                par_eval "sens_${v}_hanseg" hanseg --data "$HANSEG_DATA" --cases all --sets "$sets" --prompt-dir "$pd"
            fi
            if [ -f "$SENS/$v/sets_pelvis.txt" ]; then
                sets=$(cat "$SENS/$v/sets_pelvis.txt"); pd="$SENS/$v/prompts_pelvis"
                say "$v: TUM pelvis, sets $sets"
                par_eval "sens_${v}_pelvis" tum_pelvis --data "$PELVIS_DATA" --cases all --sets "$sets" \
                    --structures "$PELVIS_STRUCTURES" --prompt-dir "$pd" ${PELVIS_CROPZ:+--crop-z $PELVIS_CROPZ}
            fi
        done
        ROOT=$PRIMARY
        stage sens-compare ;;
    sens-compare)                                   # aggregates of the sensitivity analysis (no GPU; can be rerun)
        # SENS_EXCLUDE_CASES="tum=@dup_hn.csv:all tum_pelvis=@dup_pelvis.csv:surplus" leaves duplicate scans out
        SENS=${SENS:-$ME/voxtell_ft_sens}; : "${ALT_CSV:?set ALT_CSV to the table of alternatives}"
        X=(); [ -f "$PELVIS_SCOPE" ] && X+=(--exclude-pairs "tum_pelvis=@$PELVIS_SCOPE")
        # shellcheck disable=SC2206
        [ -n "${SENS_EXCLUDE_CASES:-}" ] && X+=(--exclude-cases $SENS_EXCLUDE_CASES)
        python3 exp_ft/ft_sensitivity.py compare --csv "$ALT_CSV" --root "$ROOT" --out "$SENS" ${X[@]+"${X[@]}"} ;;
    benchmark)
        $PY compare-benchmark --root "$ROOT" --cohort tum --bench "$TUM/results"
        [ -d "$HANSEG/results" ] && $PY compare-benchmark --root "$ROOT" --cohort hanseg --bench "$HANSEG/results"
        true ;;
    analyse) wait_pelvis_eval; pelvis_analysis_args; $PY analyse --root "$ROOT" ${PA[@]+"${PA[@]}"} ;;
    *) echo "unknown stage $1"; exit 2 ;;
    esac
}

if [ "${1:-all}" = all ]; then
    for s in splits prepare lr train seeds curve eval-tum eval-ext eval-pelvis benchmark analyse; do
        say "=== $s ==="
        stage "$s" || say "stage $s failed (exit $?); continuing"
    done
else
    for s in "$@"; do say "=== $s ==="; stage "$s"; done
fi
say "done"
