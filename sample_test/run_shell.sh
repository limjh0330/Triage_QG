#!/usr/bin/env bash
# test_all_info.py / run_voa_medqa.py / run_uot_medqa.py 를 여러 모델에 대해 한 번에 돌리는 실행기.
#
#   cd Triage-QG/sample_test
#   ./run_shell.sh                                    # 아래 기본 설정 그대로 (모든 모델 × 모든 실험)
#   ./run_shell.sh -m "gpt-6-luna qwen2.5-7b" -e "all_info voa"
#   ./run_shell.sh -m qwen2.5-7b -e uot -n 3 --device cuda:0
#   ./run_shell.sh -m "qwen2.5-7b llama-3.1-8b" -p gpt-6-luna    # 의사 모델만 바꾸고 환자는 gpt-6-luna 로 고정
#   ./run_shell.sh --voa_args "--question_type open --max_turn 5"   # 실험별 인자를 통째로 바꿈
#   ./run_shell.sh -e voa -- --min_turn 2             # '--' 뒤의 인자는 모든 실행기에 그대로 넘김
#   ./run_shell.sh --mock -n 2                        # API·GPU 없이 세 실행기의 코드 경로만 점검
#   ./run_shell.sh --dry_run                          # 실행할 명령만 출력
#
# 설정은 (1) 아래 기본값을 고치거나 (2) 같은 이름의 환경변수로 (예: MODELS="qwen2.5-7b" ./run_shell.sh)
# (3) 명령행 옵션으로 바꿀 수 있다. 뒤쪽이 우선한다.
#
# 실험 이름
#   all_info : test_all_info.py   (context 전체 + question → 최종 답만. 기초 성능)
#   voa      : run_voa_medqa.py   (Value_of_answer)
#   uot      : run_uot_medqa.py   (UoT)
# 모델 이름은 각 실행기의 --model 과 같다: API 모델(gpt-6-luna 등) 또는 로컬 모델 별칭(llama-3.1-8b, qwen2.5-7b,
# phi-3-small), Hugging Face id(org/name), 모델 폴더. phi-3-small 에는 --trust_remote_code 를 자동으로 붙인다.
#
# 결과: 실행마다 각 실행기가 results/<exp>_<시각>/ 을 만든다. 이 스크립트는 전체 출력을
# results/run_shell_<시각>.log 에, 실행별 결과 요약 표를 results/run_shell_<시각>_summary.tsv 에 남긴다.

set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

# ============================================================ 기본 설정
MODELS="${MODELS:-gpt-6-luna qwen2.5-7b llama-3.1-8b phi-3-small}"
EXPS="${EXPS:-all_info voa uot}"
DATA="${DATA:-clean/medqa_dev_convo_sample8.jsonl}"    # dataset/ 기준 상대 경로 또는 절대 경로
LIMIT="${LIMIT:-}"                                     # 비우면 전체
IDS="${IDS:-}"                                         # 공백으로 구분한 id 목록. 비우면 전체
PATIENT_MODEL="${PATIENT_MODEL:-}"                     # voa / uot 의 환자 모델. 비우면 의사 모델과 같음
DEVICE="${DEVICE:-}"                                   # 로컬 모델: cuda, cuda:0, mps, cpu, auto
DTYPE="${DTYPE:-}"                                     # 로컬 모델: bfloat16, float16, float32
OUT_DIR="${OUT_DIR:-$HERE/results}"
PYTHON="${PYTHON:-python}"
MOCK="${MOCK:-0}"
DRY_RUN="${DRY_RUN:-0}"
STOP_ON_ERROR="${STOP_ON_ERROR:-0}"                    # 1 이면 한 실행이 실패할 때 멈춤 (기본은 다음 실행으로 넘어감)

# 실험별 고정 인자 (각 실행기의 --help 참고)
ALL_INFO_ARGS="${ALL_INFO_ARGS:---context all --question_type close}"
VOA_ARGS="${VOA_ARGS:---question_type close --n_sub_q 3 --max_turn 10 --answer_type mean_tf}"
UOT_ARGS="${UOT_ARGS:---flow original --candidate_mode options --answer_type mean_tf}"

usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# ============================================================ 명령행 옵션
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        -m|--models)        MODELS="$2"; shift 2 ;;
        -e|--exps)          EXPS="$2"; shift 2 ;;
        -d|--data)          DATA="$2"; shift 2 ;;
        -n|--limit)         LIMIT="$2"; shift 2 ;;
        --ids)              IDS="$2"; shift 2 ;;
        -p|--patient_model) PATIENT_MODEL="$2"; shift 2 ;;
        --device)           DEVICE="$2"; shift 2 ;;
        --dtype)            DTYPE="$2"; shift 2 ;;
        --out_dir)          OUT_DIR="$2"; shift 2 ;;
        --python)           PYTHON="$2"; shift 2 ;;
        --all_info_args)    ALL_INFO_ARGS="$2"; shift 2 ;;
        --voa_args)         VOA_ARGS="$2"; shift 2 ;;
        --uot_args)         UOT_ARGS="$2"; shift 2 ;;
        --mock)             MOCK=1; shift ;;
        --dry_run)          DRY_RUN=1; shift ;;
        --stop_on_error)    STOP_ON_ERROR=1; shift ;;
        -h|--help)          usage 0 ;;
        --)                 shift; EXTRA=("$@"); break ;;
        *) echo "알 수 없는 옵션: $1  (도움말: $0 -h)" >&2; exit 2 ;;
    esac
done

[ "$MOCK" = 1 ] && MODELS="mock"                       # mock 은 모델과 상관없으므로 실험마다 한 번씩만

script_of() {
    case "$1" in
        all_info|allinfo|test_all_info) echo "test_all_info.py" ;;
        voa|run_voa_medqa)              echo "run_voa_medqa.py" ;;
        uot|run_uot_medqa)              echo "run_uot_medqa.py" ;;
        *) return 1 ;;
    esac
}

exp_args_of() {
    case "$(script_of "$1")" in
        test_all_info.py) echo "$ALL_INFO_ARGS" ;;
        run_voa_medqa.py) echo "$VOA_ARGS" ;;
        run_uot_medqa.py) echo "$UOT_ARGS" ;;
    esac
}

# 모델마다 꼭 필요한 인자
model_args_of() {
    case "$(echo "$1" | tr '[:upper:]' '[:lower:]')" in
        *phi-3-small*) echo "--trust_remote_code" ;;
    esac
}

for e in $EXPS; do
    script_of "$e" >/dev/null || { echo "알 수 없는 실험: $e  (all_info / voa / uot)" >&2; exit 2; }
done

mkdir -p "$OUT_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="$OUT_DIR/run_shell_${TS}.log"
SUMMARY_TSV="$OUT_DIR/run_shell_${TS}_summary.tsv"
[ "$DRY_RUN" = 1 ] && MASTER_LOG=/dev/null
TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

log() { echo "$@" | tee -a "$MASTER_LOG"; }

# summary.json → 한 줄 지표 (실행기마다 지표 이름이 다르다)
metric_of() {
    "$PYTHON" - "$1" <<'PY'
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))
keys = ["accuracy", "success_rate", "mean_gold_prob", "mean_confidence", "mean_selected_questions",
        "mean_turn", "mean_questions", "n_cases", "n_errors"]
out = []
for k in keys:
    v = s.get(k)
    if v is not None:
        out.append(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}")
print(" ".join(out))
PY
}

log "[run_shell] $(date '+%F %T') | models: $MODELS | exps: $EXPS | data: $DATA" \
    "| limit: ${LIMIT:-all} | ids: ${IDS:-all} | patient: ${PATIENT_MODEL:-(=doctor)}"
[ "$DRY_RUN" = 1 ] || printf "exp\tmodel\tstatus\tmetrics\trun_dir\n" > "$SUMMARY_TSV"

N_OK=0; N_FAIL=0
for model in $MODELS; do
    for e in $EXPS; do
        script="$(script_of "$e")"
        cmd=("$PYTHON" "$script" --data "$DATA" --out_dir "$OUT_DIR")
        if [ "$MOCK" = 1 ]; then
            cmd+=(--mock)
        else
            cmd+=(--model "$model")
            [ -n "$PATIENT_MODEL" ] && [ "$script" != test_all_info.py ] && cmd+=(--patient_model "$PATIENT_MODEL")
            [ -n "$DEVICE" ] && cmd+=(--device "$DEVICE")
            [ -n "$DTYPE" ] && cmd+=(--dtype "$DTYPE")
            # shellcheck disable=SC2207
            margs=($(model_args_of "$model")); [ ${#margs[@]} -gt 0 ] && cmd+=("${margs[@]}")
        fi
        [ -n "$LIMIT" ] && cmd+=(--limit "$LIMIT")
        # shellcheck disable=SC2206
        [ -n "$IDS" ] && cmd+=(--ids $IDS)
        # shellcheck disable=SC2207
        eargs=($(exp_args_of "$e")); [ ${#eargs[@]} -gt 0 ] && cmd+=("${eargs[@]}")
        [ ${#EXTRA[@]} -gt 0 ] && cmd+=("${EXTRA[@]}")

        log ""
        log "################ [$e] model=$model"
        log "\$ ${cmd[*]}"
        [ "$DRY_RUN" = 1 ] && continue

        start=$(date +%s)
        "${cmd[@]}" 2>&1 | tee "$TMP_OUT"
        rc=${PIPESTATUS[0]}
        cat "$TMP_OUT" >> "$MASTER_LOG"
        run_dir="$(grep '결과 폴더: ' "$TMP_OUT" | tail -1 | sed 's/^.*결과 폴더: //')"
        metrics="-"
        if [ "$rc" = 0 ] && [ -f "$run_dir/summary.json" ]; then
            status=ok; N_OK=$((N_OK + 1))
            metrics="$(metric_of "$run_dir/summary.json")"
        else
            status="fail(rc=$rc)"; N_FAIL=$((N_FAIL + 1))
        fi
        log "[run_shell] [$e] model=$model → $status ($(( $(date +%s) - start ))s) $metrics"
        printf "%s\t%s\t%s\t%s\t%s\n" "$e" "$model" "$status" "$metrics" "${run_dir:--}" >> "$SUMMARY_TSV"
        if [ "$status" != ok ] && [ "$STOP_ON_ERROR" = 1 ]; then
            log "[run_shell] --stop_on_error: 중단"
            break 2
        fi
    done
done

[ "$DRY_RUN" = 1 ] && exit 0
log ""
log "================ run_shell summary (성공 $N_OK / 실패 $N_FAIL) ================"
column -t -s $'\t' "$SUMMARY_TSV" | tee -a "$MASTER_LOG"
log "전체 로그: $MASTER_LOG"
log "요약 표  : $SUMMARY_TSV"
[ "$N_FAIL" = 0 ]
