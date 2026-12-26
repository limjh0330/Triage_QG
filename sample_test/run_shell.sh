#!/usr/bin/env bash
# test_all_info.py / run_voa_medqa.py / run_uot_medqa.py / run_cip_medqa.py 를 여러 데이터셋 × 모델에 대해 한 번에 돌리는 실행기.
#
#   cd Triage-QG/sample_test
#   ./run_shell.sh                                    # 아래 기본 설정 그대로 (데이터 × 모델 × 실험)
#   ./run_shell.sh -d medqa_dig -m "llama-3.1-8b" -e "all_info voa"
#   ./run_shell.sh -d "medqa_dig mediq_test" -m qwen2.5-7b -n 50   # 여러 데이터셋을 차례로
#   ./run_shell.sh -d /path/to/my_data.jsonl -m qwen2.5-7b         # 짧은 이름 대신 파일 경로도 가능
#   ./run_shell.sh -m "qwen2.5-7b llama-3.1-8b" -p gpt-6-luna      # 의사 모델만 바꾸고 환자는 gpt-6-luna 로 고정
#   ./run_shell.sh --voa_args "--answer_type tf --max_turn 5"   # 실험별 인자를 통째로 바꿈 (VOA_ARGS 기본값 대신)
#   ./run_shell.sh -e voa -- --min_turn 2             # '--' 뒤의 인자는 모든 실행기에 그대로 넘김
#   ./run_shell.sh -e voa -u "patient guess q_prob" -c "switch_margin js_surprise"   # voa 를 3 × 2 = 6 조합으로
#   ./run_shell.sh -e "all_info voa" -c "js_surprise state_js"     # voa 만 metric 별로 두 번, all_info 는 한 번
#   ./run_shell.sh -e uot -m phi-3-small -j 8         # 케이스 8개를 동시에 진행 (voa / uot. 로컬 모델은 배치 디코딩)
#   ./run_shell.sh -e voa -d medqa_test -m gpt-6-luna -j 16 -c "switch_margin js_surprise"   # API 모델을 케이스 16개씩
#   ./run_shell.sh -e voa -t 1                        # 반복 없이 한 번만 (기본은 같은 실행을 TEST_TURN=3 번 반복)
#   ./run_shell.sh -e cip -d medqa_test -m llama-3.1-8b   # C-IP baseline (est=medqa_train, cal=medqa_dev. 로컬 모델만)
#   ./run_shell.sh --mock -n 2                        # API·GPU 없이 세 실행기의 코드 경로만 점검
#   ./run_shell.sh --dry_run                          # 실행할 명령만 출력
#   ./run_shell.sh --list_data                        # 데이터셋 짧은 이름 목록
#
# 설정은 (1) 아래 기본값을 고치거나 (2) 같은 이름의 환경변수로 (예: MODELS="qwen2.5-7b" ./run_shell.sh)
# (3) 명령행 옵션으로 바꿀 수 있다. 뒤쪽이 우선한다.
#
# 데이터셋 (-d / --data): medqa_data.py 의 짧은 이름 또는 파일 경로. 공백으로 여러 개를 주면 차례로 돈다.
#   sample8, medqa_dev, medqa_dig, mediq_dev, mediq_test, triage_test, triage_train, triage_all, mietic, mimic
# 실험 (-e): all_info = test_all_info.py (context 전체 → 최종 답, 기초 성능) / voa = run_voa_medqa.py / uot = run_uot_medqa.py
#   cip = run_cip_medqa.py (C-IP baseline. -d 는 테스트 데이터이고 est / cal 데이터는 --cip_args 의 --est_data / --cal_data.
#   predictor 가 전체 logit 을 읽어야 해서 API 모델은 건너뛴다. 비용이 커서 기본 실험 목록에는 없다)
# 모델 (-m): API 모델(gpt-6-luna 등) 또는 로컬 모델 별칭(llama-3.1-8b, qwen2.5-7b, phi-3-small, qwen3.5-9b), Hugging Face id, 모델 폴더.
#   phi-3-small 에는 --trust_remote_code 를 자동으로 붙이고, 필요한 패키지(einops, tiktoken)가 없으면
#   모델을 올리기 전에 그 모델의 실행을 건너뛴다 (설치: bash setup_phi3.sh 또는 pip install -r phi-3-small-requirements.txt.
#   transformers 버전이 달라 requirements.txt 와 다른 가상환경이 필요하다).
#
# voa 조합 (-u / --use_answer, -c / --confidence_metric): run_voa_medqa.py 의 같은 이름 인자에 넣을 값들. 공백으로 여러 개를
#   주면 데이터 × 모델마다 voa 를 (use_answer 수 × confidence_metric 수) 번 돈다. 비우면 그 인자를 넘기지 않아 --voa_args 나
#   실행기 기본값(use_answer=patient, close 의 confidence_metric=switch_margin)을 쓴다. 다른 실험(all_info / uot / cip)은 한 번만 돈다.
#   값은 실행 전에 run_voa_medqa.py 의 선택지로 확인한다. 실행기가 거부하는 조합(예: mean 과 logit 모드)은 그 실행만 실패로
#   남기고 다음 조합으로 넘어간다. 요약 표의 setting 열에 조합이 남는다. '--' 뒤에 같은 인자를 주면 그 값이 조합보다 우선한다.
#
# 반복 (-t / --test_turn, 기본 TEST_TURN=3): 요청한 실행(데이터 × 모델 × 실험 × voa 조합) 하나하나를 이 횟수만큼 되풀이한다.
#   k 번째 반복에는 실행기에 --test_turn_idx k 를 넘긴다 → 결과 폴더 이름에 _t<k> 가 붙고 seed 가 (기본 seed + k - 1) 이 된다
#   (로컬 모델은 seed 가 같으면 같은 표본을 뽑으므로 반복마다 바꾼다. API 모델은 호출마다 응답이 달라 seed 와 무관하다).
#   반복이 끝나면 성공한 반복들의 지표 평균 ± 표준편차를 요약 표의 turn=mean 줄과
#   <결과 폴더 묶음>/<설정>_turns_<시각>.json 에 남긴다. -t 1 이면 반복 표시 없이 한 번만 돈다.
#
# 병렬 (-j / --parallel): 동시에 진행할 케이스 수. voa (run_voa_medqa.py --n_parallel) 와 uot (run_uot_medqa.py --n_parallel)
#   에 같이 넘긴다. 따로 주려면 --voa_parallel / --uot_parallel, voa 의 케이스 안 동시 호출 수는 --voa_inner (--n_inner).
#   주지 않으면 voa 는 실행기 기본값(API 모델 8, 로컬 모델 4), uot 는 1(순차)이다.
#   로컬 모델은 동시에 진행하는 케이스들의 생성 요청을 묶어 배치로 디코딩해 훨씬 빠르다. 배치 연산은 bs=1 과 수치가 조금 달라
#   -j 1 과 출력이 같지는 않다. API 모델은 요청을 동시에 보내고, rate limit 에 걸리면 서버가 알려 준 시간만큼 함께 쉰다.
#
# 결과: 실행마다 각 실행기가 results/<모델>/<묶음>/<exp>[_t<반복>]_<시각>/ 을 만든다.
#   <묶음> = voa 는 use_answer (patient / guess / q_prob / sampling<k>), 나머지는 all_info / uot / cip.
#   이 스크립트는 전체 출력을 results/run_shell_<시각>.log 에, 실행별 결과 요약 표를 results/run_shell_<시각>_summary.tsv 에 남긴다.
#
# 스크립트 전체를 main() 안에 두어 bash 가 시작할 때 끝까지 읽는다. 실행 중에 이 파일을 고치거나 서버로 다시 동기화해도
# 지금 도는 실행은 영향을 받지 않는다 (bash 는 스크립트를 조금씩 읽어, 도중에 파일이 바뀌면 엉뚱한 줄에서 문법 오류가 난다).

main() {
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1

# ============================================================ 기본 설정
DATASETS="${DATASETS:-sample8}"                        # 짧은 이름 또는 경로. 공백으로 여러 개
MODELS="${MODELS:-gpt-6-luna qwen2.5-7b llama-3.1-8b phi-3-small}"
EXPS="${EXPS:-all_info voa uot}"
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
CIP_ARGS="${CIP_ARGS:---answer_type mean_tf --max_turn 10 --alpha 0.2}"
TEST_TURN="${TEST_TURN:-3}"                            # 같은 실행을 반복하는 횟수 (반복마다 --test_turn_idx 1, 2, ...)
UOT_PARALLEL="${UOT_PARALLEL:-1}"                      # uot 에서 동시에 진행할 케이스 수 (--n_parallel)
VOA_PARALLEL="${VOA_PARALLEL:-}"                       # voa 에서 동시에 진행할 케이스 수 (--n_parallel). 비우면 실행기 기본값
VOA_INNER="${VOA_INNER:-}"                             # voa 의 케이스 안 동시 호출 수 (--n_inner). 비우면 실행기 기본값
# voa 에서 조합으로 돌릴 값 (공백으로 여러 개). 비우면 넘기지 않음 → VOA_ARGS / run_voa_medqa.py 기본값
VOA_USE_ANSWERS="${VOA_USE_ANSWERS:-}"                 # --use_answer: patient guess q_prob sampling
VOA_METRICS="${VOA_METRICS:-}"                         # --confidence_metric: python -c "import voa_method; print(voa_method.METRICS)"

# ============================================================ 명령행 옵션
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        -d|--data|--datasets) DATASETS="$2"; shift 2 ;;
        -m|--models)        MODELS="$2"; shift 2 ;;
        -e|--exps)          EXPS="$2"; shift 2 ;;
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
        --cip_args)         CIP_ARGS="$2"; shift 2 ;;
        -j|--parallel)      UOT_PARALLEL="$2"; VOA_PARALLEL="$2"; shift 2 ;;
        --uot_parallel)     UOT_PARALLEL="$2"; shift 2 ;;
        --voa_parallel)     VOA_PARALLEL="$2"; shift 2 ;;
        --voa_inner)        VOA_INNER="$2"; shift 2 ;;
        -t|--test_turn)     TEST_TURN="$2"; shift 2 ;;
        -u|--use_answer|--use_answers)               VOA_USE_ANSWERS="$2"; shift 2 ;;
        -c|--confidence_metric|--confidence_metrics) VOA_METRICS="$2"; shift 2 ;;
        --mock)             MOCK=1; shift ;;
        --dry_run)          DRY_RUN=1; shift ;;
        --stop_on_error)    STOP_ON_ERROR=1; shift ;;
        --list_data)        "$PYTHON" medqa_data.py; return 0 ;;
        -h|--help)          awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; return 0 ;;
        --)                 shift; EXTRA=("$@"); break ;;
        *) echo "알 수 없는 옵션: $1  (도움말: $0 -h)" >&2; return 2 ;;
    esac
done

[ "$MOCK" = 1 ] && MODELS="mock"                       # mock 은 모델과 상관없으므로 실험마다 한 번씩만
case "$TEST_TURN" in
    ''|*[!0-9]*|0) echo "--test_turn 은 1 이상의 정수여야 합니다: $TEST_TURN" >&2; return 2 ;;
esac

for e in $EXPS; do
    script_of "$e" >/dev/null || { echo "알 수 없는 실험: $e  (all_info / voa / uot / cip)" >&2; return 2; }
done
# 데이터 이름·경로를 실행 전에 모두 확인 (오타로 중간에 멈추지 않게)
for data in $DATASETS; do
    "$PYTHON" -c "import sys; from medqa_data import resolve_data_path; resolve_data_path(sys.argv[1])" "$data" \
        2>/dev/null || { echo "데이터셋을 찾지 못함: $data  (목록: $0 --list_data)" >&2; return 2; }
done

# voa 조합 값을 run_voa_medqa.py 의 argparse 선택지로 확인 (모델을 올리기 전에 오타를 잡는다)
for ua in $VOA_USE_ANSWERS; do
    check_voa_arg --use_answer "$ua" || return 2
done
for cm in $VOA_METRICS; do
    check_voa_arg --confidence_metric "$cm" || return 2
done

mkdir -p "$OUT_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="$OUT_DIR/run_shell_${TS}.log"
SUMMARY_TSV="$OUT_DIR/run_shell_${TS}_summary.tsv"
[ "$DRY_RUN" = 1 ] && MASTER_LOG=/dev/null
TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

log "[run_shell] $(date '+%F %T') | data: $DATASETS | models: $MODELS | exps: $EXPS" \
    "| limit: ${LIMIT:-all} | ids: ${IDS:-all} | patient: ${PATIENT_MODEL:-(=doctor)}" \
    "| voa use_answer: ${VOA_USE_ANSWERS:-(default)} | voa confidence_metric: ${VOA_METRICS:-(default)}" \
    "| test_turn: $TEST_TURN | parallel: voa ${VOA_PARALLEL:-(default)} / uot $UOT_PARALLEL"
[ "$DRY_RUN" = 1 ] || printf "data\texp\tsetting\tmodel\tturn\tstatus\tmetrics\trun_dir\n" > "$SUMMARY_TSV"

N_OK=0; N_FAIL=0; N_SKIP=0
for data in $DATASETS; do
  for model in $MODELS; do
    # 모델이 요구하는 패키지가 없으면 모델을 올리기 전에 이 모델의 실행을 모두 건너뛴다
    missing=""
    if [ "$MOCK" != 1 ]; then
        for pkg in $(model_packages_of "$model"); do
            "$PYTHON" -c "import $pkg" 2>/dev/null || missing="$missing $pkg"
        done
    fi
    for e in $EXPS; do
      script="$(script_of "$e")"
      # voa: use_answer × confidence_metric 조합마다 한 번씩 ('-' = 그 인자를 넘기지 않음). 다른 실험은 한 번
      pairs=("-|-")
      if [ "$script" = run_voa_medqa.py ]; then
          pairs=()
          for ua in ${VOA_USE_ANSWERS:--}; do
              for cm in ${VOA_METRICS:--}; do pairs+=("$ua|$cm"); done
          done
      fi
      for pair in "${pairs[@]}"; do
        ua="${pair%%|*}"; cm="${pair#*|}"
        vargs=(); setting=""
        [ "$ua" != - ] && { vargs+=(--use_answer "$ua"); setting="use_answer=$ua"; }
        [ "$cm" != - ] && { vargs+=(--confidence_metric "$cm"); setting="$setting metric=$cm"; }
        setting="${setting# }"
        base=("$PYTHON" "$script" --data "$data" --out_dir "$OUT_DIR")
        if [ "$MOCK" = 1 ]; then
            base+=(--mock)
        else
            base+=(--model "$model")
            [ -n "$PATIENT_MODEL" ] && [ "$script" != test_all_info.py ] && base+=(--patient_model "$PATIENT_MODEL")
            [ -n "$DEVICE" ] && base+=(--device "$DEVICE")
            [ -n "$DTYPE" ] && base+=(--dtype "$DTYPE")
            # shellcheck disable=SC2207
            margs=($(model_args_of "$model")); [ ${#margs[@]} -gt 0 ] && base+=("${margs[@]}")
        fi
        [ -n "$LIMIT" ] && base+=(--limit "$LIMIT")
        # shellcheck disable=SC2206
        [ -n "$IDS" ] && base+=(--ids $IDS)
        # shellcheck disable=SC2207
        eargs=($(exp_args_of "$e")); [ ${#eargs[@]} -gt 0 ] && base+=("${eargs[@]}")
        [ ${#vargs[@]} -gt 0 ] && base+=("${vargs[@]}")        # VOA_ARGS 뒤에 붙여 조합 값이 우선

        if [ "$script" = run_cip_medqa.py ] && [ "$MOCK" != 1 ] && ! is_local_model "$model"; then
            log ""
            log "################ [$e] data=$data model=$model${setting:+ | $setting}"
            log "[run_shell] 건너뜀: cip 의 predictor 는 로컬 모델이어야 함 (전체 logit 필요): $model"
            N_SKIP=$((N_SKIP + 1))
            [ "$DRY_RUN" = 1 ] || printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$data" "$e" "${setting:--}" "$model" "-" \
                "skip(api-model)" "-" "-" >> "$SUMMARY_TSV"
            continue
        fi
        if [ -n "$missing" ]; then
            log ""
            log "################ [$e] data=$data model=$model${setting:+ | $setting}"
            log "[run_shell] 건너뜀: $model 에 필요한 패키지가 없음:$missing  →  pip install$missing"
            N_SKIP=$((N_SKIP + 1))
            [ "$DRY_RUN" = 1 ] || printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$data" "$e" "${setting:--}" "$model" "-" \
                "skip(no:${missing# })" "-" "-" >> "$SUMMARY_TSV"
            continue
        fi

        # 같은 실행을 TEST_TURN 번 반복한다. 반복마다 --test_turn_idx (폴더 이름의 _t<번호>, seed + 번호 - 1)
        turn_dirs=()
        for turn in $(seq 1 "$TEST_TURN"); do
            cmd=("${base[@]}")
            [ "$TEST_TURN" -gt 1 ] && cmd+=(--test_turn_idx "$turn")
            [ ${#EXTRA[@]} -gt 0 ] && cmd+=("${EXTRA[@]}")
            turn_label="$turn/$TEST_TURN"

            log ""
            log "################ [$e] data=$data model=$model${setting:+ | $setting} | turn $turn_label"
            log "\$ $(printf '%q ' "${cmd[@]}")"
            [ "$DRY_RUN" = 1 ] && continue

            start=$(date +%s)
            "${cmd[@]}" 2>&1 | tee "$TMP_OUT"
            rc=${PIPESTATUS[0]}
            cat "$TMP_OUT" >> "$MASTER_LOG"
            run_dir="$(grep '결과 폴더: ' "$TMP_OUT" | tail -1 | sed 's/^.*결과 폴더: //')"
            metrics="-"
            if [ "$rc" = 0 ] && [ -n "$run_dir" ] && [ -f "$run_dir/summary.json" ]; then
                status=ok; N_OK=$((N_OK + 1))
                metrics="$(metric_of "$run_dir/summary.json")"
                turn_dirs+=("$run_dir")
            else
                status="fail(rc=$rc)"; N_FAIL=$((N_FAIL + 1))
            fi
            log "[run_shell] [$e] data=$data model=$model${setting:+ | $setting} | turn $turn_label → $status ($(( $(date +%s) - start ))s) $metrics"
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$data" "$e" "${setting:--}" "$model" "$turn" "$status" "$metrics" \
                "${run_dir:--}" >> "$SUMMARY_TSV"
            if [ "$status" != ok ] && [ "$STOP_ON_ERROR" = 1 ]; then
                log "[run_shell] --stop_on_error: 중단"
                break 5
            fi
        done
        # 반복 결과의 평균 ± 표준편차 (성공한 반복만). 요약 표의 turn=mean 줄과 <설정>_turns_<시각>.json
        if [ "$DRY_RUN" != 1 ] && [ "$TEST_TURN" -gt 1 ] && [ ${#turn_dirs[@]} -gt 0 ]; then
            agg="$(aggregate_of "$TS" "${turn_dirs[@]}")"
            log "[run_shell] [$e] data=$data model=$model${setting:+ | $setting} | ${#turn_dirs[@]}/$TEST_TURN 회 평균 ± 표준편차: ${agg%%$'\t'*}"
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$data" "$e" "${setting:--}" "$model" "mean" \
                "ok(${#turn_dirs[@]}/$TEST_TURN)" "${agg%%$'\t'*}" "${agg#*$'\t'}" >> "$SUMMARY_TSV"
        fi
      done
    done
  done
done

[ "$DRY_RUN" = 1 ] && return 0
log ""
log "================ run_shell summary (성공 $N_OK / 실패 $N_FAIL / 건너뜀 $N_SKIP) ================"
column -t -s $'\t' "$SUMMARY_TSV" | tee -a "$MASTER_LOG"
log "전체 로그: $MASTER_LOG"
log "요약 표  : $SUMMARY_TSV"
[ "$N_FAIL" = 0 ] && [ "$N_SKIP" = 0 ]
}

# ============================================================ 도우미
log() { echo "$@" | tee -a "$MASTER_LOG"; }

script_of() {
    case "$1" in
        all_info|allinfo|test_all_info) echo "test_all_info.py" ;;
        voa|run_voa_medqa)              echo "run_voa_medqa.py" ;;
        uot|run_uot_medqa)              echo "run_uot_medqa.py" ;;
        cip|run_cip_medqa)              echo "run_cip_medqa.py" ;;
        *) return 1 ;;
    esac
}

exp_args_of() {
    case "$(script_of "$1")" in
        test_all_info.py) echo "$ALL_INFO_ARGS" ;;
        run_voa_medqa.py) echo "$VOA_ARGS${VOA_PARALLEL:+ --n_parallel $VOA_PARALLEL}${VOA_INNER:+ --n_inner $VOA_INNER}" ;;
        run_uot_medqa.py) echo "$UOT_ARGS --n_parallel $UOT_PARALLEL" ;;
        run_cip_medqa.py) echo "$CIP_ARGS" ;;
    esac
}

# run_voa_medqa.py 의 argparse 로 인자 값 하나를 확인 (틀리면 argparse 가 쓸 수 있는 값을 알려 준다)
check_voa_arg() {
    local err
    err="$("$PYTHON" -c 'import sys, run_voa_medqa; sys.argv[0] = "run_voa_medqa.py"; run_voa_medqa.parse_args()' \
        "$@" 2>&1 >/dev/null)" && return 0
    echo "${err##*$'\n'}" >&2                             # argparse 의 usage 는 길어서 마지막 error 줄만
    return 1
}

# 로컬(transformers) 모델인지: 별칭, org/name, 모델 폴더 (hf_client.is_local_model)
is_local_model() {
    "$PYTHON" -c "import sys, hf_client; sys.exit(0 if hf_client.is_local_model(sys.argv[1]) else 1)" "$1" 2>/dev/null
}

# 모델마다 꼭 필요한 인자
model_args_of() {
    case "$(echo "$1" | tr '[:upper:]' '[:lower:]')" in
        *phi-3-small*) echo "--trust_remote_code" ;;
    esac
}

# 모델마다 추가로 필요한 파이썬 패키지 (import 이름)
model_packages_of() {
    case "$(echo "$1" | tr '[:upper:]' '[:lower:]')" in
        *phi-3-small*) echo "einops tiktoken" ;;
    esac
}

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

# 반복 실행들의 summary.json → "지표=평균±표준편차 ..." <탭> 집계 파일 경로.  인자: 시각 실행폴더...
# 집계 파일은 실행 폴더들이 있는 폴더에 <설정>_turns_<시각>.json 으로 쓴다 (설정 = 폴더 이름에서 _t<번호>_<시각> 을 뗀 것).
aggregate_of() {
    "$PYTHON" - "$@" <<'PY'
import json, re, statistics, sys
from pathlib import Path
ts, dirs = sys.argv[1], [Path(d) for d in sys.argv[2:]]
keys = ["accuracy", "success_rate", "mean_gold_prob", "mean_confidence", "mean_final_confidence", "mean_final_gold_prob",
        "mean_turns", "mean_turn", "mean_selected_questions", "mean_patient_questions", "mean_questions",
        "mean_answer_changes", "n_cases", "n_errors", "elapsed_sec"]
runs = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in dirs]
mean, std, out = {}, {}, []
for k in keys:
    vals = [s[k] for s in runs if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool)]
    if len(vals) != len(runs) or not vals:
        continue
    mean[k] = statistics.fmean(vals)
    std[k] = statistics.stdev(vals) if len(vals) > 1 else 0.0           # 표본 표준편차 (반복 1회면 0)
    if k in ("accuracy", "success_rate", "mean_gold_prob", "mean_confidence", "mean_selected_questions", "mean_turn",
             "mean_turns", "mean_questions", "n_errors"):
        out.append(f"{k}={mean[k]:.4f}±{std[k]:.4f}")
name = re.sub(r"(_t\d+)?_\d{8}_\d{6}$", "", dirs[0].name)
path = dirs[0].parent / f"{name}_turns_{ts}.json"
path.write_text(json.dumps({"setting": name, "n_turns": len(runs), "mean": mean, "std": std,
                            "per_turn": [{"run_dir": str(d), "test_turn_idx": s.get("test_turn_idx") or (s.get("args") or {}).get("test_turn_idx"),
                                          **{k: s.get(k) for k in keys if k in s}} for d, s in zip(dirs, runs)]},
                           ensure_ascii=False, indent=2), encoding="utf-8")
print(" ".join(out) + f" n={len(runs)}" + "\t" + str(path))
PY
}

main "$@"
exit $?
