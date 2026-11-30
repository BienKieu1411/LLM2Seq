#!/usr/bin/env bash
# BERTScore truncation, paired bootstrap and tokenizer agreement for the rebuttal.
#
#   bash scripts/run_rebuttal_checks.sh                 # all three tasks
#   bash scripts/run_rebuttal_checks.sh find runs       # list prediction files under a folder
#   TASKS=tokenizer bash scripts/run_rebuttal_checks.sh # one task
#
# Set every path as an environment variable, or edit the defaults between ":-" and "}" below.
# A dataset whose *_SEAM path is empty is skipped; an empty baseline path is left out.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

if [[ "${1:-}" == "find" ]]; then
  exec "${PYTHON_BIN}" "${ROOT}/scripts/export_samples.py" --find "${2:-${ROOT}/runs}"
fi
[[ $# -eq 0 ]] || die "unknown argument: $1"

# ---- prediction files (JSONL with "reference" and "prediction") --------------
GOV_SEAM="${GOV_SEAM:-}"
GOV_T5="${GOV_T5:-}"
GOV_QWEN4B="${GOV_QWEN4B:-}"
GOV_EXTRA="${GOV_EXTRA:-}"        # more baselines: "Label=/path.jsonl Label2=/path2.jsonl"

BOOK_SEAM="${BOOK_SEAM:-}"
BOOK_T5="${BOOK_T5:-}"
BOOK_QWEN4B="${BOOK_QWEN4B:-}"
BOOK_EXTRA="${BOOK_EXTRA:-}"

ARXIV_SEAM="${ARXIV_SEAM:-}"
ARXIV_T5="${ARXIV_T5:-}"
ARXIV_QWEN4B="${ARXIV_QWEN4B:-}"
ARXIV_EXTRA="${ARXIV_EXTRA:-}"

# ---- BERTScore truncation ----------------------------------------------------
# Empty: read model and limit from <SEAM predictions>.bertscore.json.
BERTSCORE_MODEL="${BERTSCORE_MODEL:-}"
BERTSCORE_MAX_LENGTH="${BERTSCORE_MAX_LENGTH:-512}"   # used only with BERTSCORE_MODEL

# ---- ROUGE -------------------------------------------------------------------
ROUGE_HOME="${ROUGE_HOME:-}"      # empty: $PYROUGE_HOME_DIR, then the server copy
JOBS="${JOBS:-0}"                 # ROUGE processes at once per dataset; 0 = every system

# ---- tokenizer agreement (empty: the server folders in tokenizer_agreement.py)
PUBMED_TEST="${PUBMED_TEST:-${ROOT}/datasets/pubmed/test.jsonl}"
DECODER_TOKENIZER="${DECODER_TOKENIZER:-}"
PPLX_TOKENIZER="${PPLX_TOKENIZER:-}"
NEMOTRON_TOKENIZER="${NEMOTRON_TOKENIZER:-}"
LLAMA_TOKENIZER="${LLAMA_TOKENIZER:-}"
DOCUMENTS="${DOCUMENTS:-0}"       # 0 = every PubMed test document

OUT="${OUT:-${ROOT}/runs/rebuttal}"
TASKS="${TASKS:-truncation bootstrap tokenizer}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

DATASETS="GOV:govreport BOOK:booksum ARXIV:arxiv"

wants() {
  [[ " ${TASKS} " == *" $1 "* ]]
}

# Fills SYSTEMS with LABEL=PATH for one dataset prefix, SEAM first.
collect_systems() {
  local prefix="$1" entry variable label pair
  SYSTEMS=()
  for entry in SEAM:SEAM T5:T5Gemma2 QWEN4B:Qwen3-4B; do
    variable="${prefix}_${entry%%:*}"
    label="${entry#*:}"
    [[ -z "${!variable}" ]] || SYSTEMS+=("${label}=${!variable}")
  done
  variable="${prefix}_EXTRA"
  for pair in ${!variable}; do
    SYSTEMS+=("${pair}")
  done
}

# ---- check every path before running anything --------------------------------
for task in ${TASKS}; do
  case "${task}" in
    truncation|bootstrap|tokenizer) ;;
    *) die "unknown task '${task}' in TASKS (truncation, bootstrap, tokenizer)" ;;
  esac
done

problems=0
problem() {
  echo "  $*" >&2
  problems=1
}

given=0
if wants truncation || wants bootstrap; then
  for dataset in ${DATASETS}; do
    prefix="${dataset%%:*}"
    seam_variable="${prefix}_SEAM"
    collect_systems "${prefix}"
    if [[ -z "${!seam_variable}" ]]; then
      [[ ${#SYSTEMS[@]} -eq 0 ]] || problem "${prefix}: baselines are set but ${seam_variable} is empty"
      continue
    fi
    given=1
    for pair in "${SYSTEMS[@]}"; do
      [[ "${pair}" == ?*=?* ]] || { problem "${prefix}_EXTRA entry is not Label=path: ${pair}"; continue; }
      [[ -f "${pair#*=}" ]] || problem "${prefix} ${pair%%=*}: file not found: ${pair#*=}"
    done
    if wants truncation && [[ -z "${BERTSCORE_MODEL}" ]]; then
      scored="${!seam_variable%.jsonl}.bertscore.json"
      [[ -f "${scored}" ]] || problem "${prefix}: ${scored} not found; set BERTSCORE_MODEL=/path/to/the BERTScore model"
    fi
  done
  [[ "${given}" -eq 1 || "${problems}" -eq 1 ]] ||
    die "set GOV_SEAM, BOOK_SEAM or ARXIV_SEAM, or run with TASKS=tokenizer"
fi
if wants tokenizer; then
  [[ -f "${PUBMED_TEST}" ]] || problem "PUBMED_TEST not found: ${PUBMED_TEST}"
fi
[[ "${problems}" -eq 0 ]] || die "fix the paths above; nothing was run"

mkdir -p "${OUT}"

[[ "${JOBS}" =~ ^[0-9]+$ ]] || die "JOBS must be a number, got '${JOBS}'"

# ---- run ---------------------------------------------------------------------
BOOT_PIDS=()
BOOT_NAMES=()
for dataset in ${DATASETS}; do
  prefix="${dataset%%:*}"
  name="${dataset#*:}"
  seam_variable="${prefix}_SEAM"
  wants truncation || wants bootstrap || break
  if [[ -z "${!seam_variable}" ]]; then
    echo "--- ${name}: skipped (${seam_variable} is empty)"
    continue
  fi
  collect_systems "${prefix}"

  if wants truncation; then
    echo "=== BERTScore truncation: ${name}"
    if [[ -n "${BERTSCORE_MODEL}" ]]; then
      options=(--tokenizer "${BERTSCORE_MODEL}" --max-length "${BERTSCORE_MAX_LENGTH}")
    else
      options=(--bertscore-json "${!seam_variable%.jsonl}.bertscore.json")
    fi
    for pair in "${SYSTEMS[@]}"; do
      options+=(--system "${pair}")
    done
    "${PYTHON_BIN}" "${ROOT}/scripts/bertscore_truncation.py" "${options[@]}" \
      --output "${OUT}/bertscore_truncation_${name}.md"
  fi

done

# The datasets are scored at the same time, each with its own log.
for dataset in ${DATASETS}; do
  prefix="${dataset%%:*}"
  name="${dataset#*:}"
  seam_variable="${prefix}_SEAM"
  wants bootstrap || break
  [[ -n "${!seam_variable}" ]] || continue
  collect_systems "${prefix}"
  if [[ ${#SYSTEMS[@]} -lt 2 ]]; then
    echo "--- ${name}: bootstrap skipped (no baseline path set)"
    continue
  fi
  log="${OUT}/bootstrap_${name}.log"
  echo "=== paired bootstrap: ${name} started, log ${log}"
  options=(--candidate "${SYSTEMS[0]}" --jobs "${JOBS}")
  for pair in "${SYSTEMS[@]:1}"; do
    options+=(--baseline "${pair}")
  done
  [[ -z "${ROUGE_HOME}" ]] || options+=(--rouge-home "${ROUGE_HOME}")
  [[ ${#BOOT_PIDS[@]} -gt 0 ]] || trap 'trap - INT TERM; kill 0' INT TERM
  "${PYTHON_BIN}" "${ROOT}/scripts/bootstrap_rouge.py" "${options[@]}" \
    --output-dir "${OUT}/bootstrap_${name}" >"${log}" 2>&1 &
  BOOT_PIDS+=("$!")
  BOOT_NAMES+=("${name}")
done

failed=""
index=0
for pid in ${BOOT_PIDS[@]+"${BOOT_PIDS[@]}"}; do
  name="${BOOT_NAMES[${index}]}"
  index=$((index + 1))
  if wait "${pid}"; then
    echo "=== paired bootstrap: ${name} finished"
  else
    echo "=== paired bootstrap: ${name} FAILED"
    failed="${failed} ${name}"
  fi
  cat "${OUT}/bootstrap_${name}.log"
done
trap - INT TERM

if wants tokenizer; then
  echo "=== tokenizer agreement: PubMed test"
  options=(--source "${PUBMED_TEST}" --documents "${DOCUMENTS}" --output "${OUT}/tokenizer_agreement.md")
  [[ -z "${DECODER_TOKENIZER}" ]] || options+=(--decoder "${DECODER_TOKENIZER}")
  [[ -z "${PPLX_TOKENIZER}" ]] || options+=(--encoder "PPLX-Embed=${PPLX_TOKENIZER}")
  [[ -z "${NEMOTRON_TOKENIZER}" ]] || options+=(--encoder "Nemotron-Embed=${NEMOTRON_TOKENIZER}")
  [[ -z "${LLAMA_TOKENIZER}" ]] || options+=(--encoder "Llama-3.2-1B-Instruct=${LLAMA_TOKENIZER}")
  "${PYTHON_BIN}" "${ROOT}/scripts/tokenizer_agreement.py" "${options[@]}"
fi

[[ -z "${failed}" ]] || die "paired bootstrap failed for:${failed} (results under ${OUT})"
echo "done; results are under ${OUT}"
