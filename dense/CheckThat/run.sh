#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
query_file=""
run_name=""
skip_qrels=0
reuse_index=0

usage() {
    cat <<'HELP'
Usage: ./run.sh [--gpu DEVICES] [command [script arguments...]]
       ./run.sh                         Run all stages with Python defaults

Commands:
  all                    Run all stages with Python defaults
  preprocess             Build publication collection and metadata
  preprocess-queries     Prepare queries and relevance judgments
  index                  Build ColBERT index
  search                 Retrieve ranked publications
  evaluate               Evaluate retrieval results
  evidence               Retrieve evidence passages
  generate               Generate scientific answers
  evaluate-generation    Evaluate answer structure and citations
  evaluate-groundedness  Evaluate evidence support using NLI
  help                   Show this message

Options (before command):
  --gpu DEVICES          Set CUDA_VISIBLE_DEVICES (e.g. 3 or 0,1,2,3)
  --queries FILE        Run all stages for this raw query JSON
  --run-name NAME       Override output filename prefix
  --reuse-index         Skip publication preprocessing and indexing
  --skip-qrels          Skip retrieval evaluation (requires query preprocessing support)
  -h, --help             Show this message

Examples:
  ./run.sh --gpu 3 --queries ../../dataset/CheckThat/final_en_test.json --reuse-index
  ./run.sh preprocess --help
  ./run.sh --gpu 0,1,2,3 index --index_name checkthat_colbertv2
  ./run.sh --gpu 3 search --query_maxlen 64 --candidate_k 50 --k 5
  ./run.sh --gpu 3 generate --sample_size 5

Python scripts also accept their filenames as commands.
All arguments after the command are passed directly to Python.
Automatically activates colbert310 and deactivates it on exit.
Override the environment with CONDA_ENV_NAME or Conda executable with CONDA_EXE.
All stages run in the script directory. Existing outputs may be overwritten.
HELP
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --queries|--run-name)
            if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then echo "Error: $1 requires a value." >&2; exit 2; fi
            if [[ "$1" == --queries ]]; then query_file="$2"; else run_name="$2"; fi
            shift 2 ;;
        --reuse-index) reuse_index=1; shift ;;
        --skip-qrels) skip_qrels=1; shift ;;
        --gpu)
            if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
                echo 'Error: --gpu requires a GPU ID or comma-separated IDs.' >&2
                exit 2
            fi
            export CUDA_VISIBLE_DEVICES="$2"
            shift 2
            ;;
        -h|--help|help) usage; exit 0 ;;
        *) break ;;
    esac
done

command="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command" in
    all)
        if [[ $# -ne 0 ]]; then echo "Error: all accepts no script arguments." >&2; exit 2; fi
        ;;
    preprocess|preprocess.py) script=preprocess.py ;;
    preprocess-queries|preprocess_queries|preprocess_queries.py) script=preprocess_queries.py ;;
    index|index.py) script=index.py ;;
    search|search.py) script=search.py ;;
    evaluate|evaluate.py) script=evaluate.py ;;
    evidence|evidence.py) script=evidence.py ;;
    generate|generate.py) script=generate.py ;;
    evaluate-generation|evaluate_generation|evaluate_generation.py) script=evaluate_generation.py ;;
    evaluate-groundedness|evaluate_groundedness|evaluate_groundedness.py) script=evaluate_groundedness.py ;;
    *) printf 'Error: Unknown command: %s\n' "$command" >&2; usage >&2; exit 2 ;;
esac

if [[ "$command" != all && ( -n "$query_file" || -n "$run_name" || "$reuse_index" == 1 || "$skip_qrels" == 1 ) ]]; then
    echo 'Error: pipeline options require the all command.' >&2; exit 2
fi
if [[ -n "$query_file" ]]; then
    if [[ "$query_file" != /* ]]; then query_file="$PWD/$query_file"; fi
    if [[ ! -f "$query_file" ]]; then printf 'Error: Query file not found: %s\n' "$query_file" >&2; exit 2; fi
    run_name="${run_name:-$(basename -- "$query_file" .json)}"
    if [[ ! "$run_name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then echo 'Error: Invalid run name.' >&2; exit 2; fi
elif [[ -n "$run_name" || "$skip_qrels" == 1 ]]; then
    echo 'Error: --run-name and --skip-qrels require --queries.' >&2; exit 2
fi
cd -- "$SCRIPT_DIR"

CONDA_ENV_NAME="${CONDA_ENV_NAME:-colbert310}"
conda_bin="${CONDA_EXE:-}"
if [[ -z "$conda_bin" ]]; then
    conda_bin="$(type -P conda || true)"
fi
if [[ -z "$conda_bin" ]]; then
    echo 'Error: Conda not found. Set CONDA_EXE to its executable path.' >&2
    exit 1
fi

activated=0
cleanup() {
    local status=$?
    trap - EXIT
    if [[ "$activated" == 1 ]]; then
        set +u
        if ! conda deactivate; then
            echo 'Warning: Conda deactivation failed.' >&2
            if [[ "$status" == 0 ]]; then status=1; fi
        fi
        echo "Conda environment cleanup finished." >&2
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Check whether the required Conda environment exists.
if ! "$conda_bin" env list | awk '{print $1}' | grep -qx "$CONDA_ENV_NAME"; then
    echo "Error: Conda environment '$CONDA_ENV_NAME' does not exist."
    echo "Create the environment using:"
    echo "conda env create -f ../../environment.yml"
    exit 1
fi

# Conda hooks may reference unset shell variables (e.g. PS1).
set +u
conda_hook="$("$conda_bin" shell.bash hook)"
eval "$conda_hook"
conda activate "$CONDA_ENV_NAME"
activated=1
set -u

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    printf 'Error: Python executable not found: %s\n' "$PYTHON_BIN" >&2
    exit 1
fi

run_stage() {
    local script="$1"
    shift
    if [[ ! -f "$script" ]]; then
        printf 'Error: Script not found: %s/%s\n' "$SCRIPT_DIR" "$script" >&2
        return 1
    fi
    printf 'Running: %q %q' "$PYTHON_BIN" "$script" >&2
    if [[ $# -gt 0 ]]; then printf ' %q' "$@" >&2; fi
    printf '\n' >&2
    "$PYTHON_BIN" "$script" "$@"
}

if [[ "$command" == all ]]; then
    stages=(preprocess.py preprocess_queries.py index.py search.py evaluate.py evidence.py generate.py evaluate_generation.py evaluate_groundedness.py)
    for stage in "${stages[@]}"; do
        if [[ ! -f "$stage" ]]; then
            printf 'Error: Missing pipeline script: %s\n' "$stage" >&2
            exit 1
        fi
    done
    if [[ -n "$query_file" ]]; then
        queries="data/${run_name}_queries.json"
        qrels="data/${run_name}_qrels.tsv"
        retrieval="Retrieval Results/${run_name}_colbert.tsv"
        evidence="Evidence Results/${run_name}_evidence.json"
        answers="Generation Results/${run_name}_answers.json"
        if [[ "$reuse_index" == 0 ]]; then run_stage preprocess.py; fi
        run_stage preprocess_queries.py --query_path "$query_file" --queries_output "$queries" --qrels_output "$qrels"
        if [[ "$reuse_index" == 0 ]]; then run_stage index.py; fi
        run_stage search.py --query_path "$queries" --output_path "$retrieval"
        if [[ "$skip_qrels" == 0 ]]; then
            run_stage evaluate.py --qrels "$qrels" --run "$retrieval"
        fi
        run_stage evidence.py --query_path "$queries" --output_path "$evidence"
        run_stage generate.py --evidence_path "$evidence" --output_path "$answers"
        run_stage evaluate_generation.py --answer_path "$answers" --output_path "Evaluation Results/${run_name}_evaluation.json"
        run_stage evaluate_groundedness.py --answer_path "$answers" --output_path "Groundedness Results/${run_name}_groundedness.json"
    else
        for stage in "${stages[@]}"; do
            if [[ "$reuse_index" == 1 && ( "$stage" == preprocess.py || "$stage" == index.py ) ]]; then continue; fi
            run_stage "$stage"
        done
    fi
    echo 'All pipeline stages completed successfully.'
else
    run_stage "$script" "$@"
fi
