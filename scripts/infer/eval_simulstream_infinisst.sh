#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --gres=gpu:L40S:1
#SBATCH --partition=array
#SBATCH --time=2-00:00:00
#SBATCH -e slurm_logs/%A-%a.err
#SBATCH -o slurm_logs/%A-%a.out

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/infer/eval_simulstream_infinisst.sh <src_lang> <tgt_lang> [device] [eval_data_name] [output_name]

Examples:
  LLAMA_PATH=ckpts/llama-3.1-8b-instruct-hf \
  bash scripts/infer/eval_simulstream_infinisst.sh en zh 0

  LATENCY_MULTIPLIERS="1 2 3 4" \
  bash scripts/infer/eval_simulstream_infinisst.sh en de cuda:0 stream_eval_acl acl

Environment overrides:
  VENV=.venv
  W2V2_PATH=ckpts/wav2vec/wav2_vec_vox_960h_pl.pt
  CHECKPOINT_PATH=ckpts/en-zh/pytorch_model.bin
  EVAL_ROOT=data/evaluation_data
  EXP_ROOT=exp_results/simulstream/infinisst
  LATENCY_MULTIPLIERS="1 2 3 4"
  LATENCY_MULTIPLIER=1
  BEAM=4
  MAX_LLM_CACHE_SIZE=1000
  MIN_START_SEC=0
EOF
}

if [[ $# -lt 2 ]]; then
    usage
    exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_PATH=$(cd "${SCRIPT_DIR}/../.." && pwd)

src_lang=$1
tgt_lang=$2
device_arg=${3:-${CUDA_VISIBLE_DEVICES:-0}}
eval_data_name=${4:-stream_eval_acl}
output_name=${5:-}

venv=${VENV:-${ROOT_PATH}/.venv}
python_bin=${PYTHON:-${venv}/bin/python}
simulstream_bin=${SIMULSTREAM_BIN:-${venv}/bin/simulstream_inference}

# Keep PyTorch bundled CUDA 12.4 libraries ahead of cluster-provided CUDA libs.
nvidia_site_packages=${venv}/lib/python3.10/site-packages/nvidia
if [[ -d "${nvidia_site_packages}" ]]; then
    cuda_lib_path="${nvidia_site_packages}/nvjitlink/lib:${nvidia_site_packages}/cusparse/lib:${nvidia_site_packages}/cusolver/lib:${nvidia_site_packages}/cublas/lib:${nvidia_site_packages}/cuda_runtime/lib:${nvidia_site_packages}/cuda_nvrtc/lib:${nvidia_site_packages}/cuda_cupti/lib:${nvidia_site_packages}/cudnn/lib:${nvidia_site_packages}/cufft/lib:${nvidia_site_packages}/curand/lib:${nvidia_site_packages}/nccl/lib:${nvidia_site_packages}/nvtx/lib"
    export LD_LIBRARY_PATH=${cuda_lib_path}:${LD_LIBRARY_PATH:-}
fi

eval_root=${EVAL_ROOT:-${ROOT_PATH}/data/evaluation_data}
eval_data_path=${eval_root}/${src_lang}-${tgt_lang}/${eval_data_name}
wav_list=${eval_data_path}/src.txt
target_segments=${eval_data_path}/tgt_segments.txt

checkpoint_path=${CHECKPOINT_PATH:-${ROOT_PATH}/ckpts/${src_lang}-${tgt_lang}/pytorch_model.bin}
llama_path=${LLAMA_PATH:-${ROOT_PATH}/ckpts/llama-3.1-8b-instruct-hf}
w2v2_path=${W2V2_PATH:-${ROOT_PATH}/ckpts/wav2vec/wav2_vec_vox_960h_pl.pt}
w2v2_type=${W2V2_TYPE:-w2v2}
ctc_finetuned=${CTC_FINETUNED:-True}

case "${device_arg}" in
    cpu|cuda|cuda:*)
        runtime_device=${device_arg}
        ;;
    *)
        export CUDA_VISIBLE_DEVICES=${device_arg}
        runtime_device=cuda
        ;;
esac

case "${tgt_lang}" in
    zh|zh-cn|zh-tw)
        target_language=${TARGET_LANGUAGE:-Chinese}
        latency_unit=${LATENCY_UNIT:-char}
        ;;
    ja)
        target_language=${TARGET_LANGUAGE:-Japanese}
        latency_unit=${LATENCY_UNIT:-char}
        ;;
    de)
        target_language=${TARGET_LANGUAGE:-German}
        latency_unit=${LATENCY_UNIT:-word}
        ;;
    es)
        target_language=${TARGET_LANGUAGE:-Spanish}
        latency_unit=${LATENCY_UNIT:-word}
        ;;
    *)
        target_language=${TARGET_LANGUAGE:-${tgt_lang}}
        latency_unit=${LATENCY_UNIT:-word}
        ;;
esac

source_language=${SOURCE_LANGUAGE:-English}

chunk_size=0.96

if [[ -n "${LATENCY_MULTIPLIERS:-}" ]]; then
    read -r -a latency_multipliers <<< "${LATENCY_MULTIPLIERS}"
elif [[ -n "${LATENCY_MULTIPLIER:-}" ]]; then
    latency_multipliers=("${LATENCY_MULTIPLIER}")
else
    latency_multipliers=(1 2 3 4)
fi

beam=${BEAM:-4}
min_start_sec=${MIN_START_SEC:-0}
max_llm_cache_size=${MAX_LLM_CACHE_SIZE:-1000}
no_repeat_ngram_lookback=${NO_REPEAT_NGRAM_LOOKBACK:-100}
no_repeat_ngram_size=${NO_REPEAT_NGRAM_SIZE:-5}
repetition_penalty=${REPETITION_PENALTY:-1.2}
pseudo_batch_size=${PSEUDO_BATCH_SIZE:-1}
block_size=${BLOCK_SIZE:-48}
max_cache_size=${MAX_CACHE_SIZE:-576}
length_shrink_cfg=${LENGTH_SHRINK_CFG:-"[(1024,2,2)] * 2"}
xpos=${XPOS:-0}
rope=${ROPE:-1}
always_cache_system_prompt=${ALWAYS_CACHE_SYSTEM_PROMPT:-1}

exp_root=${EXP_ROOT:-${ROOT_PATH}/exp_results/simulstream/infinisst}
run_name=${output_name:-${eval_data_name}}

if [[ ! -x "${python_bin}" ]]; then
    echo "Missing Python executable: ${python_bin}" >&2
    exit 1
fi
if [[ ! -x "${simulstream_bin}" ]]; then
    echo "Missing simulstream_inference: ${simulstream_bin}" >&2
    echo "Install with: ${python_bin} -m pip install 'simulstream>=0.3.0'" >&2
    exit 1
fi
for required_file in "${wav_list}" "${target_segments}" "${checkpoint_path}" "${w2v2_path}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "Missing required file: ${required_file}" >&2
        exit 1
    fi
done

if [[ ! -d "${llama_path}" ]]; then
    echo "LLAMA_PATH does not exist or is not a directory: ${llama_path}" >&2
    exit 1
fi

export PYTHONPATH=${ROOT_PATH}:${PYTHONPATH:-}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/infinisst-matplotlib}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/infinisst-triton-cache}
mkdir -p "${MPLCONFIGDIR}"
mkdir -p "${TRITON_CACHE_DIR}"

prepare_runtime_wav_list() {
    local src_manifest=$1
    local dst_manifest=$2
    "${python_bin}" - "${src_manifest}" "${dst_manifest}" <<'PY'
import os
import sys
from pathlib import Path

src_manifest, dst_manifest = sys.argv[1:]
dst_path = Path(dst_manifest)
dst_path.parent.mkdir(parents=True, exist_ok=True)

with open(src_manifest, "r", encoding="utf-8") as f:
    wav_paths = [line.strip() for line in f if line.strip()]

if not wav_paths:
    raise SystemExit(f"No wav paths found in {src_manifest}")

base_dir = dst_path.parent
runtime_entries = []
missing = []
for wav_path in wav_paths:
    abs_path = Path(wav_path)
    if not abs_path.is_absolute():
        abs_path = Path(src_manifest).parent / abs_path
    abs_path = abs_path.resolve()
    if not abs_path.is_file():
        missing.append(str(abs_path))
    runtime_entries.append(os.path.relpath(abs_path, base_dir))

if missing:
    raise SystemExit("Missing wav file(s):\n" + "\n".join(missing[:20]))

with open(dst_path, "w", encoding="utf-8") as f:
    f.write("\n".join(runtime_entries) + "\n")
PY
}

write_processor_config() {
    local runtime_config=$1
    local chunk_size=$2
    local latency_multiplier=$3
    local source_segment_size
    local max_new_tokens

    source_segment_size=$("${python_bin}" - "${chunk_size}" <<'PY'
import sys
print(int(round(float(sys.argv[1]) * 1000)))
PY
)
    max_new_tokens=${MAX_NEW_TOKENS:-$((latency_multiplier * 10))}

    cat > "${runtime_config}" <<EOF
type: agents.simulstream_infinisst_wrapper.InfiniSSTSimulStreamWrapper
simuleval_agent: agents.infinisst.InfiniSST
speech_chunk_size: ${chunk_size}
latency_unit: ${latency_unit}
detokenizer_type: simuleval
device: ${runtime_device}
source_segment_size: ${source_segment_size}
source_lang: ${source_language}
target_lang: ${target_language}
min_start_sec: ${min_start_sec}
latency_multiplier: ${latency_multiplier}
max_latency_multiplier: ${MAX_LATENCY_MULTIPLIER:-4}
model_name: ${llama_path}
state_dict_path: ${checkpoint_path}
w2v2_path: ${w2v2_path}
w2v2_type: ${w2v2_type}
ctc_finetuned: ${ctc_finetuned}
length_shrink_cfg: "${length_shrink_cfg}"
block_size: ${block_size}
max_cache_size: ${max_cache_size}
xpos: ${xpos}
rope: ${rope}
max_llm_cache_size: ${max_llm_cache_size}
beam: ${beam}
no_repeat_ngram_lookback: ${no_repeat_ngram_lookback}
no_repeat_ngram_size: ${no_repeat_ngram_size}
repetition_penalty: ${repetition_penalty}
max_new_tokens: ${max_new_tokens}
max_len_a: ${MAX_LEN_A:-5}
max_len_b: ${MAX_LEN_B:-20}
do_sample: ${DO_SAMPLE:-false}
top_p: ${TOP_P:-1.0}
top_k: ${TOP_K:-0}
epsilon_cutoff: ${EPSILON_CUTOFF:-0.0}
temperature: ${TEMPERATURE:-1.0}
pseudo_batch_size: ${pseudo_batch_size}
suppress_non_language: ${SUPPRESS_NON_LANGUAGE:-false}
dpo_sampling: false
output_file: ${ROOT_PATH}/translations.json
EOF

    if [[ "${always_cache_system_prompt}" == "1" || "${always_cache_system_prompt}" == "true" || "${always_cache_system_prompt}" == "True" ]]; then
        cat >> "${runtime_config}" <<'EOF'
always_cache_system_prompt: true
EOF
    else
        cat >> "${runtime_config}" <<'EOF'
always_cache_system_prompt: false
EOF
    fi
}

for latency_multiplier in "${latency_multipliers[@]}"; do
    chunk_label=${chunk_size//./p}
        out_path=${exp_root}/${src_lang}-${tgt_lang}/${run_name}/lm${latency_multiplier}_chunk${chunk_label}_beam${beam}
        mkdir -p "${out_path}"

        runtime_config=${out_path}/processor.yaml
        runtime_wav_list=${out_path}/wav_list.txt
        metrics_log=${out_path}/metrics.jsonl

        prepare_runtime_wav_list "${wav_list}" "${runtime_wav_list}"
        write_processor_config "${runtime_config}" "${chunk_size}" "${latency_multiplier}"

        echo "------------------------------------------------"
        echo "SimulStream InfiniSST evaluation"
        echo "src=${src_lang}, tgt=${tgt_lang}, device=${runtime_device}"
        echo "eval_data=${eval_data_path}"
        echo "chunk=${chunk_size}s, latency_multiplier=${latency_multiplier}, beam=${beam}"
        echo "checkpoint=${checkpoint_path}"
        echo "config=${runtime_config}"
        echo "wav_list=${runtime_wav_list}"
        echo "metrics=${metrics_log}"

        : > "${metrics_log}"

        "${simulstream_bin}" \
            --speech-processor-config "${runtime_config}" \
            --wav-list-file "${runtime_wav_list}" \
            --tgt-lang "${tgt_lang}" \
            --src-lang "${src_lang}" \
            --metrics-log-file "${metrics_log}"

        if [[ ! -s "${metrics_log}" ]]; then
            echo "Inference did not create a non-empty metrics log: ${metrics_log}" >&2
            exit 1
        fi

        "${python_bin}" - "${metrics_log}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
tmp_path = path.with_suffix(path.suffix + ".tmp")

with path.open("r", encoding="utf-8") as src, tmp_path.open("w", encoding="utf-8") as dst:
    for line in src:
        if not line.strip():
            continue
        dst.write(json.dumps(json.loads(line), ensure_ascii=False) + "\n")

tmp_path.replace(path)
PY

        echo "Done: ${metrics_log}"
done
