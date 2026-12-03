#!/usr/bin/env bash
set -eu
host=$1
nvcc=$2
if [[ -z ${NVCC_WRAPPER_DEFAULT_COMPILER:-} || -z ${CUDA_ROOT:-} ||
      $(realpath -- "$NVCC_WRAPPER_DEFAULT_COMPILER") != "$host" ||
      $(realpath -- "$CUDA_ROOT/bin/nvcc") != "$nvcc" ]]; then
    echo "Nexora CUDA host compiler or CUDA_ROOT changed since configuration" >&2
    exit 1
fi
prepend=$(printf %s "${NVCC_PREPEND_FLAGS:-}" | sha256sum)
append=$(printf %s "${NVCC_APPEND_FLAGS:-}" | sha256sum)
if [[ ${prepend%% *} != "$3" || ${append%% *} != "$4" ]]; then
    echo "Nexora NVCC flags changed since configuration" >&2
    exit 1
fi
shift 4
exec "$@"
