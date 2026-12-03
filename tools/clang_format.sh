#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
sources=('*.c' '*.cc' '*.cpp' '*.cxx' '*.h' '*.hh' '*.hpp' '*.hxx' '*.cu' '*.cuh'
         ':(exclude)third_party/**')

flags=(--dry-run --Werror)
if [[ $# -eq 1 && $1 == --staged ]]; then
    temp_dir=$(mktemp -d)
    trap 'rm -rf "$temp_dir"' EXIT
    git diff --cached --name-only --diff-filter=ACMRT -z -- "${sources[@]}" > "$temp_dir/files"
    [[ -s "$temp_dir/files" ]] || exit 0
    git cat-file blob :.clang-format > "$temp_dir/.clang-format"
    while IFS= read -r -d '' file; do
        git cat-file blob ":$file" |
            clang-format --style="file:$temp_dir/.clang-format" --assume-filename="$file" "${flags[@]}"
    done < "$temp_dir/files"
    exit 0
elif [[ $# -eq 1 && $1 == --fix ]]; then
    flags=(-i)
elif [[ $# -ne 0 ]]; then
    echo "Usage: bash tools/clang_format.sh [--fix|--staged]" >&2
    exit 2
fi

git ls-files -z -- "${sources[@]}" |
    xargs -0 clang-format --style=file "${flags[@]}" --
