#!/bin/sh
# Records one cold run of one benchmark with nsys and writes its text summary.
set -eu

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: $0 <benchmark> [n]   (names: build/vector_add --list)" >&2
    exit 2
fi
benchmark=$1
n=${2:-1048576}

cd "$(dirname "$0")/.."
name=${benchmark}_n${n}
mkdir -p results/profiles/raw results/profiles/summaries
nsys profile --force-overwrite=true -o "results/profiles/raw/$name.nsys-rep" \
    build/vector_add --benchmark "$benchmark" --axis "n=$n" --profile
nsys stats --force-export=true "results/profiles/raw/$name.nsys-rep" > "results/profiles/summaries/$name.nsys.txt"
