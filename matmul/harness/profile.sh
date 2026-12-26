#!/bin/sh
# Records one cold run of one kernel at one size, then prints a text summary
# and saves it under results/profiles/summaries.
#   nsys: where the time goes across the whole program (API calls, copies, kernels)
#   ncu:  why one kernel takes the time it does (per-kernel hardware metrics)
set -eu

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    echo "usage: $0 <nsys|ncu> <kernel> [n]   (n: 1024 or 2^10; kernels: build/matmul --list)" >&2
    exit 2
fi
tool=$1
kernel=$2
n=${3:-2^10}

# n may be written as a power of two, e.g. 2^11.
case $n in
2^*) n=$((1 << ${n#2^})) ;;
esac

cd "$(dirname "$0")/.."

# Check everything the run needs up front, so it cannot fail halfway.
fail() {
    echo "$0: $1" >&2
    exit 1
}
case $tool in
nsys) package=nsight-systems ;;
ncu) package=nsight-compute ;;
*) fail "unknown tool: $tool (expected nsys or ncu)" ;;
esac
command -v "$tool" > /dev/null || fail "$tool not found; install it with: sudo pacman -S $package"
[ -x build/matmul ] || fail "build/matmul not found; build it with: cmake -B build && cmake --build build"
if [ "$tool" = ncu ] && [ "$(id -u)" -ne 0 ] &&
    grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params 2> /dev/null; then
    fail "GPU counters are admin-only; rerun with sudo, or set NVreg_RestrictProfilingToAdminUsers=0 and reboot"
fi

name=${kernel}_n${n}
raw=results/profiles/raw
summaries=results/profiles/summaries
mkdir -p "$raw" "$summaries"

run_one() {
    "$@" build/matmul --benchmark matmul --axis "kernel=$kernel" --axis "n=$n" --profile
}

case $tool in
nsys)
    run_one nsys profile --force-overwrite=true -o "$raw/$name.nsys-rep"
    nsys stats --force-export=true "$raw/$name.nsys-rep" | tee "$summaries/$name.nsys.txt"
    printf 'open in the UI:\n%s\n' "nsys-ui $PWD/$raw/$name.nsys-rep"
    ;;
ncu)
    # --kernel-name keeps the report to our kernel, leaving out the driver's memset.
    # --import-source stores the source files in the report, for its Source page.
    run_one ncu --set full --import-source yes --kernel-name "regex:^matmul_" \
        --force-overwrite -o "$raw/$name"
    # ncu picks the extension itself: .ncu-rep, or .ncu-repz when compressed.
    set -- "$raw/$name".ncu-rep*
    ncu --import "$1" --page details | tee "$summaries/$name.ncu.txt"
    printf 'open in the UI:\n%s\n' "ncu-ui $PWD/$1"
    ;;
esac
