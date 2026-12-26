# sum: worklog

## Setup

- **Question:** how fast can one GPU sum n 32-bit ints already on the device?
- **Timed scope:** the kernel alone, no copies. Same for every variant.
- **Workload:** `x[i] = i % 251`, n = 2^16, 2^20, 2^24. Same for every variant.
- **Machine:** NVIDIA GeForce RTX 4060 Laptop GPU.
- **Bound:** memory bandwidth. ncu measured 248 GB/s at 96.8% of peak, so
  reading the 67 MB input once takes about 270 us at best.

## Layout

| Path                    | Holds                              | Edit when     |
| ----------------------- | ---------------------------------- | ------------- |
| `kernels/NN_name.cu`    | one variant: kernel + launcher     | new idea      |
| `kernels/interface.hpp` | launcher type and declarations     | new variant   |
| `harness/benchmark.cu`  | workload, timed scope, axes, check | new variant   |
| `harness/profile.sh`    | one nsys or ncu run                | rarely        |
| `results/benchmarks/`   | how fast: csv, all kernels and n   | generated     |
| `results/profiles/`     | why: one summary per profiled run  | generated     |
| `NOTES.md`              | reasoning from variant to variant  | every variant |

    cmake -B build && cmake --build build
    cmake --build build --target benchmarks
    harness/profile.sh nsys atomic
    harness/profile.sh ncu atomic 2^24

## Variants

Write the prediction before running anything.

### 01 atomic (baseline)

- **Prediction:** slowest. Every thread does an atomic add to one address in
  global memory, so there is heavy contention on the total.
- **Measured:** 7,756 us at n = 2^24 (33.7 us at 2^16).
- **Profile:** compute throughput 3.8%, memory throughput 6.4%, No Eligible
  99.55%. About 2,100 warp cycles per issued instruction.
- **Conclusion:** prediction held. Contention shows up as stalled warps and
  idle hardware, not busy hardware: a warp waiting on its atomic add issues
  nothing, and the adds to one address go through one at a time.
- **Next:** cut the number of atomic adds to the global total.

### 02 block_total

- **Change:** one atomic add per block instead of per element.
- **Prediction:** 2x to 256x faster than 01 at the largest n, expected well
  above 2x.
  - Atomic adds to the global total drop by 256x (one per block). The n reads
    of the input from global memory stay the same in both variants.
  - 2x is the floor: a read costs the same as an atomic add.
  - 256x is the ceiling: reads are free next to atomic adds.
  - Why above 2x: an atomic add is a read plus a write, and they all hit one
    address so they go one at a time. Reads run concurrently and may be
    coalesced.
  - Unsure: whether adding within a block's shared memory is also faster.
  - Profile prediction (made after seeing 01's profile, before running 02's):
    No Eligible drops from 99.55% to somewhere in 30-60%. Warps still wait on
    the loads from global memory, but the adds into `partial` are independent,
    so they are not held up by contention.
- **Measured:** 543 us at n = 2^24, 14.3x faster than 01 (5.4x at 2^16).
  - The ratio shrinks at small n because of a fixed cost of about 4 us per
    launch, the same in every variant. The model only counted per-element
    costs.
- **Profile:** compute and memory throughput both 91.46%, and both are Mem
  Pipes Busy (the SM's load-store pipe). Mem Busy 51.5%, DRAM throughput
  41%. No Eligible 72.36%. Only 17.5 of 31.6 active threads per warp execute
  each instruction, because of the `if` in the fold.
- **Conclusion:**
  - Speedup: inside the 2x-256x range, toward the low end.
  - No Eligible: missed (predicted 30-60%).
  - The reason given for the leftover waiting, loads from global memory, did
    not hold. Global memory has room. The limit is the shared memory work of
    the fold, plus the barrier, which this report cannot separate out.
  - Answer to the open question: adding in shared memory is not free. It
    became the bottleneck.
- **Next:** do less shared memory work per element.

### 03 multi_element

- **Change:** 16 elements per thread, so 16x fewer blocks.
- **Prediction:** a little faster than 02 at the largest n, under 3x.
  - Each thread sums its 16 elements in a register first, so 16x fewer values
    go through shared memory.
  - Why only a little: global memory is the dominant cost, and that is
    unchanged. The shared memory work moved into registers is a small part
    of the total time.
  - Profile prediction (made after seeing 02's profile, before running 03's):
    Mem Busy ends up higher than Mem Pipes Busy (02 had 51% vs 91%). Shared
    memory traffic per element drops 16x, so Mem Pipes Busy falls; the reads
    from global memory are unchanged.
  - No Eligible falls from 72.36% to somewhere in 40-65%. Why it stays well
    above 0: the work is simple and every thread does the same thing, so
    compute and memory are not balanced, and warps end up waiting on memory.
- **Measured:** 372 us at n = 2^24, 1.46x faster than 02 (1.07x at 2^16).
- **Profile:** memory throughput 96.82%, which is Max Bandwidth and DRAM
  throughput: 248 GB/s out of the GPU's RAM. Mem Busy 13%, Mem Pipes Busy
  21%, compute throughput 21%. No Eligible 92.26%. Warps wait on a global
  memory load for about 138 of every 150 cycles. L2 hit rate 0.3%.
- **Conclusion:**
  - Speedup: prediction held (a little faster, under 3x).
  - Mem Busy vs Mem Pipes Busy: missed. Both fell; the high figure is Max
    Bandwidth. The memory units have capacity to spare and the path out of
    the GPU's RAM is the limit.
  - No Eligible: missed (predicted 40-65%), and it went up. Removing the
    fold removed the instructions that kept warps eligible. No Eligible is a
    share of the time, not a cost: it rose while the kernel got faster.
  - The global memory hypothesis holds for this variant.
  - The reads were coalesced in all three variants (128 bytes per warp per
    load). What changed between variants is the work after the read.
- **Next:** stop. The kernel is at the memory bound: 67 MB at 248 GB/s is
  about 270 us, and ncu's Duration is 276 us. A sum must read every byte
  once, so nothing is left inside the kernel.
