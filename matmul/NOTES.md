# matmul: worklog

## Setup

- **Question:** how fast can one GPU multiply two n by n float matrices
  already on the device?
- **Timed scope:** the kernel alone, no copies. Same for every variant.
- **Workload:** small whole numbers that vary by position, so the product is
  exact in floats. n = 2^8, 2^10, 2^11. Same for every variant.
- **Machine:** NVIDIA GeForce RTX 4060 Laptop GPU.
- **Bound:**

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
    harness/profile.sh nsys naive
    harness/profile.sh ncu overlap_16loaders 2^11

## Variants

One variant at a time. The next variant is not written until the last
one's profile says what to try. Write the prediction before running anything.

### 01 naive (baseline)

- **Prediction:** time grows about 8x from n = 2^10 to n = 2^11.
  - Arithmetic is n^3, so 8x.
  - Reads from global memory are also n^3, so 8x: n^2 threads, each reading
    2n elements. The footprint is only n^2 (4x), but that is not what the
    kernel pays for.
  - Nothing crosses blocks (no atomic adds, no shared memory), so there is
    no per-block cost that would pull it under 8x.
  - Unsure: caches. Every element is read n times, so caching matters. At
    the larger n each thread reads twice as much and the caches stay the
    same size, which could push it over 8x. Not expected to.
  - Profile prediction (made after the benchmark, before the profile):
    L2 hit rate is low, about 0.5%, at n = 2^11.
    - The flat rate across sizes means the reads either hit cache at every
      size or miss at every size. The benchmark cannot tell which; the hit
      rate can.
    - Ceiling is (n - 1) / n: every element is read n times.
    - Why low anyway: a warp's 32 reads are merged into one request before
      the cache is asked, so sharing inside a warp shows up as fewer
      requests, not as hits. Hits can only come from a different warp
      wanting the same data.
    - A warp covers neighbouring cells, so its reads are already bundled,
      which leaves less for other warps to overlap with. Some overlap is
      expected between warps stacked vertically.
  - Memory throughput is higher than compute throughput.
    - The kernel does about as many operations as loads: 2 operations per
      2 floats read. That is far fewer operations per byte than the ridge
      point, so it sits on the memory-bound side of the roofline.
    - Ridge point not worked out for this card yet (goes with the bound).
  - No Eligible is 50-85%. Warps wait on memory loads, since the kernel is
    memory bound, but not all of the time.
- **Measured:** 19.6 ms at n = 2^11, 8.01x the 2.45 ms at n = 2^10 (41.9 us
  at 2^8). Noise is about 1%, so 8.01x is 8x.
  - Rate: 877 GFLOP/s (billion floating point operations per second) at
    both larger sizes, 800 at 2^8.
- **Profile:** at n = 2^11.
  - Compute and memory throughput both 99.08%. Both are Mem Pipes Busy (the
    SM's load-store pipe), the same shared figure as sum variant 2. The FMA
    pipe, which does the arithmetic, is at 27%.
  - Almost nothing reaches the GPU's RAM: DRAM throughput 0.78% (2 GB/s).
    L1 hit rate 86.7%. L2 hit rate reads 101%, taken as about 100% (ncu
    collects hits and lookups in different passes).
  - No Eligible 71.6%. A warp waits 28 of every 42 cycles for room in the
    queue of global memory loads.
  - Global loads use 18 of the 32 bytes in each sector they fetch.
  - 6% of the card's peak float rate.
- **Conclusion:** the limit is the load-store unit. It is constantly full,
  because every operand is its own load from global memory.
  - Timing: held (8.01x).
  - L2 hit rate: missed, in the opposite direction (about 100%, predicted
    0.5%). L2 holds both inputs for the whole run: 34 MB came out of RAM in
    total, which is a and b once each. L1 is the cache that evicts: 4.65 GB
    went from L2 into L1, at an L1 hit rate of 87%.
  - Memory above compute throughput: cannot be read from those two rows,
    since both report the load-store pipe. The kernel is limited by memory
    work inside the SM, not by memory bandwidth: RAM is at 0.78%.
  - No Eligible: the number held (71.6%); the reason needed sharpening.
    Warps are not waiting for data to arrive. They are waiting for room in
    the queue of global loads (the LG throttle stall).
  - Arithmetic has room: the FMA pipe is at 27%, and the kernel reaches 6%
    of the card's peak float rate.
- **Next:** stop loading every operand from global memory. There are only
  n^2 values but n^3 loads, so load each value once per block into shared
  memory and compute from there.

### 02 shared

- **Change:** each block loads from global memory once, into shared
  memory, and computes from there, in rounds of x steps of k: load,
  barrier, x multiply-adds per thread, barrier.
  - Why rounds: whole rows and columns do not fit. A 16 by 16 block would
    need 32n floats, 256 KB at n = 2^11, against about 48 KB per block.
    Shrinking the block to fit gives the sharing back. Holding only x
    steps of k at a time keeps it a fixed size, whatever n is.
  - Block shape: 32 across by 24 down. 32 across makes each warp one row
    of the block. 24 down lets two blocks fill the 48 warps of an SM
    (32 by 32 would seat one block and leave a third of the SM empty).
  - Global loads per multiply-add: 56 values feed 768 threads each step,
    so about 0.07, down from 2. x cancels out of this ratio.
  - x only sets how far apart the barriers are. Shared memory per block is
    224 bytes times x. Its cost is unknown, so it is measured: x = 1, 8,
    32, 128 (kernels `shared_1` to `shared_128`). Only `shared_128` is
    kept in the benchmark; the other three were removed once measured,
    and their times are in the table below.
- **Prediction:** the best of the four is 2x to 4x faster than naive at
  n = 2^11.
  - Global side: about 3.4 multiply-adds per byte loaded from global
    memory, up from 1 per 8 bytes in naive.
  - But each multiply-add still does two loads, now from shared memory,
    and those go through the same load-store unit. So the load-store unit
    stays near 100%.
  - The bet, between two hypotheses:
    - (chosen) The limit in naive was the queue for global loads, which
      shared loads skip. Evidence: the top stall was LG throttle, and LG
      is local and global only.
    - (other) The limit is the load-store unit itself, and shared loads
      fill it just the same. Evidence: sum variant 2 had that pipe at 91%
      from shared memory work alone. If this is the case, little speedup.
  - Ranking: `shared_128` is fastest. Not sure of it: a middle value is
    often the best one.
  - Held from the design discussion: a barrier every step (x = 1) costs a
    small multiple of the time without barriers.
  - Profile prediction for `shared_128` (made after the benchmark, before
    the profile): the top stall reason is LG throttle again, or a shared
    memory equivalent of it if one exists. Not sure which.
    - After the benchmark the lean moved to the other hypothesis (the
      load-store unit itself). The global queue is still possible if the
      shared memory path happens to be about as slow as that queue was.
    - x is spent: 128 to 210 would save about 0.25 ms of 13. The 12.5 ms
      that does not depend on x is what the profile is for.
- **Measured:** at n = 2^11, against naive at 19.9 ms:

  | Kernel       | Time    | Speedup |
  | ------------ | ------- | ------- |
  | `shared_1`   | 94.3 ms | 0.21x   |
  | `shared_8`   | 22.5 ms | 0.88x   |
  | `shared_32`  | 14.4 ms | 1.38x   |
  | `shared_128` | 13.2 ms | 1.51x   |

  - Best rate: 1,303 GFLOP/s, up from 865.
  - Nearly the same ratios at n = 2^10. At 2^8 the best is 1.15x.
  - The four times fit 12.5 ms + 82 ms / x: a fixed part, plus a part
    per round. So x is nearly used up. No x gets below about 12.5 ms.
- **Profile:** `shared_128` at n = 2^11, with naive's value in brackets.
  - Compute and memory throughput both 96.92% (99.08%). Both are still
    Mem Pipes Busy, the load-store pipe.
  - Top stall is MIO throttle (was LG throttle): a warp waits 24 of every
    37 cycles for room in the queue that shared memory loads go through.
    Barrier and not-selected stalls are also present, smaller.
  - No Eligible 67.9% (71.6%).
  - Memory chart: about 20x more traffic read from shared memory than
    from global memory.
  - L1 hit rate 0.02% (86.7%). L2 hit rate 98.6%. DRAM throughput 1.08%.
  - FMA and ALU bars are more even than in naive.
  - Executed instructions 998 million (1,231 million).
  - 9% of the card's peak float rate (6%).
  - Occupancy: 2 blocks per SM, by warps, registers and shared memory
    alike. Shared memory per block 28.7 KB.
- **Conclusion:** everything still goes through the load-store unit. It
  is the limit itself, not the queue for global loads.
  - The bet (global-only queue) did not hold. Had shared loads got round
    the limit, the load-store pipe would have room. It is at 97%.
  - What moved is where warps wait: from the queue for global loads (LG
    throttle) to the queue for shared loads (MIO throttle). Each
    multiply-add still does two loads, now from shared memory.
  - Speedup: missed (1.51x, predicted 2x to 4x). The gain that is there
    comes from fewer reads of global memory and less traffic between L1
    and L2, set against some cost for the barriers.
  - Load-store unit stays near 100%: held.
  - `shared_128` fastest: held. A barrier every step costs 7x, more than
    a small multiple.
  - Profile prediction: it was the shared memory equivalent, MIO throttle.
  - The L1 hit rate of 0.02% is not a problem. Only global loads go
    through L1, and a block now asks for each value once, so there is
    nothing to hit.
- **Next:** get more multiply-adds out of each load. Sharing a value
  between threads costs a load every time, because it goes through
  shared memory. Reusing a value inside one thread is free, because it
  sits in a register. So give each thread more than one cell of c.

### 03 thread_patch

- **Change:** each thread owns a 4 by 4 patch of cells of c instead of
  one cell. On one step of k it loads 4 values of a and 4 of b from
  shared memory into registers, and does 16 multiply-adds with them.
  - Loads per multiply-add: 2 / p for a p by p patch, so 0.5, down from
    2. The same shape as 2 / s for the block, one level down.
  - Rejected first: have a thread own an input value and push it out to
    the cells it feeds. The loads halve, but the products for one cell
    come from different threads, so they have to meet in shared memory:
    a read and a write per product, three trips where there were two,
    and a race.
  - Why p = 4: a thread needs p^2 + 2p registers plus a handful, so
    about 30. An SM has about 65 thousand registers for 1,536 threads,
    so about 42 each before blocks stop fitting.
  - Block stays 32 by 24 threads, so it now covers 96 rows by 128
    columns and holds 224 floats per step of k, 4x variant 2.
  - x = 50, the most that fits in about 48 KB of shared memory. By the
    variant 2 formula that costs about 1 ms against x = 128. Kernel
    `patch_50`.
- **Prediction:** 2x to 4x faster than `shared_128` at n = 2^11, so
  between 3.3 and 6.6 ms.
  - More confident than last time: the pressure on the load-store unit
    is now relieved, since much of the work moves into registers.
  - Why under the full 4x: trips through the load-store unit per
    multiply-add fall 4x (2 to 0.5), which would give 4x if that pipe
    were the only limit. The delay from the barriers goes up, since x
    falls from 128 to 50 and there are more rounds.
  - Another part could fill up first: the multiply-add pipes (FMA Lite or
    FMA Heavy) might saturate. Thought doubtful.
  - At n = 2^8 the launch has only 6 blocks, so few of the 24 SMs get
    work. The change pays off only once the data is large enough.
- **Measured:** `patch_50` against the other two:

  | n    | naive   | `shared_128` | `patch_50` | vs shared | vs naive |
  | ---- | ------- | ------------ | ---------- | --------- | -------- |
  | 2^8  | 41.9 us | 36.4 us      | 43.1 us    | 0.85x     | 0.97x    |
  | 2^10 | 2.41 ms | 1.64 ms      | 0.52 ms    | 3.14x     | 4.63x    |
  | 2^11 | 19.3 ms | 12.9 ms      | 3.57 ms    | 3.61x     | 5.41x    |

  - Rate at n = 2^11: 4,807 GFLOP/s, up from 1,331.
  - Against the full 4x: 12.9 / 4 is 3.22 ms, so 3.57 is 0.35 ms short.
  - The barrier estimate used in the design and the prediction (82 / x,
    so 1.6 ms at x = 50) does not carry over from variant 2. That fit
    counted rounds across 5,504 blocks; this kernel has 352. Counted as
    block-rounds: 88 thousand in `shared_128`, 14 thousand here. At
    variant 2's cost per block-round that is about 0.1 ms, not 1.6.
  - Two readings of the 0.35 ms, for the profile to separate: gains
    beyond the 4x from loads, partly eaten by barriers; or barriers cost
    little and the 0.35 ms is something else.
- **Profile:** `patch_50` at n = 2^11, with `shared_128` in brackets.
  - Nothing is near full. Compute and memory throughput both 64.5%
    (96.9%), and both are still Mem Pipes Busy, the load-store pipe. It
    is still the highest pipe. FMA is at 39.5%.
  - Top stall is not selected, with a long tail of others (was MIO
    throttle).
  - No Eligible 40.9% (67.9%).
  - 36% of the card's peak float rate (9%).
  - Executed instructions 445 million (998 million).
  - Launch and occupancy:
    - Registers per thread: 64 (40).
    - Shared memory per block: 44.8 KB (28.7 KB).
    - Block limit by warps 2, by registers 1, by shared memory 1.
    - Achieved occupancy 49.8% (99.7%): 24 active warps per SM of 48.
  - Global stores use 8 of the 32 bytes in each sector they send.
- **Conclusion:** nothing is full any more, but only one block fits on
  an SM where the design packed for two, so half the warp seats are
  empty.
  - Speedup: held (3.61x, predicted 2x to 4x). The reason given for
    stopping short of 4x, more barrier delay, pointed the wrong way: the
    barrier count went down.
  - Multiply-add pipes saturating: doubtful was right. FMA is at 39.5%,
    and 36% of peak is exactly 4x the 9% of `shared_128`.
  - Smallest size: held. With 6 blocks it is slower than both others.
  - Register budget: missed. The floor of about 30 was what must be live
    at once; the compiler chose 64. One block needs 49 thousand of the
    65 thousand registers, so a second does not fit.
  - Shared memory also reports a limit of one block: 46 KB per block
    against 65.5 KB set aside. The driver picks that amount per kernel,
    so it may only be following the register limit. Not settled.
  - The 24 seated warps are busy; the cost is 24 empty seats. When the
    seated warps stall there is nobody else to run, which is the 41% No
    Eligible. Not selected as the top stall says issue slots are scarce
    part of the time, so the kernel is partly issue bound.
  - "Nothing is stressed" is not the same as healthy: at 36% of peak,
    about two thirds of the card's arithmetic is unused.
- **Next:** fill the empty seats: get two blocks onto each SM.

### 04 register_cap

- **Change:** the kernel of variant 3, unchanged, built so that two
  blocks fit on an SM. Kernel `capped_32`.
  - Registers: `kernels/04_register_cap.cu` is built with
    `--maxrregcount=40` (set in `CMakeLists.txt`), so a thread uses 40
    registers, not 64.
  - Why 40 and not 42: registers are handed out per warp in units of
    256, so 42 a thread rounds up to 48, and two blocks no longer fit.
    40 a thread is exactly 5 units a warp.
  - Shared memory: x = 32, not 50, so a block needs 28.7 KB. That is
    the amount `shared_128` used when two of its blocks fit.
  - Considered instead: a 32 by 32 block with no cap. It fills the
    register pool at 64 a thread but seats 32 warps of 48.
- **Checked before running** (same compiler version, built for this GPU
  generation, off the card):
  - The compiler's own report matches the profiles for the first three
    kernels (40, 40 and 64 registers), so it stands in for this build.
  - `capped_32`: 40 registers, 28.7 KB of shared memory, 768 threads a
    block. `shared_128` has the same three figures, and its profile
    showed two blocks per SM at 99.7% occupancy.
  - The cap is not free. The compiler spills: 27 instructions that read
    or write local memory, of which 2 are inside the inner loop, once
    per 8 steps of k (against 16 shared loads and 128 multiply-adds).
    So the Local row of the memory chart will light up a little.
  - Found on the way, not used here: if the tile of a is stored so that
    a thread's 4 values sit side by side, the same kernel fits in 40
    registers with no spills at all. Kept out so this variant changes
    one thing.
- **Prediction:** 1.2x to 1.6x faster than `patch_50` at n = 2^11, so
  between 2.2 and 3.0 ms.
  - Why a little under 1.5x: utilization is at about 64%, and 1.5x that
    brings it close to the cap.
  - Profile: No Eligible falls a lot from 41%. This assumes the kernel
    is issue bound and that the 41% came mostly from the empty seats.
- **Measured:** `capped_32` is slower than `patch_50` at every size.

  | n    | `patch_50` | `capped_32` | Speedup |
  | ---- | ---------- | ----------- | ------- |
  | 2^8  | 43.2 us    | 54.6 us     | 0.79x   |
  | 2^10 | 0.515 ms   | 0.551 ms    | 0.93x   |
  | 2^11 | 3.56 ms    | 4.01 ms     | 0.89x   |

  - Noise is about 1%, so the 11% at n = 2^11 is real.
  - Not yet known: whether two blocks were seated. No profile of
    `capped_32` has been taken.
  - This variant differs from `patch_50` in three ways at once: the
    register cap, the spills the cap causes, and x (32, not 50). The
    benchmark cannot say which of them cost the time.
- **Profile:** `capped_32` at n = 2^11, with `patch_50` in brackets.
  - Two blocks were seated: 40 registers per thread, all three block
    limits at 2, achieved occupancy 97.2% (50.0%).
  - Active warps per scheduler 11.7 (6.0), but eligible warps per
    scheduler only 2.8 (2.2).
  - No Eligible 42.9% (41.1%). Issue slots busy 55.9% (57.8%).
  - Warp cycles per issued instruction 20.5 (10.1): each warp waits
    twice as long per instruction.
  - Executed instructions 482 million (445 million).
  - Local memory: 3.6 million load requests, about a tenth of the 35
    million shared load requests. But local memory is 52% of the sectors
    requested from L1, and each local access uses 1 of the 32 bytes in
    its sector.
  - 32% of the card's peak float rate (36%).
- **Conclusion:** two blocks per SM did not help. The theory that the
  41% No Eligible came from empty seats is mostly invalidated.
  - Speedup: missed, in the opposite direction (0.89x, predicted 1.2x to
    1.6x).
  - No Eligible falls a lot: missed. Twice the warps were seated and it
    did not move.
  - Twice the warps, about the same number ready, each waiting twice as
    long: what limits the kernel is something the warps on an SM share,
    not how many of them there are.
  - Still alive: the seats helped and something else took it back. The
    spills add about a tenth more loads, which cannot hide a 1.2x gain
    by count alone, though a local load may cost more than a shared one.
    Not proven either way, because this variant changed three things.
- **Next:** go back to `patch_50` and change one thing at a time.

## Diagnosis of patch_50

No code change. The build now records source lines (`-lineinfo`), which
does not change the generated code, so the profiler's Source page shows
stalls per line of the kernel.

- **Two levers.** Share of peak is roughly (share of instructions that
  are multiply-adds) x (share of cycles a scheduler issues): 62% x 58%
  is 36%, which is what the profile reports.
  - Lever 1, fewer instructions per multiply-add. Of 445 million
    instructions, 277 million are multiply-adds, 52 million are shared
    loads in the inner loop, 21 million are loop control, and 95 million
    are outside the inner loop, mostly the loading stage. Only that last
    part has real slack. Worth roughly 1.2x. Kept in mind, not next.
  - Lever 2, the 41% of cycles with nobody ready. Worth up to 1.7x.
- **Not selected is not the loss.** It means another warp was issued
  that cycle. The wasted cycles are the No Eligible ones, where every
  warp on a scheduler is stalled at once.
- **Why the work comes in bursts.** A round is load, barrier, compute,
  barrier, and the barriers put every warp of a block in the same stage.
  With one block per SM, all 24 warps load together and compute together.
- **Where the stalls are**, by source line (Warp Stall Sampling,
  not-issued samples):

  | Line                             | Stage   | Stalls |
  | -------------------------------- | ------- | ------ |
  | `a_rows[r][s] = ...` (from a)    | load    | 28%    |
  | `b_cols[s][q] = ...` (from b)    | load    | 13%    |
  | first `__syncthreads()`          | load    | 13%    |
  | `a_value[i] = a_rows[...]`       | compute | 13%    |
  | `b_value[j] = b_cols[...]`       | compute | 7%     |
  | `sum[i][j] += ...`               | compute | 2.5%   |

  - The first barrier counts as load: a warp there is waiting for the
    slowest loader in its block. It is 13% of stalls on 0.3% of
    instructions.
  - Load stage: about 55% of the stalls on about a fifth of the
    instructions. The multiply-add line has most of the instructions and
    almost no stalls, so the arithmetic runs clean.
  - The compute stage's own reads from shared memory are 20%. The a line
    stalls about twice as much as the b line because it compiles to
    twice the load instructions (20 against 10 per 10 steps of k): a
    thread's four values of b sit side by side and go in one wide load.
- **Next:** overlap the stages, so compute work fills the cycles where
  loading warps wait. Ceiling 1.7x if every idle cycle were filled.
  Overlapping can reach the load stage's 55%, not the 20% inside the
  compute loop. Two blocks per SM waits until after this.

### 05 overlap

- **Change:** loading and computing overlap. Some warps only load, some
  only compute, and there are two buffers in shared memory. Each round
  the compute warps read one buffer while the loader warps fill the
  other with the next round's values; at the barrier they swap (double
  buffering).
  - Where the next round's values wait until they are needed. Not in
    registers: about 100 floats per loader thread, and registers per
    thread is one number for the whole kernel. Not in local memory: it
    is private to a thread and lives in the GPU's RAM. So in a second
    buffer in shared memory.
  - Where the loader warps come from. Not from the compute warps: at 64
    registers a thread the pool seats 1,024 threads and the block uses
    768, so there are 8 spare warps. All 24 warps keep computing and
    the loaders are added on top.
  - How many loaders is measured: 2, 4 and 8 (kernels
    `overlap_2loaders`, `overlap_4loaders`, `overlap_8loaders`).
  - x is halved to make room for the second buffer.
- **Adjustments made while building it:**
  - x = 24, not 25. Then every row of a buffer starts on a 16 byte
    boundary and the compiler fetches four neighbouring floats with one
    load, for a as well as b: 2 shared loads per step of k, where
    `patch_50` does 3. Two buffers of 24 steps are 43 KB.
  - Because that also changes the compute loop, there is a control:
    `patch_24`, the variant 3 kernel at x = 24. It also does 2 shared
    loads per step. So `overlap` against `patch_24` is the overlap
    alone, and `patch_24` against `patch_50` is what x costs or gains.
  - One barrier per round, not two.
  - A loader warp moves one row of a's tile or 32 values of a row of
    b's tile per instruction, so its global reads are neighbours.
  - Block and tile left as they were. 24 compute warps is a tile of 96
    rows, which overhangs n = 2^11 by 3%; a tile of 128 rows would fit
    exactly but leaves no seats for loaders.
- **Checked before running** (same compiler version, off the card):
  - All three: 62 registers, 43 KB of shared memory, no spills. Up to
    64 registers a block of 32 warps fits the pool, so the 8-loader
    block (1,024 threads) can launch. One block per SM, as `patch_50`.
  - `patch_24`: 64 registers, 21.5 KB.
  - Results match a plain multiply at eight sizes, on the CPU.
- **Prediction:** the best of the three is 0.9x to 1.5x of `patch_50`
  at n = 2^11, so between 2.4 and 4.0 ms.
  - Top end: the realistic best for overlapping, 1.3x to 1.5x. It can
    cover the load stage's waiting, not the compute stage's own.
  - Low end: more barriers, since x is lower; and the loaders compete
    with the compute warps for issue slots and for the load-store pipe,
    where before the two took turns. (An earlier reason, fewer threads
    computing, was dropped: it is 24 warps in both.)
  - 8 loaders wins. If a loader warp got through instructions as fast
    as a compute warp, about 5 would keep up, since loading was a fifth
    of the instructions. A loader stalls more per instruction, so more
    are justified.
- **Measured:** at n = 2^11. All three overlap kernels are slower than
  both controls.

  | Kernel             | Time    | vs `patch_50` | vs `patch_24` |
  | ------------------ | ------- | ------------- | ------------- |
  | `patch_50`         | 3.60 ms | 1.00x         | 1.14x         |
  | `patch_24`         | 4.09 ms | 0.88x         | 1.00x         |
  | `capped_32`        | 4.06 ms | 0.89x         | 1.01x         |
  | `overlap_2loaders` | 15.3 ms | 0.24x         | 0.27x         |
  | `overlap_4loaders` | 8.28 ms | 0.44x         | 0.49x         |
  | `overlap_8loaders` | 4.93 ms | 0.73x         | 0.83x         |

  - Time falls as loaders are added. The three fit about
    1.5 ms + 28 ms / loaders: a fixed part, plus loading that is shared
    out among the loader warps. By that fit about 18 loaders would be
    needed before loading stops being the limit.
  - The control: x = 24 costs 13.5% against x = 50 (`patch_24` against
    `patch_50`), even with fewer shared loads per step. That is far
    more than the 0.1 ms estimated for it.
  - `capped_32` and `patch_24` come out the same. So most of what
    variant 4 lost was the smaller x, not the cap or the spills, and
    two blocks per SM neither helped nor hurt much.
- **Second run, more loaders.** A block cannot have more than 32 warps
  (1,024 threads), and 24 + 8 already is 32. So more loaders means
  fewer compute warps, and a tile with fewer rows:

  | Kernel              | Compute | Loaders | Tile      | Shared  |
  | ------------------- | ------- | ------- | --------- | ------- |
  | `overlap_8loaders`  | 24      | 8       | 96 x 128  | 42.0 KB |
  | `overlap_12loaders` | 20      | 12      | 80 x 128  | 39.0 KB |
  | `overlap_16loaders` | 16      | 16      | 64 x 128  | 36.0 KB |

  - The 2 and 4 loader kernels are removed from the benchmark; their
    times are in the table above.
  - Checked off the card: all three at 64 registers, no spills, 2 shared
    loads per step, results match a plain multiply. The 12 loader
    kernel first compiled to 65 registers, which would not launch, so
    this file is now built with a limit of 64.
  - If loading stays the limit and scales as in the first run, the fit
    gives about 2.5 ms for 12 loaders and 2.1 ms for 16. That ignores
    what fewer compute warps cost.
  - Not tried here: making each loader warp faster. In the compiled code
    a loader issues one global load, waits for it, stores it, then
    issues the next.
- **Second run, measured** at n = 2^11:

  | Kernel              | Time    | vs `patch_50` | vs `patch_24` |
  | ------------------- | ------- | ------------- | ------------- |
  | `patch_50`          | 3.62 ms | 1.00x         | 1.14x         |
  | `patch_24`          | 4.11 ms | 0.88x         | 1.00x         |
  | `overlap_8loaders`  | 5.21 ms | 0.69x         | 0.79x         |
  | `overlap_12loaders` | 4.55 ms | 0.80x         | 0.90x         |
  | `overlap_16loaders` | 4.31 ms | 0.84x         | 0.95x         |

  - More loaders still helps, but the gain is flattening: 0.66 ms from
    8 to 12, then 0.24 ms from 12 to 16. No overlap kernel beats either
    control.
  - The first run's fit did not carry over. It gave 2.5 ms and 2.1 ms
    for 12 and 16 loaders if loading were the only limit; measured 4.55
    and 4.31. A guess made before the run (compute at 2.25 ms plus
    loading at 19 ms / loaders, so about 3.4 ms at 16) was also low.
    So with 16 loaders something other than loading holds the time up.
  - `overlap_8loaders` is 6% slower than in the first run (5.21 against
    4.93 ms). The kernel was reworked in between and is now built with
    the 64 register limit; which of those did it is not known.
  - At n = 2^8, `overlap_16loaders` is the fastest of the patch family
    (1.11x `patch_50`): its smaller tile means more blocks, so more SMs
    get work.
- **Profile:** `overlap_16loaders` at n = 2^11, with `patch_50` in
  brackets.
  - No Eligible 46.5% (41.1%). Issue slots busy 52.1% (57.8%). The
    overlap did not fill the idle cycles; there are slightly more.
  - Active warps per scheduler 7.9 (6.0); eligible warps per scheduler
    2.0 (2.2).
  - Top stalls: barrier, long scoreboard, not selected.
  - Executed instructions 482 million (445 million).
  - Load-store pipe 43% (65%).
  - Source page: 44% of stalls on the `for (int round ...` line, and a
    good share on the two loading lines in `load_round`.
  - That 44% is barrier waiting. With the barrier stall reason shown as
    its own column, 100% of it is on the round loop's line. (In the
    compiled code the instructions on either side of each barrier
    belong to that line.) So close to half of all stalled samples are
    warps parked at the barrier.
  - Reading the Source page: Warp Stall Sampling says where a stuck warp
    is sitting. Attributed Stalls is a different column, which pins a
    stall on the instruction being waited for. The two do not add.
- **Conclusion:**
- **Next:**
