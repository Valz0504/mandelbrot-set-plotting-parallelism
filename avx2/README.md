# Parallelization Report — Mandelbrot Set Plotting with AVX2

## Team Information

- **Team ID:** alisa_bosconovitch
- **Class:** K1

### Members

| Name | Student ID |
|------|------------|
| Kevin Wirya Valerian | 13524019 |
| Vincent Rionarlie | 13524031 |
| Emilio Justin | 13524043 |

## List of Contents

1. [Introduction](#1-introduction)
2. [Theory: Parallelizable Operations](#2-theory-parallelizable-operations)
3. [Code Changes and Implementation](#3-code-changes-and-implementation)
4. [Results and Evaluation](#4-results-and-evaluation)
   - [Correctness](#41-correctness)
   - [Performance Comparison](#42-performance-comparison)
   - [Speedup and Efficiency](#43-speedup-and-efficiency)
5. [Discussion](#5-discussion)
6. [Conclusion](#6-conclusion)
7. [Additional Notes](#7-additional-notes)
8. [References](#8-references)
9. [How to Run](#9-how-to-run)

## 1. Introduction

This parallel & distributed systems assignment aims to explore the implementation of AVX2 for SIMD (Single Instruction, Multiple Data) parallel computation.

The main thing this program does is render a Mandelbrot fractal image, given the parameters: Width, Height, Max Iterations, Center Coordinates, and View Width.

The program computes each pixel's escape-time count, then maps it to a color, which produces a final JPG image output.

Like the OpenMP and MPI versions, this problem is very "parallel-friendly" because every pixel is computed independently. No pixel needs another pixel's result. So four adjacent pixels can be grouped together, and the same arithmetic operation can be applied to all four at once using vector instructions.

The difference with AVX2 is that the parallelism happens within a single thread. A 256-bit vector holds four double-precision values, allowing one instruction to work on four pixel values at a time. There is no need to create worker threads or send data between processes.

## 2. Theory: Parallelizable Operations

### 2.1 Independent Pixels and Dependent Iterations

For each pixel, the recurrence is:

```text
z(0) = 0
z(n + 1) = z(n)² + c
```

Each iteration needs the preceding value of the same pixel. Consecutive iterations therefore cannot be computed independently. Different pixels, however, have separate values of `c`, `z`, and their iteration counts, so they can be processed together.

The implementation uses `__m256d`, which holds four 64-bit `double` values in 256 bits. Each position is called a **lane**:

```text
Lane:       0         1         2         3
Pixel:    (x,y)   (x+1,y)   (x+2,y)   (x+3,y)
zr:       zr[0]     zr[1]     zr[2]     zr[3]
zi:       zi[0]     zi[1]     zi[2]     zi[3]
```

For example, `_mm256_add_pd(a, b)` adds corresponding values in all four lanes:

```text
[a0, a1, a2, a3] + [b0, b1, b2, b3]
        = [a0+b0, a1+b1, a2+b2, a3+b3]
```

This is **Single Instruction, Multiple Data**: the same operation applies to multiple data elements. Four lanes do not mean four threads, and do not guarantee a fourfold program speedup. Double precision is retained from the serial version, which is particularly relevant for the small view widths in the test suite.

### 2.2 Vectorized Operations

| Operation | SIMD treatment |
|-----------|----------------|
| Real coordinate mapping | Calculate four pixel centers together. |
| Imaginary coordinate mapping | Broadcast the row's common coordinate to all lanes. |
| Main cardioid and period-2 bulb tests | Evaluate four points and create interior masks. |
| Escape-time recurrence | Update four complex values with vector arithmetic. |
| Escape and iteration-limit checks | Create a separate active/inactive decision for each lane. |
| Iteration counters | Increment only active lanes using four 64-bit integers. |

### 2.3 Operations Kept Scalar

Smooth coloring, palette interpolation, and final BGR buffer writes still run one pixel at a time inside the `for (int lane = 0; lane < lanes; ++lane)` loop. These operations are independent across pixels and could also be parallelized. Keeping them scalar is a choice in the current implementation, not a requirement of the algorithm.

In the OpenMP version, coloring and buffer writes are inside the parallel row loop, so different threads perform them concurrently. In the MPI version, each process colors and writes its own rows concurrently with other processes. In this AVX2 version, only the vectorized stages in Section 2.2 work on four pixels together.

This distinction affects **Processing Time**: coloring and buffer writes are part of `mandelbrot()`. **Output Time** measures the separate `saveJPG()` call that saves the completed buffer as a JPG. That call happens once after rendering, followed by the stdout report.

The program preserves the serial algorithm's worst-case work of `O(w × h × k)`. SIMD changes how multiple pixels are evaluated, while early interior tests can substantially reduce the work for particular views.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

The serial version computes one pixel at a time. The AVX2 version processes four adjacent pixels per batch using vector intrinsics from `<immintrin.h>`. Each lane holds one pixel's state; the row loop remains sequential.

### 3.2 Code Modifications

The mathematical recurrence and coloring formula stay the same. The changes below replace scalar state and control flow with four-lane operations. Comments mark omitted code.

#### 3.2.1 Additional Headers

**Before — serial:**

```cpp
#include <string>
#include <opencv2/opencv.hpp>
```

**After — AVX2:**

```cpp
#include <string>
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <opencv2/opencv.hpp>
```

`<immintrin.h>` provides SIMD intrinsics, `<cstdint>` provides `std::int64_t`, and `<algorithm>` explicitly provides `std::min` and `std::max`.

#### 3.2.2 Vector Constants and Pixel State

**Before — serial:**

```cpp
int n = 0;
double zr = 0.0;
double zi = 0.0;
// Arithmetic uses scalar literals such as 2.0 and 4.0 directly.
```

**After — AVX2:**

```cpp
const __m256d zero = _mm256_setzero_pd();
const __m256d two = _mm256_set1_pd(2.0);
const __m256d four = _mm256_set1_pd(4.0);
const __m256d quarter = _mm256_set1_pd(0.25);
const __m256d one = _mm256_set1_pd(1.0);
const __m256d bulbRadiusSquared = _mm256_set1_pd(0.0625);
const __m256d width = _mm256_set1_pd((double)w);
const __m256d viewWidth = _mm256_set1_pd(vW);
const __m256d left = _mm256_set1_pd(cR - vW / 2.0);
const __m256i maxIterations = _mm256_set1_epi64x(k);
const __m256i increment = _mm256_set1_epi64x(1);

// Initialize each batch after computing its interior mask.
__m256i n = _mm256_and_si256(
    _mm256_castpd_si256(interior), maxIterations);
__m256d zr = zero;
__m256d zi = zero;
```

Constants are broadcast once before the row loop. `__m256d` holds four doubles; `__m256i` holds four 64-bit counters. Each batch starts with zero `zr`/`zi` and a counter of `k` for interior pixels or zero otherwise.

#### 3.2.3 Pixel Batches and Coordinate Mapping

**Before — serial:**

```cpp
for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
        double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
        double ci = cI + vH / 2.0 - ((y + 0.5) / h) * vH;
        // Compute and write one pixel.
    }
}
```

**After — AVX2:**

```cpp
for (int y = 0; y < h; ++y) {
    const __m256d ci = _mm256_set1_pd(
        cI + vH / 2.0 - ((y + 0.5) / h) * vH);
    const __m256d ciSquared = _mm256_mul_pd(ci, ci);

    for (int x = 0; x < w; ) {
        const int lanes = std::min(4, w - x);
        const __m256d pixelX = _mm256_setr_pd(
            (double)x + 0.5, (double)x + 1.5,
            (double)x + 2.5, (double)x + 3.5);
        const __m256d cr = _mm256_add_pd(left,
            _mm256_mul_pd(_mm256_div_pd(pixelX, width), viewWidth));
        const __m256d valid = _mm256_cmp_pd(pixelX, width, _CMP_LT_OQ);
        // Compute and write the valid pixels.
        x += lanes;
    }
}
```

Each batch gets four `cr` values and shares the row's broadcast `ci`. `valid` masks out-of-range lanes, while `lanes` limits writes in the final batch.

#### 3.2.4 Interior Checks

**Before — serial:**

```cpp
int n = 0;
double q = (cr - 0.25) * (cr - 0.25) + (ci * ci);
if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci)) {
    n = k;
} else if ((cr + 1.0) * (cr + 1.0) + (ci * ci) <= 0.0625) {
    n = k;
}
```

**After — AVX2:**

```cpp
const __m256d crMinusQuarter = _mm256_sub_pd(cr, quarter);
const __m256d q = _mm256_add_pd(
    _mm256_mul_pd(crMinusQuarter, crMinusQuarter), ciSquared);
const __m256d inCardioid = _mm256_cmp_pd(
    _mm256_mul_pd(q, _mm256_add_pd(q, crMinusQuarter)),
    _mm256_mul_pd(quarter, ciSquared), _CMP_LE_OQ);
const __m256d crPlusOne = _mm256_add_pd(cr, one);
const __m256d inBulb = _mm256_cmp_pd(
    _mm256_add_pd(_mm256_mul_pd(crPlusOne, crPlusOne), ciSquared),
    bulbRadiusSquared, _CMP_LE_OQ);
const __m256d interior = _mm256_or_pd(inCardioid, inBulb);
__m256i n = _mm256_and_si256(
    _mm256_castpd_si256(interior), maxIterations);
__m256d active = _mm256_andnot_pd(interior, valid);
```

The same tests now produce a decision for each lane. Interior pixels receive `n = k`; only valid, non-interior pixels start active.

#### 3.2.5 Escape-Time Iteration

**Before — serial:**

```cpp
while (zr * zr + zi * zi <= 4.0 && n < k) {
    double temp = zr * zr - zi * zi + cr;
    zi = 2.0 * zr * zi + ci;
    zr = temp;
    n++;
}
```

**After — AVX2:**

```cpp
while (_mm256_movemask_pd(active) != 0) {
    const __m256d zrSquared = _mm256_mul_pd(zr, zr);
    const __m256d ziSquared = _mm256_mul_pd(zi, zi);
    const __m256d notEscaped = _mm256_cmp_pd(
        _mm256_add_pd(zrSquared, ziSquared), four, _CMP_LE_OQ);
    const __m256d belowLimit = _mm256_castsi256_pd(
        _mm256_cmpgt_epi64(maxIterations, n));
    active = _mm256_and_pd(active,
        _mm256_and_pd(notEscaped, belowLimit));
    if (_mm256_movemask_pd(active) == 0) break;

    const __m256d nextZr = _mm256_add_pd(
        _mm256_sub_pd(zrSquared, ziSquared), cr);
    const __m256d nextZi = _mm256_add_pd(
        _mm256_mul_pd(_mm256_mul_pd(two, zr), zi), ci);

    zr = _mm256_blendv_pd(zr, nextZr, active);
    zi = _mm256_blendv_pd(zi, nextZi, active);
    n = _mm256_add_epi64(n, _mm256_and_si256(
        _mm256_castpd_si256(active), increment));
}
```

`notEscaped` and `belowLimit` decide which lanes continue. Vector arithmetic updates all four lanes, blends keep finished pixels unchanged, and masked increments update only active counters. The batch ends when every lane is inactive.

#### 3.2.6 Extracting Results for Coloring

**Before — serial:**

```cpp
if (n < k) {
    double abs_z = std::sqrt(zr * zr + zi * zi);
    // Continue the coloring formula using scalar values.
}
```

**After — AVX2:**

```cpp
double zrValues[4], ziValues[4];
std::int64_t iterations[4];
_mm256_storeu_pd(zrValues, zr);
_mm256_storeu_pd(ziValues, zi);
_mm256_storeu_si256(reinterpret_cast<__m256i*>(iterations), n);
```

The serial version already has scalar results. AVX2 stores its four final states into arrays so the coloring loop can access each pixel's values.

#### 3.2.7 Coloring and Buffer Writes

**Before — serial:**

```cpp
unsigned char r = 0, g = 0, b = 0;
if (n < k) {
    // Calculate the smooth color from n, zr, and zi.
}
out.at(x, y, 2) = r;
out.at(x, y, 1) = g;
out.at(x, y, 0) = b;
```

**After — AVX2:**

```cpp
for (int lane = 0; lane < lanes; ++lane) {
    unsigned char r = 0, g = 0, b = 0;
    if (iterations[lane] < k) {
        double real = zrValues[lane];
        double imag = ziValues[lane];
        double abs_z = std::sqrt(real * real + imag * imag);
        // Continue the original formula using iterations[lane].
    }
    out.at(x + lane, y, 2) = r;
    out.at(x + lane, y, 1) = g;
    out.at(x + lane, y, 0) = b;
}
```

Coloring and BGR writes remain scalar: the loop handles one lane at a time. Only valid pixels are written, including in a partial final batch.

## 4. Results and Evaluation

### 4.1 Correctness

Correctness was checked by comparing SHA-256 checksums of the serial and AVX2 JPGs for the same parameters. All 7 pairs match byte-for-byte, and their dimensions match the test cases.

| Serial Output | Parallel Output | Correctness (Hash Matches) |
|---------------|-----------------|----------------------------|
| ![Serial V1](output/serial/v1_sprint.jpg) | ![Parallel V1](output/parallel/v1_sprint.jpg) | Y |
| ![Serial V2](output/serial/v2_resolution.jpg) | ![Parallel V2](output/parallel/v2_resolution.jpg) | Y |
| ![Serial V3](output/serial/v3_abyss.jpg) | ![Parallel V3](output/parallel/v3_abyss.jpg) | Y |
| ![Serial V4](output/serial/v4_chaos.jpg) | ![Parallel V4](output/parallel/v4_chaos.jpg) | Y |
| ![Serial V5](output/serial/v5_needle.jpg) | ![Parallel V5](output/parallel/v5_needle.jpg) | Y |
| ![Serial V6](output/serial/v6_denormal.jpg) | ![Parallel V6](output/parallel/v6_denormal.jpg) | Y |
| ![Serial V7](output/serial/v7_universal.jpg) | ![Parallel V7](output/parallel/v7_universal.jpg) | Y |

These are the actual generated JPGs. The black `abyss` image is expected because its view lies inside the main cardioid. The relatively uniform colors in `resolution` and `needle` also appear in both versions.

The matching files confirm agreement for these seven saved outputs. They do not prove equivalence for every possible input or replace a comparison of raw buffers before JPEG compression.

### 4.2 Performance Comparison

Values are read directly from `output/serial/*.txt` and `output/parallel/*.txt` (1 run each). Both versions ran natively on x86_64 inside the same KVM-virtualized Debian 13 VM described in [Section 7.4](#74-test-environment).

#### Serial Version

| TC | Parameters (w×h, k) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----|----------------------|-----------------------|-------------------|------------------|
| 1 | 1024×1024, 1000 | 445 | 9 | 454 |
| 2 | 8192×8192, 500 | 12048 | 177 | 12225 |
| 3 | 2160×2160, 50000 | 144 | 18 | 162 |
| 4 | 2160×2160, 15000 | 37331 | 19 | 37350 |
| 5 | 4096×4096, 20000 | 4957 | 46 | 5003 |
| 6 | 2160×2160, 30000 | 35606 | 19 | 35625 |
| 7 | 8192×8192, 20000 | 39470 | 176 | 39646 |

#### Parallel Version (AVX2)

| TC | Parameters (w×h, k) | Number of SIMD Lanes | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----|----------------------|----------------------|-----------------------|-------------------|------------------|
| 1 | 1024×1024, 1000 | 4 | 501 | 9 | 510 |
| 2 | 8192×8192, 500 | 4 | 13445 | 175 | 13620 |
| 3 | 2160×2160, 50000 | 4 | 184 | 18 | 202 |
| 4 | 2160×2160, 15000 | 4 | 34688 | 19 | 34707 |
| 5 | 4096×4096, 20000 | 4 | 4992 | 46 | 5038 |
| 6 | 2160×2160, 30000 | 4 | 33950 | 21 | 33971 |
| 7 | 8192×8192, 20000 | 4 | 38755 | 175 | 38930 |

The parallel table uses **Number of SIMD Lanes** in place of OpenMP's **Number of Threads**. Here, four lanes hold four `double` values within one thread.

### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time.
- **Efficiency (relative to SIMD width)** = Speedup / Number of SIMD Lanes.

Both times below are **Total Time** (processing + output), following the OpenMP report. For this AVX2 table, efficiency is the achieved speedup divided by the four-lane width, expressed as a percentage. It is a normalization against an idealized 4× speedup, **not a measurement of active lanes, CPU utilization, or thread efficiency**.

| TC | Parameters (w×h, k) | SIMD Lanes (n) | Serial (ms) | Parallel (ms) | Speedup | Efficiency |
|----|----------------------|----------------|-------------|---------------|---------|------------|
| 1 | 1024×1024, 1000 | 4 | 454 | 510 | 0.89× | 22.3% |
| 2 | 8192×8192, 500 | 4 | 12225 | 13620 | 0.90× | 22.4% |
| 3 | 2160×2160, 50000 | 4 | 162 | 202 | 0.80× | 20.0% |
| 4 | 2160×2160, 15000 | 4 | 37350 | 34707 | 1.08× | 26.9% |
| 5 | 4096×4096, 20000 | 4 | 5003 | 5038 | 0.99× | 24.8% |
| 6 | 2160×2160, 30000 | 4 | 35625 | 33971 | 1.05× | 26.2% |
| 7 | 8192×8192, 20000 | 4 | 39646 | 38930 | 1.02× | 25.5% |
| | | **Avg** | | | **0.96×** | **24.0%** |

The Avg row is the arithmetic mean of the seven per-case ratios, not the ratio of summed runtimes. Processing-only speedups are 0.89×, 0.90×, 0.78×, 1.08×, 0.99×, 1.05×, 1.02×, averaging **0.96×**. Processing-only timing still includes scalar coloring and buffer writes, not just the SIMD iteration loop.

The results show:

1. **The outcome is mixed rather than uniformly slower or faster.** AVX2 wins in TC4, TC6, and TC7 and is slower in the other four, but TC5 differs by under 1% (0.99×) while TC1–TC3 run 0.80× to 0.90×. Averaged over the seven cases the speedup is 0.96×, so the two versions are within a few percent of each other overall.
2. **TC4 (chaos) has the highest total speedup, 1.08×**, while **TC3 (abyss) has the lowest, 0.80×**. Every case stays far below the ideal 4×: efficiency ranges from 20.0% to 26.9%, so at most about a quarter of the theoretical four-lane throughput is realized.
3. **The cases that improve are the ones with the heaviest iteration load.** TC4, TC6, and TC7 each exceed 33 s of serial processing and gain 7.6%, 4.9%, and 1.8% respectively. TC2 is the exception: it also runs long, but its iteration limit of 500 is the smallest of the long cases, so fixed per-batch vector work makes up a larger share of its runtime. The timings alone do not separate those contributions.
4. **TC3 (abyss) skips the escape-time loop and smooth coloring through the interior test**, and it is also the worst case: AVX2 processing takes 184 ms versus 144 ms for serial (0.78×). When the vectorized loop has almost nothing to do, per-pixel batch setup, mask handling, and the scalar post-batch path dominate, so SIMD cannot pay for itself.
5. **Coloring and buffer writes do not receive SIMD acceleration.** They are present in both versions and therefore cap how close the result can get to 4×, but they are not tied to a blanket slowdown any more. Their separate runtime contribution has not been measured, and the timings cannot establish them as the bottleneck.

## 5. Discussion

### 5.1 What Worked Well

**Correctness.** All seven serial and AVX2 JPG pairs match byte-for-byte. The vector implementation preserves the serial formulas, double precision, palette, and final image format.

**Four pixels per batch.** Coordinate calculations, interior checks, escape-time arithmetic, and iteration counters use vector operations. Each lane carries the state of an independent pixel.

**No gathering step.** The program writes into one image buffer and calls `saveJPG()` after rendering. No inter-process communication or worker-thread synchronization is needed.

### 5.2 Challenges and Unexpected Results

**AVX2 wins three runs and loses four.** SIMD instructions alone do not guarantee a faster whole program. The current implementation adds mask management and keeps part of the processing scalar, so the balance depends on how much of each test case the vectorized loop actually covers. In this environment the seven cases average 0.96×, i.e. essentially a tie.

**Coloring and buffer writes remain scalar.** After a batch finishes its escape-time loop, the program colors and writes lane 0, then lane 1, then lane 2, then lane 3. The next batch starts after this loop completes. The `sqrt`, `log`, `log2`, `pow`, palette lookup, and BGR writes therefore still contribute to Processing Time without the four-lane acceleration.

This work could also be parallelized. The current code keeps it scalar to use the original coloring formula directly. OpenMP and MPI cover more of the per-pixel work: each worker performs iteration, coloring, and buffer writes for its assigned rows. In AVX2, only the explicitly vectorized operations receive that treatment.

However, serial performs the same coloring work too. Scalar coloring explains a limit on potential speedup; it does not by itself explain why some cases land above 1× and others below it. Separate profiling would be needed to identify how much time each stage consumes.

**A batch waits for its longest-running pixel.** If three pixels finish after 20 iterations and one needs 1000, the batch continues with only one useful lane. Masks preserve finished pixels' results, but those lanes are not immediately assigned new pixels.

**Applications running in the background may affect timings.** CPU contention, memory pressure, and thermal conditions can change elapsed Processing Time. The runs were also collected inside a KVM VM, where host-side scheduling and stolen time add another source of variation. The logs contain one run per version and no system-load measurements, so their influence cannot be quantified from these results.

### 5.3 Overhead and Its Impact on Performance

The vector implementation introduces several costs:

1. **Mask and counter management.** Each iteration checks escape conditions and iteration limits, updates the active mask, blends pixel states, and increments active counters.
2. **Inactive lanes.** Vector arithmetic still executes across the register even when some pixels have finished. Fewer lanes then produce useful work.
3. **Vector-to-scalar handoff.** At the end of each batch, final states are stored into arrays for the per-pixel coloring loop.
4. **Compiler and execution environment.** The documented application builds use no compiler optimization flags, and the measurements were taken inside a KVM-virtualized VM rather than on bare metal. Both are relevant to interpreting performance; the measurements do not isolate their costs.

These are possible contributors, not independently measured explanations. There is no basis here for attributing the per-case differences to coloring, virtualization, or background applications alone.

### 5.4 Summary

The implementation applies SIMD correctly for the tested outputs, and its runtime lands within a few percent of serial: faster in three cases, slower in four, for an average of 0.96×. Its four-lane loop covers only part of rendering, and lane imbalance plus vector bookkeeping keep the result far from the ideal 4×. Scalar coloring and writes deserve further profiling, alongside the vector loop itself.

The OpenMP/MPI reports use different execution setups and build settings, so their absolute times are not a controlled comparison with these AVX2 results.

## 6. Conclusion

The AVX2 implementation processes four independent Mandelbrot pixels per batch with compiler intrinsics, while preserving the original image output and internal timing boundaries.

### 6.1 Was Parallelization Effective?

The SIMD implementation works correctly for all seven supplied test cases: each saved JPG matches the serial output byte-for-byte. Coordinate mapping, interior tests, escape-time iterations, and counters operate on four lanes. Coloring and buffer writes remain scalar.

### 6.2 Did It Improve Performance Significantly?

Not significantly. The seven cases average 0.96×, with the best at 1.08× (TC4) and the worst at 0.80× (TC3); no case comes close to the ideal 4×. Correct SIMD implementation and a large runtime improvement are separate outcomes: this version achieves the former for all seven cases and only roughly breaks even on the latter.

### 6.3 Tradeoffs Between Computation Speed and Overhead

There is no inter-process communication cost. The main implementation tradeoffs are vector bookkeeping, unused lanes when pixels finish early, and the scalar work after each batch. The recorded timings do not separate these costs, so identifying the largest bottleneck requires profiling.

## 7. Additional Notes

### 7.1 Potential Improvements

Measure iteration, coloring, and buffer handling separately in a diagnostic build. Keep the submitted program's required Processing/Output timing split, and use an uninstrumented build for performance comparisons.

Repeat serial and AVX2 runs alternately under similar system conditions, then report median times. The current logs contain one run per version, so run-to-run variation and VM scheduling noise cannot be separated from the real difference between the two versions.

### 7.2 Observations on Input Sizes

All supplied test widths are divisible by four. The implementation supports partial final batches, but these seven cases do not test that path. Additional checks can compare raw BGR buffers before JPEG compression and include widths not divisible by four.

A large iteration limit does not mean every pixel reaches it. In particular, `abyss` uses the interior shortcut. The `denormal` case name does not establish that subnormal floating-point arithmetic caused its runtime, this has not been profiled.

### 7.3 Further Improvements Within the Assignment Constraints

Coloring arithmetic and pixel packing are candidates for additional SIMD work. Any changes must preserve the intended numerical behavior and be validated against serial, since small coloring differences may change the output image. Reusing finished lanes for new pixels is another possibility, but it adds bookkeeping and may not be faster.

No `-O1`, `-O2`, `-O3`, `-Ofast`, or similar optimization flags are used in the application build commands below. `-mavx2` enables the required instruction set. Potential code improvements must still be evaluated under this restriction.

### 7.4 Test Environment

| Item | Value |
|------|-------|
| Hardware architecture | x86_64 |
| Operating system | Debian GNU/Linux 13 (trixie), kernel 6.12.107+deb13-amd64 |
| Virtualization | KVM virtual machine |
| CPU | Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz, 6 cores, 1 thread per core |
| Available SIMD | AVX2, AVX-512F, FMA |
| Compiler | g++ (Debian 14.2.0-19) 14.2.0 |
| OpenCV | 4.10.0 |
| SIMD configuration | 256-bit vectors, 4 double-precision lanes |
| Rendering threads | 1 |
| Application build flags | AVX2: `-mavx2`; both versions: no optimization flags, OpenCV flags through `pkg-config` |
| Runs per test case | 1 per version; serial and AVX2 collected in separate sessions |
| Timing | Internal Processing and Output measurements, in milliseconds |

## 8. References

[1] Intel Corporation, “Intel Intrinsics Guide.” [Online]. Available: [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html). [Accessed: Oct. 2, 2026].

[2] Intel Corporation, “Intel Advanced Vector Extensions 2 (Intel AVX2),” *13th Generation Intel Core Processors Datasheet, Volume 1 of 2*. [Online]. Available: [Intel AVX2 documentation](https://edc.intel.com/content/www/us/en/design/products/platforms/details/raptor-lake-s/13th-generation-core-processors-datasheet-volume-1-of-2/004/intel-advanced-vector-extensions-2-intel-avx2/). [Accessed: Oct. 2, 2026].

[3] LLVM Project, “lib/Headers/avx2intrin.h file reference,” *Clang Documentation*. [Online]. Available: [AVX2 intrinsic definitions](https://clang.llvm.org/doxygen/avx2intrin_8h.html). [Accessed: Oct. 2, 2026].

[4] OpenCV, “Image file reading and writing,” *OpenCV 4.10.0 Documentation*. [Online]. Available: [Image codecs](https://docs.opencv.org/4.10.0/d4/da8/group__imgcodecs.html). [Accessed: Oct. 2, 2026].

## 9. How to Run

Run these commands from the repository root unless otherwise specified. Re-running a case replaces the corresponding JPG and stdout log.

### 9.1 Compile on an AVX2-Capable x86_64 System

With `g++`, `pkg-config`, and OpenCV 4 installed:

```bash
cd avx2
g++ -mavx2 avx2.cpp -o avx2 `pkg-config --cflags --libs opencv4`
```

This is the assignment's compile command, without added compiler optimization flags.

### 9.2 Compile in the Recorded Debian VM Environment

The timings in Section 4 were collected in the Debian 13 x86_64 VM listed in Section 7.4 (GCC 14.2.0, OpenCV 4.10.0). On that system, from the repository root:

```bash
cd avx2
g++ -mavx2 avx2.cpp -o avx2 `pkg-config --cflags --libs opencv4`
```

This is the same assignment command as in 9.1: `-mavx2` enables AVX2, `pkg-config` supplies the OpenCV include and library paths, and no compiler optimization flags are added.

### 9.3 Run All AVX2 Test Cases

After either build path, remain inside `avx2/`:

```bash
mkdir -p output/parallel

./avx2 1024 1024 1000 -0.75 0.1 0.1 \
  output/parallel/v1_sprint.jpg > output/parallel/v1_sprint.txt

./avx2 8192 8192 500 1.0 0.0 0.5 \
  output/parallel/v2_resolution.jpg > output/parallel/v2_resolution.txt

./avx2 2160 2160 50000 0.0 0.0 0.5 \
  output/parallel/v3_abyss.jpg > output/parallel/v3_abyss.txt

./avx2 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 \
  output/parallel/v4_chaos.jpg > output/parallel/v4_chaos.txt

./avx2 4096 4096 20000 0.275 0.0 0.005 \
  output/parallel/v5_needle.jpg > output/parallel/v5_needle.txt

./avx2 2160 2160 30000 -0.7436438870371587 0.13182590420531197 0.00000001 \
  output/parallel/v6_denormal.jpg > output/parallel/v6_denormal.txt

./avx2 8192 8192 20000 -0.088 0.654 0.001 \
  output/parallel/v7_universal.jpg > output/parallel/v7_universal.txt
```

These commands follow the required interface:

```text
./avx2 <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

### 9.4 Reproduce the Serial Baseline

Still inside `avx2/`, compile the original serial source without optimization flags:

```bash
g++ ../serial/serial.cpp -o serial-baseline `pkg-config --cflags --libs opencv4`
```

Then run all seven cases sequentially:

```bash
mkdir -p output/serial

./serial-baseline 1024 1024 1000 -0.75 0.1 0.1 \
  output/serial/v1_sprint.jpg > output/serial/v1_sprint.txt

./serial-baseline 8192 8192 500 1.0 0.0 0.5 \
  output/serial/v2_resolution.jpg > output/serial/v2_resolution.txt

./serial-baseline 2160 2160 50000 0.0 0.0 0.5 \
  output/serial/v3_abyss.jpg > output/serial/v3_abyss.txt

./serial-baseline 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 \
  output/serial/v4_chaos.jpg > output/serial/v4_chaos.txt

./serial-baseline 4096 4096 20000 0.275 0.0 0.005 \
  output/serial/v5_needle.jpg > output/serial/v5_needle.txt

./serial-baseline 2160 2160 30000 -0.7436438870371587 0.13182590420531197 0.00000001 \
  output/serial/v6_denormal.jpg > output/serial/v6_denormal.txt

./serial-baseline 8192 8192 20000 -0.088 0.654 0.001 \
  output/serial/v7_universal.jpg > output/serial/v7_universal.txt
```
