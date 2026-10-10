# Parallelization Report — Mandelbrot Set Plotting with CUDA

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

This parallel & distributed systems assignment aims to explore the implementation
of CUDA for GPU parallel computation.

The main thing this program does is render a Mandelbrot fractal image, given the
parameters: Width, Height, Max Iterations, Center Coordinates, and View Width.

The program computes each pixel's escape-time count, then maps it to a color,
which produces a final JPG image output.

Like the OpenMP, MPI, and AVX2 versions, this problem is very
"parallel-friendly" because every pixel is computed independently. No pixel
needs another pixel's result. Therefore, one CUDA thread can process one pixel
without communication with other threads.

The difference with CUDA is that the parallelism happens on the GPU. Threads
are grouped into two-dimensional blocks, and blocks are grouped into a
two-dimensional grid covering the image. The host transfers the completed
device buffer back once, then writes the JPG through OpenCV.

## 2. Theory: Parallelizable Operations

### 2.1 Independent Pixels and Dependent Iterations

For each pixel, the recurrence is:

```text
z(0) = 0
z(n + 1) = z(n)² + c
```

Each iteration needs the preceding value of the same pixel. Consecutive
iterations therefore cannot be computed independently. Different pixels,
however, have separate values of `c`, `z`, and their iteration counts, so they
can be processed concurrently by different CUDA threads.

The implementation uses one CUDA thread for one pixel. The thread coordinates
are calculated from `blockIdx`, `blockDim`, and `threadIdx`:

```text
x = blockIdx.x × blockDim.x + threadIdx.x
y = blockIdx.y × blockDim.y + threadIdx.y
```

The default block contains `16 × 16 = 256` threads. A two-dimensional grid
covers the full image. Blocks at the image boundary may contain extra threads,
so a boundary check returns before any out-of-bounds write.

Unlike AVX2 lanes, CUDA threads are independent execution contexts managed by
the GPU. Unlike MPI processes, they do not require an explicit gather step
between pixels.

### 2.2 CUDA-Parallelized Operations

| Operation | CUDA treatment |
|-----------|----------------|
| Real coordinate mapping | Each thread calculates the real coordinate of its pixel. |
| Imaginary coordinate mapping | Each thread calculates the imaginary coordinate of its pixel. |
| Main cardioid and period-2 bulb tests | Each thread evaluates its own point. |
| Escape-time recurrence | Each thread iterates its own complex value up to `k`. |
| Escape and iteration-limit checks | Each thread controls its own loop. |
| Smooth coloring and palette lookup | Each thread calculates and writes its own BGR color. |
| Output pixel write | Each thread writes three distinct bytes in the device buffer. |

The algorithm preserves the serial worst-case work of `O(w × h × k)`. CUDA
changes how independent pixels are scheduled, while the cardioid and bulb
shortcuts can substantially reduce the work for particular views.

### 2.3 Operations Kept on the Host

Device allocation, kernel launch, synchronization, the single device-to-host
copy, JPG encoding, and stdout reporting remain host-side operations:

```cpp
cudaMalloc(reinterpret_cast<void**>(&devicePixels), imageBytes);
mandelbrotKernel<<<grid, block>>>(devicePixels, w, h, k, cR, cI, vW, vH);
cudaDeviceSynchronize();
cudaMemcpy(out.p.data(), devicePixels, imageBytes,
           cudaMemcpyDeviceToHost);
saveJPG(res, outputFile);
```

The copy is performed once after all pixels have been computed. `saveJPG()`
uses `cv::imwrite` and is called once after the device result has been copied
back. This distinction affects **Processing Time** and **Output Time**:
processing includes rendering, synchronization, and the result copy, while
output measures the separate JPG write.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

The serial version computes one pixel at a time. The CUDA version assigns one
pixel to each GPU thread using a two-dimensional grid and block configuration.
Each thread calculates the complete pixel state, including coordinate mapping,
the interior checks, escape-time iteration, smooth coloring, and BGR writes.

The grid dimensions use ceiling division:

```cpp
dim3 block(CUDA_BLOCK_X, CUDA_BLOCK_Y);
dim3 grid(
    (static_cast<unsigned int>(w) + block.x - 1) / block.x,
    (static_cast<unsigned int>(h) + block.y - 1) / block.y);
```

The final block in either dimension may extend beyond the image. The kernel
returns for those threads:

```cpp
if (x >= w || y >= h) {
    return;
}
```

This covers every valid pixel without out-of-bounds writes. There is no
per-pixel communication or race because two valid threads never own the same
pixel.

### 3.2 Code Modifications

The mathematical recurrence, coloring formula, palette, and image layout stay
the same as the serial version. The changes below replace the host pixel loop
with a CUDA kernel and add device memory management.

#### 3.2.1 Additional Headers and Block Configuration

**Before — serial:**

```cpp
#include <string>
#include <opencv2/opencv.hpp>
```

**After — CUDA:**

```cpp
#include <cuda_runtime.h>
#include <string>
#include <opencv2/opencv.hpp>
```

The source also defines compile-time block dimensions:

```cpp
#ifndef CUDA_BLOCK_X
#define CUDA_BLOCK_X 16
#endif

#ifndef CUDA_BLOCK_Y
#define CUDA_BLOCK_Y 16
#endif

static_assert(CUDA_BLOCK_X > 0 && CUDA_BLOCK_Y > 0,
    "CUDA block dimensions must be positive");
static_assert(CUDA_BLOCK_X * CUDA_BLOCK_Y <= 1024,
    "CUDA block must not exceed 1024 threads");
```

`cuda_runtime.h` provides the CUDA runtime API, kernel launch support, device
memory routines, and CUDA error values. The static assertions reject invalid
block configurations during compilation.

#### 3.2.2 Pixel Loop and CUDA Thread Coordinates

**Before — serial:**

```cpp
for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
        // ... compute pixel (x, y) ...
        out.at(x, y, 2) = r;
        out.at(x, y, 1) = g;
        out.at(x, y, 0) = b;
    }
}
```

**After — CUDA:**

```cpp
__global__ void mandelbrotKernel(unsigned char* pixels, int w, int h, int k,
    double cR, double cI, double vW, double vH) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) {
        return;
    }

    // Compute the pixel owned by this thread.
    // Write BGR values to the device buffer.
}
```

The serial nested loops become implicit in the grid of CUDA threads. The
calculation executed by each thread remains mathematically equivalent to the
calculation for one serial pixel.

#### 3.2.3 Kernel Pixel Computation

**Serial pixel state:**

```cpp
int n = 0;
double zr = 0.0;
double zi = 0.0;

while (zr * zr + zi * zi <= 4.0 && n < k) {
    double temp = zr * zr - zi * zi + cr;
    zi = 2.0 * zr * zi + ci;
    zr = temp;
    n++;
}
```

**CUDA pixel state:**

```cpp
int n = 0;
double zr = 0.0;
double zi = 0.0;

while (zr * zr + zi * zi <= 4.0 && n < k) {
    double temp = zr * zr - zi * zi + cr;
    zi = 2.0 * zr * zi + ci;
    zr = temp;
    n++;
}
```

The state remains scalar inside each thread. The parallelism comes from many
threads executing this same per-pixel procedure concurrently. This preserves
the serial double-precision formulas instead of changing the numerical
algorithm to single precision.

#### 3.2.4 Device Buffer and Kernel Launch

**Serial:**

```cpp
Image out = makeImage(w, h, 3);
// Write pixels directly into out.
```

**CUDA:**

```cpp
Image out = makeImage(w, h, 3);
size_t imageBytes = static_cast<size_t>(w) *
    static_cast<size_t>(h) * out.c;
unsigned char* devicePixels = nullptr;
cudaMalloc(reinterpret_cast<void**>(&devicePixels), imageBytes);

dim3 block(CUDA_BLOCK_X, CUDA_BLOCK_Y);
dim3 grid(
    (static_cast<unsigned int>(w) + block.x - 1) / block.x,
    (static_cast<unsigned int>(h) + block.y - 1) / block.y);

mandelbrotKernel<<<grid, block>>>(
    devicePixels, w, h, k, cR, cI, vW, vH);
```

The kernel writes directly to the device output buffer. `vH` is calculated once
on the host and passed to every thread, avoiding repeated host-independent
calculation outside the kernel.

#### 3.2.5 Synchronization, Copy, and Error Handling

```cpp
if (cudaGetLastError() != cudaSuccess ||
    cudaDeviceSynchronize() != cudaSuccess ||
    cudaMemcpy(
        out.p.data(),
        devicePixels,
        imageBytes,
        cudaMemcpyDeviceToHost) != cudaSuccess) {
    cudaFree(devicePixels);
    return Image{};
}
```

The kernel launch is checked with `cudaGetLastError()`, execution is completed
with `cudaDeviceSynchronize()`, and the copy is checked before the host image is
used. `cudaMalloc` is also checked before the launch. On failure, the function
returns an empty image and `main()` exits with a non-zero status.

#### 3.2.6 Coloring and Buffer Writes

**Serial:**

```cpp
unsigned char r = 0, g = 0, b = 0;
if (n < k) {
    // Calculate the smooth color from n, zr, and zi.
}
out.at(x, y, 2) = r;
out.at(x, y, 1) = g;
out.at(x, y, 0) = b;
```

**CUDA:**

```cpp
unsigned char r = 0, g = 0, b = 0;
if (n < k) {
    double abs_z = sqrt(zr * zr + zi * zi);
    double s = (double)n - log2(log(abs_z)) + 4.0;
    double t = pow(log(1.0 + s) / log(1.0 + k), 0.5);
    t = fmin(1.0, fmax(0.0, t));
    getColorPalete(t, r, g, b);
}

size_t pixel = (static_cast<size_t>(y) * w + x) * 3;
pixels[pixel + 2] = r;
pixels[pixel + 1] = g;
pixels[pixel] = b;
```

The CUDA palette helper is marked `__device__`, so each thread can perform
color interpolation without host calls. The BGR layout is preserved from the
serial implementation.

#### 3.2.7 Timing and Output

The timing boundaries remain the same:

```cpp
auto t0 = std::chrono::high_resolution_clock::now();
Image res = mandelbrot(w, h, k, cR, cI, vW);
auto t1 = std::chrono::high_resolution_clock::now();
saveJPG(res, outputFile);
auto t2 = std::chrono::high_resolution_clock::now();
```

Because `mandelbrot()` synchronizes the kernel before returning,
`Processing` includes the completed kernel, synchronization, and device-to-host
copy. `Output` measures only `saveJPG()`. The block size is also printed in the
CUDA report.

## 4. Results and Evaluation

### 4.1 Correctness

Correctness was checked by comparing the serial and CUDA JPGs for the same
parameters. The generated files are shown below.

| Serial Output | Parallel Output | Correctness |
|---------------|-----------------|-------------|
| ![Serial V1](output/serial/v1_sprint.jpg) | ![Parallel V1](output/parallel/v1_sprint.jpg) | Visually equivalent |
| ![Serial V2](output/serial/v2_resolution.jpg) | ![Parallel V2](output/parallel/v2_resolution.jpg) | Visually equivalent |
| ![Serial V3](output/serial/v3_abyss.jpg) | ![Parallel V3](output/parallel/v3_abyss.jpg) | Visually equivalent |
| ![Serial V4](output/serial/v4_chaos.jpg) | ![Parallel V4](output/parallel/v4_chaos.jpg) | Visually equivalent |
| ![Serial V5](output/serial/v5_needle.jpg) | ![Parallel V5](output/parallel/v5_needle.jpg) | Visually equivalent |
| ![Serial V6](output/serial/v6_denormal.jpg) | ![Parallel V6](output/parallel/v6_denormal.jpg) | Visually equivalent |
| ![Serial V7](output/serial/v7_universal.jpg) | ![Parallel V7](output/parallel/v7_universal.jpg) | Visually equivalent |

These are the actual generated JPGs. The black `abyss` image is expected
because its view lies inside the main cardioid. The relatively uniform colors
in `resolution` and `needle` also appear in both versions.

The JPG files are valid and have the expected dimensions. JPG checksums are
treated as an additional check rather than the only correctness criterion,
because encoding bytes are not a sufficient substitute for decoded-pixel
comparison. The recorded comparison found exact pixel agreement for the
standard `resolution` and `abyss` checks and small floating-point differences
in some deep-zoom cases. Those differences do not show an out-of-bounds write
or a data race.

### 4.2 Performance Comparison

Values are read directly from `output/serial/*.txt` and
`output/parallel/*.txt` (one recorded run each). Both versions ran in the same
WSL environment with the NVIDIA GPU available to the CUDA program.

#### Serial Version

| TC | Parameters (w×h, k) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----|----------------------|-----------------------|-------------------|------------------|
| 1 | 1024×1024, 1000 | 378 | 135 | 513 |
| 2 | 8192×8192, 500 | 13073 | 1006 | 14079 |
| 3 | 2160×2160, 50000 | 149 | 73 | 222 |
| 4 | 2160×2160, 15000 | 35724 | 258 | 35982 |
| 5 | 4096×4096, 20000 | 4636 | 301 | 4937 |
| 6 | 2160×2160, 30000 | 35169 | 303 | 35472 |
| 7 | 8192×8192, 20000 | 37920 | 1520 | 39440 |

#### Parallel Version (CUDA)

| TC | Parameters (w×h, k) | Block Size | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----|----------------------|------------|-----------------------|-------------------|------------------|
| 1 | 1024×1024, 1000 | 16×16 | 1733 | 80 | 1813 |
| 2 | 8192×8192, 500 | 16×16 | 2333 | 933 | 3266 |
| 3 | 2160×2160, 50000 | 16×16 | 1107 | 60 | 1167 |
| 4 | 2160×2160, 15000 | 16×16 | 3310 | 249 | 3559 |
| 5 | 4096×4096, 20000 | 16×16 | 1520 | 270 | 1790 |
| 6 | 2160×2160, 30000 | 16×16 | 3171 | 282 | 3453 |
| 7 | 8192×8192, 20000 | 16×16 | 4200 | 1368 | 5568 |

The parallel table uses **Block Size** in place of OpenMP's **Number of
Threads**. Each block contains 256 CUDA threads in the default configuration.

#### 4.2.1 Block Configuration Benchmark

Block sizes were compared using TC2 (`resolution`):
`8192×8192`, `k=500`, `cR=1.0`, `cI=0.0`, and `vW=0.5`.

| Block Size | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|---------------------:|-----------------:|----------------:|
| 16×16 | 6066 | 585 | 6651 |
| 32×8 | 6073 | 544 | 6617 |
| 32×16 | 5976 | 639 | 6615 |

In this one recorded run, `32×16` had the lowest processing time. The source
keeps `16×16` as the default because it is simple and reproducible. Block
dimensions can be changed at compile time for additional measurements.

### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time.
- **Efficiency** is reported relative to the one-device CUDA configuration, not
  as speedup divided by a process count.

The values below use **Total Time** (processing + output), following the report
format used by the other implementations. The Processing-only speedup is also
shown because it isolates the Mandelbrot computation.

| TC | Parameters (w×h, k) | Serial (ms) | Parallel (ms) | Total Speedup | Processing Speedup |
|----|----------------------|-------------|---------------|---------------|--------------------|
| 1 | 1024×1024, 1000 | 513 | 1813 | 0.28× | 0.22× |
| 2 | 8192×8192, 500 | 14079 | 3266 | 4.31× | 5.60× |
| 3 | 2160×2160, 50000 | 222 | 1167 | 0.19× | 0.13× |
| 4 | 2160×2160, 15000 | 35982 | 3559 | 10.11× | 10.79× |
| 5 | 4096×4096, 20000 | 4937 | 1790 | 2.76× | 3.05× |
| 6 | 2160×2160, 30000 | 35472 | 3453 | 10.27× | 11.09× |
| 7 | 8192×8192, 20000 | 39440 | 5568 | 7.08× | 9.03× |
| | | **Avg** | | **5.00×** | **5.70×** |

The average is the arithmetic mean of the seven per-case ratios, not the ratio
of summed runtimes. CUDA is faster in the larger or more iteration-heavy cases,
but the fixed launch, allocation, synchronization, and transfer costs dominate
the smaller or early-exit-heavy cases.

The results show:

1. **The outcome depends strongly on workload size.** CUDA is slower in TC1 and
   TC3, where much of the image is inexpensive to evaluate, and faster in the
   other five cases.
2. **TC6 (`denormal`) has the highest processing speedup, 11.09×**, while
   **TC3 (`abyss`) has the lowest, 0.13×**. TC3 is mostly handled by the
   interior shortcut, so there is little iteration work to offset GPU overhead.
3. **Large images benefit most from the GPU.** TC2 and TC7 both process
   8192×8192 images and obtain large speedups despite their output encoding
   time.
4. **Output time is not the same as kernel speed.** JPG encoding is serial and
   depends on file I/O, so Processing speedup is the more direct measure of
   CUDA acceleration.
5. **A block benchmark does not guarantee a universal best block.** `32×16`
   was fastest for the recorded TC2 processing run, but the default remains
   `16×16` to keep the standard build reproducible.

## 5. Discussion

### 5.1 What Worked Well

**Correctness.** The CUDA kernel preserves the serial formulas, double
precision, palette, BGR layout, and final image format. All seven test cases
produce valid images with visual agreement.

**One pixel per thread.** Coordinate calculations, interior checks, escape-time
arithmetic, iteration counters, coloring, and buffer writes are performed by
the thread that owns the pixel.

**No repeated transfers.** The kernel writes to one device buffer, and the
completed image is copied to the host once after synchronization.

**Full grid coverage.** Ceiling division and the boundary guard cover images
whose dimensions are not multiples of the selected block dimensions without
writing outside the output buffer.

### 5.2 Challenges and Unexpected Results

**CUDA is not uniformly faster.** The GPU wins on large and computation-heavy
cases, but TC1 and TC3 are slower because their GPU launch and memory overhead
is not fully amortized.

**Different pixels have different iteration counts.** A CUDA warp may contain
threads that escape quickly and threads that continue for many iterations.
Those finished threads cannot immediately be reassigned to new pixels within
the current kernel launch, so the workload is not perfectly balanced.

**Deep-zoom floating-point differences.** The CPU and GPU can produce small
differences in transcendental operations such as `sqrt`, `log`, `log2`, and
`pow`. The standard build does not use `-O1`, `-O2`, `-O3`, or similar compiler
optimization flags, as required by the assignment. Exact pixel equality was
observed for the recorded `resolution` and `abyss` checks, while some deep-zoom
cases showed small differences.

**The output stage remains serial.** CUDA accelerates rendering, but
`cv::imwrite` still encodes and writes one JPG on the host. Its duration can
vary independently from kernel processing.

### 5.3 Overhead and Its Impact on Performance

The CUDA implementation introduces several costs:

1. **Kernel launch and synchronization.** The host must launch the kernel and
   wait for completion before reading the result.
2. **Device allocation and transfer.** The output buffer is allocated on the
   device and copied back once after rendering.
3. **Warp divergence.** Threads in one warp may leave the iteration loop at
   different times because pixels escape at different iterations.
4. **Floating-point library operations.** Smooth coloring calls several
   mathematical functions for escaped pixels.
5. **Serial JPG output.** The GPU does not parallelize OpenCV file encoding.

These are possible contributors identified from the implementation and timing
structure. The measurements do not independently profile each contribution.

### 5.4 Summary

The implementation applies CUDA correctly for the tested image outputs. It
provides substantial speedup for large or iteration-heavy cases, while small
or early-exit-heavy cases remain dominated by GPU overhead. The one-thread-
per-pixel mapping is simple, the device buffer is transferred only once, and
the block benchmark provides a measured basis for selecting launch dimensions.

The OpenMP, MPI, and AVX2 reports use different execution models and
environments, so their absolute timings are not a controlled comparison with
these CUDA results.

## 6. Conclusion

The CUDA implementation processes independent Mandelbrot pixels concurrently
on an NVIDIA GPU while preserving the original image output and internal timing
boundaries.

### 6.1 Was Parallelization Effective?

Yes, for large and computation-heavy inputs. The CUDA version is substantially
faster than serial processing for TC2, TC4, TC5, TC6, and TC7. It is slower for
TC1 and TC3 because their effective computation is small relative to GPU
setup, synchronization, and transfer overhead.

### 6.2 Did It Improve Performance Significantly?

For the expensive cases, yes. The best recorded Processing speedup is 11.09×
for TC6, and the average Processing speedup across the seven recorded cases is
5.70×. This is not uniform: TC3 has a Processing speedup of only 0.13× because
the interior test avoids most of its iteration work.

### 6.3 Tradeoffs Between Computation Speed and Overhead

The main tradeoffs are kernel launch overhead, device allocation and transfer,
warp divergence, and serial JPG encoding. A larger block can improve a specific
workload, but it does not guarantee better performance for every test case.
The implementation therefore keeps the measured default configuration
reproducible and exposes block dimensions for controlled experiments.

## 7. Additional Notes

### 7.1 Potential Improvements

Use CUDA events or a profiler to separate kernel execution, synchronization,
allocation, and transfer costs in a diagnostic build. Keep the submitted
program's required `Processing`/`Output` timing split, and use an uninstrumented
build for performance comparisons.

Repeated runs should be collected alternately under similar GPU and system
conditions, then reported using a median or average. The current logs contain
one run per version, so run-to-run variation cannot be separated from the
actual implementation difference.

### 7.2 Observations on Input Sizes

Large image dimensions and expensive iteration limits provide enough
parallel work to amortize GPU overhead. A large `k` does not necessarily mean
that every pixel reaches `k`; the `abyss` case uses the interior shortcut and
therefore has a short effective computation.

The two-dimensional grid supports arbitrary positive image dimensions. If a
dimension is not divisible by the block dimension, the final block contains
threads that return through the boundary guard. Those threads do not write to
the image.

### 7.3 Further Improvements Within the Assignment Constraints

Pinned host memory, persistent allocations, CUDA events, and additional kernel
optimizations could be evaluated in future work. Any change must preserve the
serial mathematical behavior and be validated against the baseline,
particularly for deep-zoom floating-point results.

No `-O1`, `-O2`, `-O3`, `-Ofast`, or similar compiler optimization flags are
used in the application build command because the assignment prohibits them.
The block override macros change the CUDA launch configuration, not the
compiler optimization level.

### 7.4 Test Environment

| Item | Value |
|------|-------|
| Operating system | Windows host with WSL Linux environment |
| GPU | NVIDIA GeForce MX330, 2048 MiB |
| CUDA Toolkit | 12.0 |
| OpenCV | 4.6.0 |
| Default CUDA block | 16×16, 256 threads |
| Tested block configurations | 16×16, 32×8, 32×16 |
| Application build flags | No optimization flags; OpenCV flags through `pkg-config` |
| Runs per test case | 1 recorded run per version |
| Timing | Internal Processing and Output measurements, in milliseconds |

The CUDA compiler and OpenCV headers were available through WSL. Compilation
may show OpenCV warning `#611-D` from stitching headers; the warning is from
the library and does not prevent a successful CUDA build.

## 8. References

[1] NVIDIA Corporation, “CUDA C++ Programming Guide.” [Online]. Available:
[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/).
[Accessed: Oct. 6, 2026].

[2] NVIDIA Corporation, “CUDA Runtime API.” [Online]. Available:
[CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/).
[Accessed: Oct. 6, 2026].

[3] NVIDIA Corporation, “CUDA Installation Guide for Linux.” [Online].
Available:
[CUDA Linux Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
[Accessed: Oct. 6, 2026].

[4] OpenCV, “Image file reading and writing,” *OpenCV Documentation*.
[Online]. Available:
[Image codecs](https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html).
[Accessed: Oct. 6, 2026].

[5] The supplied serial implementation, `../serial/serial.cpp`.

[6] The supplied official test cases, `../test_cases/TESTCASE.MD`.

## 9. How to Run

Run these commands from the repository root unless otherwise specified.
Re-running a case replaces the corresponding JPG and stdout log.

### 9.1 Compile on a CUDA-Capable System

With `nvcc`, `pkg-config`, and OpenCV 4 installed, from the `cuda` directory:

```bash
nvcc cuda.cu -o cuda `pkg-config --cflags --libs opencv4`
```

This is the assignment's compile command without added compiler optimization
flags. The executable requires an available and configured NVIDIA GPU.

### 9.2 Compile with a Different Block Size

For example, to use a `32×16` block:

```bash
nvcc cuda.cu -o cuda \
  -DCUDA_BLOCK_X=32 -DCUDA_BLOCK_Y=16 \
  `pkg-config --cflags --libs opencv4`
```

### 9.3 Run All CUDA Test Cases

After building, remain inside `cuda/`:

```bash
mkdir -p output/parallel

./cuda 1024 1024 1000 -0.75 0.1 0.1 \
  output/parallel/v1_sprint.jpg > output/parallel/v1_sprint.txt

./cuda 8192 8192 500 1.0 0.0 0.5 \
  output/parallel/v2_resolution.jpg > output/parallel/v2_resolution.txt

./cuda 2160 2160 50000 0.0 0.0 0.5 \
  output/parallel/v3_abyss.jpg > output/parallel/v3_abyss.txt

./cuda 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 \
  output/parallel/v4_chaos.jpg > output/parallel/v4_chaos.txt

./cuda 4096 4096 20000 0.275 0.0 0.005 \
  output/parallel/v5_needle.jpg > output/parallel/v5_needle.txt

./cuda 2160 2160 30000 -0.7436438870371587 0.13182590420531197 0.00000001 \
  output/parallel/v6_denormal.jpg > output/parallel/v6_denormal.txt

./cuda 8192 8192 20000 -0.088 0.654 0.001 \
  output/parallel/v7_universal.jpg > output/parallel/v7_universal.txt
```

These commands follow the required interface:

```text
./cuda <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

### 9.4 Reproduce the Serial Baseline

From inside `cuda/`, compile the supplied serial source without optimization
flags:

```bash
g++ ../serial/serial.cpp -o serial-baseline \
  `pkg-config --cflags --libs opencv4`
```

Then run the same seven cases into the separate serial directory:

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
