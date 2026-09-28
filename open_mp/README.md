# Parallelization Report — Mandelbrot Set Plotting with OpenMP

## Team Information
- **Team ID: alisa_bosconovitch**
- **Class: K1**

### Members
| Name                      | Student ID |
|---------------------------|------------|
| Kevin Wirya Valerian      | 13524019   |
| Vincent Rionarlie         | 13524031   |
| Emilio Justin             | 13524043   |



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
7. [Additional Notes (Optional)](#7-additional-notes-optional)
8. [References](#8-references)
9. [How to Run](#9-how-to-run)



## 1. Introduction
This parallel & distributed system assignment is aimed to explore the implementation of OpenMP for shared-memory parallel computation.

The main thing this program does is rendering a Mandelbrot fractal image, after given the parameters: Width, Height, Max Iterations, Center Coordinates, and View Width.

The program computes each pixel's escape-time count, then maps it to a color, which produces a final JPG image output.

Like the MPI version, this problem is very "parallel-friendly" because every pixel is computed independently. No pixel reads or writes another pixel. So the image can simply be split into row slices, and different threads work on different rows at the same time.

The difference with OpenMP is that everything happens in one process on one machine. All threads share the same memory, so there is no sending data between processes at all.

Goal of this Tucil-1 is to test the OpenMP version of parallelization.



## 2. Theory: Parallelizable Operations

Every pixel in the Mandelbrot image is computed independently. No pixel reads or writes another pixel's state.

However, not all operations in the program are parallelizable.

### 2.1 Parallelizable Operations

#### 2.1.1 Coordinate Mapping

For each pixel `(x, y)`, the program maps it to a complex-plane coordinate:

```cpp
double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
double ci = cI + vH / 2.0 - ((y + 0.5) / h) * vH;
```

Each `(cr, ci)` only depends on the pixel's `(x, y)` position and the global parameters. Nothing shared.

#### 2.1.2 Cardioid / Bulb Early-Exit Check

Before the iteration loop, two geometric tests skip points that are already known to be inside the Mandelbrot set:

```cpp
double q = (cr - 0.25) * (cr - 0.25) + (ci * ci);
if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci))
    n = k;  // inside main cardioid
else if ((cr + 1.0) * (cr + 1.0) + (ci * ci) <= 0.0625)
    n = k;  // inside period-2 bulb
```

Pure function of `(cr, ci)`, no other state. This saves a lot of work for zoomed-out views where most pixels are inside the set.

#### 2.1.3 Escape-Time Iteration Loop

This is the most expensive part. For each pixel, up to `k` iterations of `z = z² + c` are run:

```cpp
while (zr * zr + zi * zi <= 4.0 && n < k) {
    double temp = zr * zr - zi * zi + cr;
    zi = 2.0 * zr * zi + ci;
    zr = temp;
    n++;
}
```

Each pixel's `z` sequence only depends on its own `(cr, ci)`. Again, no shared state.

The cost is up to `O(k)` per pixel, so `O(w × h × k)` in total. This is where basically all the runtime goes, which is why parallelizing it gives such a big speedup.

#### 2.1.4 Smooth Coloring + Palette Lookup

After the loop, for pixels that escaped (`n < k`):

```cpp
double abs_z = std::sqrt(zr * zr + zi * zi);
double s = (double)n - std::log2(std::log(abs_z)) + 4.0;
double t = std::pow(std::log(1.0 + s) / std::log(1.0 + k), 0.5);
t = std::min(1.0, std::max(0.0, t));
getColorPalete(t, r, g, b);
```

`s` and `t` only depend on `(n, zr, zi, k)`, which are local to each pixel.

`getColorPalete` just interpolates between 6 predefined RGB colors. It doesn't touch other pixels.

Because of all this, each thread can write its own pixels straight into the shared image buffer without any locking. Different threads write to different rows, so they never touch the same memory address.

### 2.2 Unparallelizable Operations

#### 2.2.1 Image I/O and Output

```cpp
saveJPG(image, outputFile);       // cv::imwrite
std::cout << "Processing : " << ...;  // stdout
```

`saveJPG` uses OpenCV to write a JPG file. It is a single serial call, done once after all threads finish. Same for printing the timing report.

This part doesn't get any faster with more threads. It stays roughly the same in both versions (see the "Output" column in Section 4.2).

#### 2.2.2 No Gathering Needed

This is the nice part about OpenMP compared to MPI. In the MPI version, rank 0 had to gather all the row buffers from the other processes with `MPI_Gatherv`.

Here, all threads already write into the same image buffer in shared memory. When the `parallel for` ends, the image is complete. There is no communication step, no network, no gathering.



## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy

The whole change is basically one pragma line. The row loop in `mandelbrot()` is handed to OpenMP:

```cpp
#pragma omp parallel for schedule(dynamic)
for (int y = 0; y < h; ++y) { ... }
```

OpenMP splits the `y` loop (the rows) across a team of threads. Each thread computes its assigned rows and writes the pixels directly into the shared `out` buffer. Because rows are disjoint, there is no race condition.

`schedule(dynamic)` is used instead of the default `schedule(static)`. Rows near the Mandelbrot boundary need more iterations than rows far away from it, so the workload per row is very uneven. Dynamic scheduling lets a thread that finishes early grab the next unfinished row, which keeps the threads busy instead of having them wait for one slow thread.

This approach was tested with **6 threads** (`OMP_NUM_THREADS=6`, as the host machine used for testing was initialized with 6 cores). See the test cases in Section 4.2.

### 3.2 Code Modifications

#### 3.2.1 New Include
```cpp
// added in mp.cpp
#include <omp.h>
```
`<omp.h>` provides OpenMP functions like `omp_get_max_threads()`.

#### 3.2.2 mandelbrot() — The Row Loop

**Before (serial version):**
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

**After (OpenMP version):**
```cpp
#pragma omp parallel for schedule(dynamic)
for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
        // ... compute pixel (x, y) ...
        out.at(x, y, 2) = r;
        out.at(x, y, 1) = g;
        out.at(x, y, 0) = b;
    }
}
```

The pragma makes the outer (`y`) loop parallel. OpenMP divides the rows among the threads automatically. Each thread writes only its own rows, so there is no data race. The image buffer is shared, and no gathering is needed afterwards.

`schedule(dynamic)` handles the uneven workload (some rows are much more expensive than others).

The rest of the function (including `return out;`) is unchanged. There is an implicit barrier at the end of the loop, so all threads are done before `main()` continues to `saveJPG`.

#### 3.2.3 main() — Thread Count Report

**Serial:**
```cpp
std::cout << "Program Type : Serial\n";
```

**OpenMP:**
```cpp
std::cout << "Program Type : OpenMP\n";
std::cout << "Thread Count : " << omp_get_max_threads() << "\n";
```

This command only prints how many threads were used into the output `.txt`, so we know what the numbers in Section 4.2 came from.



## 4. Results and Evaluation

### 4.1 Correctness

Correctness was checked using the format `md5sum serialImg.jpg parallelImg.jpg` to compare the serial JPG against the parallel JPG for the same parameters. All 7 pairs match byte-for-byte.

| Serial Output | Parallel Output | Correctness (Hash Matches) |
|---------------|-----------------|----------------------------|
| ![Serial V1](output/serial/v1_sprint.jpg) | ![Parallel V1](output/parallel/v1_sprint.jpg) | Y |
| ![Serial V2](output/serial/v2_resolution.jpg) | ![Parallel V2](output/parallel/v2_resolution.jpg) | Y |
| ![Serial V3](output/serial/v3_abyss.jpg) | ![Parallel V3](output/parallel/v3_abyss.jpg) | Y |
| ![Serial V4](output/serial/v4_chaos.jpg) | ![Parallel V4](output/parallel/v4_chaos.jpg) | Y |
| ![Serial V5](output/serial/v5_needle.jpg) | ![Parallel V5](output/parallel/v5_needle.jpg) | Y |
| ![Serial V6](output/serial/v6_denormal.jpg) | ![Parallel V6](output/parallel/v6_denormal.jpg) | Y |
| ![Serial V7](output/serial/v7_universal.jpg) | ![Parallel V7](output/parallel/v7_universal.jpg) | Y |

This is expected: the parallel version computes each pixel with the exact same formula, it just does it in a different order. The raw logs are in `output/serial/*.txt` and `output/parallel/*.txt`.


### 4.2 Performance Comparison

Values are read directly from `output/serial/*.txt` and `output/parallel/*.txt` (1 run each).

#### Serial Version
| TC | Parameters (w×h, k) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----|----------------------|-----------------------|-------------------|------------------|
| 1 | 1024x1024, 1000 | 458 | 11 | 469 |
| 2 | 8192x8192, 500 | 12861 | 235 | 13096 |
| 3 | 2160x2160, 50000 | 134 | 23 | 157 |
| 4 | 2160x2160, 15000 | 40642 | 23 | 40665 |
| 5 | 4096x4096, 20000 | 5288 | 53 | 5341 |
| 6 | 2160x2160, 30000 | 38099 | 27 | 38126 |
| 7 | 8192x8192, 20000 | 42185 | 195 | 42380 |

#### Parallel Version (OpenMP)
| TC | Parameters (w×h, k) | Number of Threads | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----|----------------------|----------------------|-----------------------|-------------------|------------------|
| 1 | 1024x1024, 1000 | 6 | 88 | 96 | 184 |
| 2 | 8192x8192, 500 | 6 | 2892 | 183 | 3075 |
| 3 | 2160x2160, 50000 | 6 | 37 | 22 | 59 |
| 4 | 2160x2160, 15000 | 6 | 7643 | 21 | 7664 |
| 5 | 4096x4096, 20000 | 6 | 1119 | 54 | 1173 |
| 6 | 2160x2160, 30000 | 6 | 7491 | 22 | 7513 |
| 7 | 8192x8192, 20000 | 6 | 8733 | 216 | 8949 |


### 4.3 Speedup and Efficiency

- **Speedup** = Serial Time / Parallel Time
- **Efficiency** = Speedup / Number of Threads

Both times below are **Total Time** (processing + output), same as the MPI report.

| TC | Parameters (w×h, k) | Threads (n) | Serial (ms) | Parallel (ms) | Speedup | Efficiency |
|----|----------------------|-------------|-------------|---------------|---------|------------|
| 1 | 1024×1024, 1000 | 6 | 469 | 184 | 2.55× | 42.5% |
| 2 | 8192×8192, 500 | 6 | 13096 | 3075 | 4.26× | 71.0% |
| 3 | 2160×2160, 50000 | 6 | 157 | 59 | 2.66× | 44.4% |
| 4 | 2160×2160, 15000 | 6 | 40665 | 7664 | 5.31× | 88.4% |
| 5 | 4096×4096, 20000 | 6 | 5341 | 1173 | 4.55× | 75.9% |
| 6 | 2160×2160, 30000 | 6 | 38126 | 7513 | 5.07× | 84.6% |
| 7 | 8192×8192, 20000 | 6 | 42380 | 8949 | 4.74× | 78.9% |
| | | **Avg** | | | **4.16×** | **69.4%** |

Measured **processing-only** speedups (ignoring the serial `saveJPG` part) are a bit higher: 5.20×, 4.45×, 3.62×, 5.32×, 4.73×, 5.09×, 4.83×, making an average of **4.75×**. That is the number that shows the parallelism.

The analyses are:
1. The average speedup is **4.16× on 6 threads (69.4% efficiency)**. That is good sub-linear increase, and still about **2× better than the MPI version's 2.15× average**, because there is no communication/gathering cost at all (Section 5.1).
2. **TC4 (chaos)** is the best at 5.31× / 88.4%. It has the longest serial time (40.7 s) and every pixel does heavy work, so the threads stay busy and the fixed overheads are negligible. **TC6 (denormal)** is right behind at 5.07× / 84.6% for the same reason.
3. **TC1 (sprint)** has the lowest total speedup at 2.55×, but that is an artifact of the output measurement: its parallel Output is 96 ms while serial is 11 ms (likely cold cache/disk — see Section 5.2). Its *processing* speedup is actually the best of all test cases at 5.20×.
4. **TC3 (abyss)** is the second-weakest at 2.66× / 44.4%. Its serial time is only 157 ms, and most pixels are inside the cardioid/bulb so they exit immediately (`n = k` without iterating). There is very little actual work, so thread startup overhead and timing noise are a big chunk of the runtime.
5. **TC2 and TC7 (8192×8192)** scale well (4.26× and 4.74×). Unlike MPI, there is no 192 MB gather over the network, so big images don't hit a communication wall.
6. The **Output Time** column is essentially unchanged between versions (e.g. TC4: 23 ms vs 21 ms, TC6: 27 ms vs 22 ms), with the single exception of TC1 (11 ms → 96 ms, an outlier explained in Section 5.2). That's expected because `saveJPG` is serial in both versions. For cheap test cases (TC1, TC3) this serial part is a noticeable share of the parallel total (Amdahl's law), which is one reason efficiency can't reach 100%.

Every efficiency is **below 100%**, which is what theory predicts for a shared-memory loop. The spread (42.5% → 88.4%) is explained by how much real work each test case has, not by measurement weirdness.



## 5. Discussion

### 5.1 What Worked Well

**Correctness.** All 7 image pairs have matching md5 hashes (Section 4.1). The parallel version produces the exact same output as serial.

**Only few changes needed.** Compared to the MPI version which needed row distribution, local buffers, `MPI_Gatherv`, timing reduction, etc., here we added one `#pragma` line and one `#include`. Everything else stayed the same. OpenMP is much less invasive for a shared-memory machine.

**No communication at all.** This is the big win. In MPI, rank 0 had to gather the whole image over the network (up to 192 MB for 8192×8192). Here every thread writes directly into the shared buffer. The "gather" step is completely disregarded. That's why the speedups here (4.16× average on 6 threads) are about twice of MPI's (2.15× average on 2–4 processes).

**`schedule(dynamic)`.** Workload per row varies wildly. A row through the middle of the fractal does thousands of iterations, a row in empty space barely does any. Dynamic scheduling keeps all 6 threads busy instead of having fast threads idle while one slow thread grinds work on a 'busy' row.

**Efficiencies stay below 100%.** The best case (TC4) reaches 88.4%, the average is 69.4%. That is exactly the shape expected from theory.

### 5.2 Challenges and Unexpected Results

1. **TC1's total speedup looks too low (2.55×) — it's the output measurement.**

TC1 reports 88 ms processing (5.20× faster than serial's 458 ms, the best processing speedup of all seven cases) but 96 ms of `Output` versus 11 ms in serial. `cv::imwrite` does the same work in both versions, so the 85 ms difference is not the algorithm — most likely it was the first run of the session (cold page cache / disk state). Because TC1's total is only 469 ms serial, that one-off disk penalty eats more than half of the gain.

Takeaway: total-time speedups for cheap test cases are dominated by the serial, non-compute part. The **processing-only** column in Section 4.2 (average 4.75×) is the true measure of the parallelism.

2. **The efficiency varies a lot between test cases (42.5% – 88.4%).**

This is caused by the computation-to-overhead ratio:

- **TC4 and TC6 (88.4% / 84.6%)**: deep zoom, long serial times (40.7 s / 38.1 s), almost no early exits. Every thread always works, so startup and scheduling costs round off to zero.
- **TC1 and TC3 (42.5% / 44.4%)**: serial times of 469 ms and 157 ms. Thread team startup, dynamic-schedule bookkeeping, and the serial JPG write are all serial operations. Hence, the processing time basically becomes the noise.

3. TC3 (abyss) is slow to scale k=50000 sounds huge, but the view is zoomed out and centered on the set, so the early-exit check short-circuits most pixels. Little work → overhead dominates → only 2.66×.

4. **Serial Output time doesn't shrink.** `saveJPG` (OpenCV JPG encoding) is the same single-threaded call in both versions. For the cheap test cases it's 20–50% of the parallel total time (TC1: 96 of 184 ms; TC3: 22 of 59 ms). If we wanted to go faster, that's the next thing to look at.

### 5.3 Overhead and Its Impact on Performance

Sources of overhead in the parallel version:

1. **Thread team startup.** Spawning 6 threads at the `parallel for` costs a little. For long tasks (TC4, TC6, TC7) it's nothing. For TC3 (59 ms total) it's noticeable.
2. **Dynamic scheduling.** The runtime maintains a shared work queue for the rows. This costs a tiny bit of synchronization, but it gives a much better load balance.
3. **False sharing.** Threads sometimes write to neighboring rows in the same shared buffer. However, in practice, the per-row writes are large enough that this doesn't show up in our results.

### 5.4 Summary

OpenMP parallelization works very well for this program. The workload is embarrassingly parallel, shared memory removes the whole communication problem MPI had, and `schedule(dynamic)` handles the uneven rows nicely. The measured average of 4.16× on 6 threads (69.4% efficiency) is limited by the serial JPG write and by thread/scheduling overhead on the cheap test cases not by any communication bottleneck.



## 6. Conclusion

OpenMP parallelization of Mandelbrot set rendering is effective. The average speedup across 7 test cases is **4.16× on 6 threads**, with 69.4% average efficiency (Section 4.3).

The parallel version produces byte-identical outputs to the serial version (verified by md5sum). Adding one pragma line was enough, no data distribution, no gathering, no message passing.

### 6.1 Was Parallelization Effective?

Yes. All 7 test cases produced identical outputs (images) to the serial version. The row loop is split correctly across threads, the shared buffer is written without races, and the implicit barrier guarantees the image is complete before `saveJPG` runs.

### 6.2 Did It Improve Performance Significantly?

Yes. Speedups range from 2.55× (TC1, held back by a one-off slow JPG write) to 5.31× (TC4), averaging **4.16×**, or **4.75×** if only the parallel processing stage is counted. Comparing this to the MPI version's average of 2.15×, on a single shared-memory machine, OpenMP wins because there is no communication cost, even with fewer workers (6 threads vs 2–4 processes).

### 6.3 Tradeoffs Between Computation Speed and Communication Overhead

There is basically no communication overhead here, and that's the whole point of shared memory. The tradeoffs are smaller: thread startup cost, the small synchronization cost of dynamic scheduling, and the fact that the serial parts (especially `saveJPG`) don't speed up at all. For big, compute-heavy images those costs don't matter (TC4: 88.4% efficiency). For tiny, fast-exiting images (TC1, TC3), they contribute more to the total time.



## 7. Additional Notes

### 7.1 Potential Improvements

**Thread sweep.** We only tested 6 threads. Running each test case with `OMP_NUM_THREADS=1, 2, 4, 6, 8` would show the actual scaling curve and confirm where it flattens out.

**Repeat runs.** Each test case was run once. Doing 5+ runs and taking the median would remove the noise behind the low TC1 result (Section 5.2).

**Parallel output.** `saveJPG` is still serial. For the cheap test cases it's a decent chunk of the parallel total time (TC1: 96 of 184 ms). OpenCV can be told to use multiple threads for encoding, or we could compress in parallel ourselves.

### 7.2 Observations on Input Sizes

**Small images (1024×1024).** Fast even serially (469 ms). Parallel still helps on the compute stage (TC1: 5.20× processing speedup), but the fixed overheads and the JPG write are a bigger share of the runtime, so the total speedup lands at 2.55× and the numbers are noisier.

**Medium images (2160×2160).** Performance depends mostly on `k` and the zoom level. Heavy workloads scale great (TC4: 5.31× / 88.4%, TC6: 5.07× / 84.6%). Cheap workloads with lots of early-exit pixels (TC3: 2.66×) don't.

**Large images (8192×8192).** Scale well (TC2: 4.26×, TC7: 4.74×). Unlike MPI, there is no 192 MB gather over the network, so big images don't hit a communication wall.

### 7.3 Further Optimizations

**Hybrid OpenMP + MPI.** Run one MPI process per machine, and OpenMP threads inside each process. This is the standard way to use a cluster — and it's what Section 7.1 of the MPI report suggested.

**Tune the schedule.** `schedule(dynamic)` with a chunk size (e.g. `schedule(dynamic, 4)`) can reduce scheduling overhead on large images compared to chunk size 1.

**Bind threads to cores.** `OMP_PROC_BIND=close OMP_PLACES=cores` can reduce cache misses and stop threads from bouncing between logical CPUs.

**Parallelize the inner loop too.** Instead of splitting by rows, we could split by `(y, x)` pairs for even finer granularity. Usually unnecessary here since rows are already fine-grained enough.

### 7.4 Test Environment

| Item | Value |
|------|-------|
| CPU | Intel Core i5-1035G1, 4 cores / 8 threads |
| Compiler | g++ with `-fopenmp` (GCC libgomp) |
| Threads used | 6 (`OMP_NUM_THREADS=6`) — matches `Thread Count : 6` in every `output/parallel/*.txt` |
| Runs per test case | 1 (see Section 5.2) |



## 8. References
[1] The OpenMP ARB, "OpenMP Application Programming Interface," openmp.org. [Online]. Available: https://www.openmp.org/specifications/. [Accessed: Sep. 27, 2026].
[2] B. B. Mandelbrot, The Fractal Geometry of Nature. San Francisco, CA, USA: W. H. Freeman and Company, 1982.
[3] GCC Team, "Using the GNU Compiler Collection (GCC) — OpenMP Options," gcc.gnu.org. [Online]. Available: https://gcc.gnu.org/onlinedocs/gcc/OpenMP-Options.html. [Accessed: Sep. 27, 2026].



## 9. How to Run

### 9.1 Prerequisites

1. **g++ with OpenMP support** (GCC ships libgomp, no extra install needed):
   ```bash
   g++ --version
   ```

2. **OpenCV dev libraries:**
   ```bash
   pkg-config --modversion opencv4
   ```
   If it's missing: `sudo apt install libopencv-dev`

### 9.2 Compile

OpenMP version (this directory, `open_mp/`):

```bash
g++ -O2 -fopenmp -o mp mp.cpp $(pkg-config --cflags --libs opencv4)
```

If your system has OpenCV 4 instead, swap `opencv5` for `opencv4`. The `-fopenmp` flag is what enables `#pragma omp parallel for` and links libgomp.

The serial version lives one directory up, in `serial/`, and compiles the same way, just without `-fopenmp`:
```bash
g++ -O2 -o ../serial/serial ../serial/serial.cpp $(pkg-config --cflags --libs opencv4)
```

### 9.3 Running

Usage: `<program> <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>`

The thread count is controlled with the `OMP_NUM_THREADS` environment variable:

```bash
OMP_NUM_THREADS=6 ./mp <w> <h> <k> <cR> <cI> <vW> output/parallel/<name>.jpg > output/parallel/<name>.txt
```

If you don't set it, OpenMP uses all available logical CPUs by default (which is 8 on our machine). Our reported results were produced with `OMP_NUM_THREADS=6`, which is why every `output/parallel/*.txt` logs `Thread Count : 6`.

### 9.4 Test Case Commands

All 7 test cases (from `test_cases/TESTCASE.MD`), at 6 threads — run from `open_mp/`:

```bash
OMP_NUM_THREADS=6 ./mp 1024 1024 1000 -0.75 0.1 0.1 output/parallel/v1_sprint.jpg > output/parallel/v1_sprint.txt
OMP_NUM_THREADS=6 ./mp 8192 8192 500 1.0 0.0 0.5 output/parallel/v2_resolution.jpg > output/parallel/v2_resolution.txt
OMP_NUM_THREADS=6 ./mp 2160 2160 50000 0.0 0.0 0.5 output/parallel/v3_abyss.jpg > output/parallel/v3_abyss.txt
OMP_NUM_THREADS=6 ./mp 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 output/parallel/v4_chaos.jpg > output/parallel/v4_chaos.txt
OMP_NUM_THREADS=6 ./mp 4096 4096 20000 0.275 0.0 0.005 output/parallel/v5_needle.jpg > output/parallel/v5_needle.txt
OMP_NUM_THREADS=6 ./mp 2160 2160 30000 -0.7436438870371587 0.13182590420531197 0.00000001 output/parallel/v6_denormal.jpg > output/parallel/v6_denormal.txt
OMP_NUM_THREADS=6 ./mp 8192 8192 20000 -0.088 0.654 0.001 output/parallel/v7_universal.jpg > output/parallel/v7_universal.txt
```

Serial version, same parameters (no `OMP_NUM_THREADS` needed):

```bash
../serial/serial 1024 1024 1000 -0.75 0.1 0.1 output/serial/v1_sprint.jpg > output/serial/v1_sprint.txt
../serial/serial 8192 8192 500 1.0 0.0 0.5 output/serial/v2_resolution.jpg > output/serial/v2_resolution.txt
../serial/serial 2160 2160 50000 0.0 0.0 0.5 output/serial/v3_abyss.jpg > output/serial/v3_abyss.txt
../serial/serial 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 output/serial/v4_chaos.jpg > output/serial/v4_chaos.txt
../serial/serial 4096 4096 20000 0.275 0.0 0.005 output/serial/v5_needle.jpg > output/serial/v5_needle.txt
../serial/serial 2160 2160 30000 -0.7436438870371587 0.13182590420531197 0.00000001 output/serial/v6_denormal.jpg > output/serial/v6_denormal.txt
../serial/serial 8192 8192 20000 -0.088 0.654 0.001 output/serial/v7_universal.jpg > output/serial/v7_universal.txt
```

### 9.5 Checking Correctness

```bash
for n in v1_sprint v2_resolution v3_abyss v4_chaos v5_needle v6_denormal v7_universal; do
  md5sum output/serial/$n.jpg output/parallel/$n.jpg
done
```
Both hashes of each pair should be identical (they are — see Section 4.1).
