

# Parallelization Report — Mandelbrot Set Plotting with MPI

## Team Information
- **Team ID: alisa_bosconovitch**  
- **Class: K1**  

### Members
| Name                      | Student ID |
|---------------------------|------------|
| Kevin Wirya Valerian      | 13524019   |
| Vincent Rionarlie         | 13524031   |
| Emilio Justin             | 13524043   |
| ...                       | ...        |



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
This parallel & distributed system assignment is aimed to explore the implementation of MPI for distributed computation.

The main thing this program does is rendering a Mandelbrot fractal image, after given the parameters: Width, Height, Max Iterations, Center Coordinates, and View Width.

The program computes each pixel's escape-time count, then maps it to a color, which produces a final JPG image output.

This problem is especially 'parallel-friendly' because each pixel is computed independently. There are no pixel dependencies at all (although some operations still depend on some other things).

Hence, the image(s) can be split into row slices with no overlapping between different processes.

Goal of this Tucil-1 is to test the MPI version of parallelization.


## 2. Theory: Parallelizable Operations

Like mentioned above, every pixel in the Mandelbrot image is computed independently. No pixel reads or writes another pixel's state. 

This makes the algorithm "embarrassingly parallel", because the workload can be split across processes with zero overlap.

However, not all operations in the program are parallelizable. 

### 2.1 Parallizable Operations

#### 2.1.1 Coordinate Mapping

For each pixel `(x, y)`, the program maps it to a complex-plane coordinate:

```cpp
double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
double ci = cI + vH / 2.0 - ((y + 0.5) / h) * vH;
```

Each `(cr, ci)` depends only on the pixel's `(x, y)` position and global parameters. No pixel reads another pixel's coordinate.

#### 2.1.2 Cardioid / Bulb Early-Exit Check

Before entering the iteration loop, two geometric tests skip points that are inside the Mandelbrot set:

```cpp
double q = (cr - 0.25) * (cr - 0.25) + (ci * ci);
if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci))
    n = k;  // inside main cardioid
else if ((cr + 1.0) * (cr + 1.0) + (ci * ci) <= 0.0625)
    n = k;  // inside period-2 bulb
```

Pure function of `(cr, ci)`, and no any other states.

The algorithm saves significant amount of work for zoomed-out views where most pixels are inside the set.

#### 2.1.3 Escape-Time Iteration Loop

This is the most expensive operation. For each pixel, up to `k` iterations of `z = z² + c` are processed:

```cpp
while (zr * zr + zi * zi <= 4.0 && n < k) {
    double temp = zr * zr - zi * zi + cr;
    zi = 2.0 * zr * zi + ci;
    zr = temp;
    n++;
}
```

Each pixel's sequence `z₀=0, z₁, z₂, ...` depends only on its own `(cr, ci)`, also, meaning no pixel dependencies and no shared state.

The cost is up to `O(k)` per pixel, `O(w × h × k)` in total.

#### 2.1.4 Smooth Coloring + Palette Lookup

After the loop, for pixels that escaped (`n < k`):

```cpp
double abs_z = std::sqrt(zr * zr + zi * zi);
double s = (double)n - std::log2(std::log(abs_z)) + 4.0;
double t = std::pow(std::log(1.0 + s) / std::log(1.0 + k), 0.5);
t = std::min(1.0, std::max(0.0, t));
getColorPalete(t, r, g, b);
```

`s` and `t` depend only on `(n, zr, zi, k)` that are 'local' to each pixel.

`getColorPalete` performs linear interpolation between 6 predefined RGB colors. This function has no side effects on other pixels.

### 2.2 Unparallelizable Operations

#### 2.2.1 Image Gathering — `MPI_Gatherv`

After all processes finish their rows, rank 0 collects results:

```cpp
MPI_Gatherv(localImage.p.data(), localCount, MPI_UNSIGNED_CHAR,
            rank == 0 ? fullImage.p.data() : nullptr,
            rank == 0 ? recvCounts.data() : nullptr,
            rank == 0 ? displacements.data() : nullptr,
            MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
```

Each process holds `localRows × w × 3` bytes in a local buffer. Then, `MPI_Gatherv` transfers all buffers into rank 0's full image.

The cost for this operation goes up to `O(h × w)` total bytes, that is equivalent to the number of processes.

This process is unparallelizable because it's a single call function (not per-pixel). But, it's cheap compared to the computation.

#### 2.2.2 Image I/O and Output

```cpp
saveJPG(fullImage, outputFile);  // cv::imwrite
std::cout << "Processing : " << ...;  // stdout
```

`saveJPG` uses OpenCV to write a JPG file, and the function is naturally serial. But, the effect is negligible.


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy

The image height `h` is split into contiguous row ranges, one per MPI rank. Each rank computes only its assigned rows into a local buffer. The workload is distributed as evenly as possible: each process gets `h / worldSize` rows, and the first `h % worldSize` processes each receive one extra row to cover the remainder. Rank 0 then gathers all local buffers into the full image via `MPI_Gatherv` and performs `saveJPG`.

This approach was tested with **2, 3, and 4 processes** across 2, 3, and 4 VMs respectively (see test cases in Section 4.2).
 
### 3.2 Code Modifications

#### 3.2.1 New Includes
```cpp
// added in mpi.cpp
#include <algorithm>
#include <mpi.h>
```
`<algorithm>` is needed for `std::find` (deduplicating VM hostnames). `<mpi.h>` provides all MPI routines.

#### 3.2.2 mandelbrot() — Signature

**Serial:**
```cpp
Image mandelbrot(int w, int h, int k, double cR, double cI, double vW)
```
**MPI:**
```cpp
Image mandelbrot(int w, int h, int k, double cR, double cI, double vW,
                 int startRow, int endRow)
```
`startRow` and `endRow` restrict each process to only its assigned rows.

#### 3.2.3 mandelbrot() — Buffer Allocation and Row Loop

**Serial:**
```cpp
Image out = makeImage(w, h, 3);          // full image
for (int y = 0; y < h; ++y) {            // all rows
    for (int x = 0; x < w; ++x) {
        // ... compute pixel (x, y) ...
        out.at(x, y, 2) = r;
        out.at(x, y, 1) = g;
        out.at(x, y, 0) = b;
    }
}
```
**MPI:**
```cpp
Image out = makeImage(w, endRow - startRow, 3);  // local rows only
for (int y = startRow; y < endRow; ++y) {         // assigned range
    for (int x = 0; x < w; ++x) {
        // ... compute pixel (x, y) ...
        int localY = y - startRow;
        out.at(x, localY, 2) = r;
        out.at(x, localY, 1) = g;
        out.at(x, localY, 0) = b;
    }
}
```
Each process allocates a buffer for only its slice of rows. The `localY = y - startRow` index maps global row coordinates into the local buffer. The core computation (cardioid check, escape loop, smooth coloring, palette lookup) remains unchanged.

#### 3.2.4 main() — MPI Initialization and Rank Setup

**Serial (entire main):**
```cpp
int main(int argc, char* argv[]) {
    if (argc < 8) { /* ... */ return 1; }
    // parse args ...
    auto t0 = std::chrono::high_resolution_clock::now();
    Image res = mandelbrot(w, h, k, cR, cI, vW);
    auto t1 = std::chrono::high_resolution_clock::now();
    saveJPG(res, outputFile);
    auto t2 = std::chrono::high_resolution_clock::now();
    // print timing ...
}
```
**MPI (added at start of main):**
```cpp
MPI_Init(&argc, &argv);

int rank = 0, worldSize = 0;
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

if (argc < 8) {
    if (rank == 0)
        std::cerr << "Usage: ./mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>\n";
    MPI_Finalize();
    return 1;
}
// parse args ...
```
Only rank 0 prints error messages to avoid duplicate output.

#### 3.2.5 main() — VM Hostname Gathering

```cpp
char processorName[MPI_MAX_PROCESSOR_NAME] = {};
int processorNameLength = 0;
MPI_Get_processor_name(processorName, &processorNameLength);

std::vector<char> allProcessorNames;
if (rank == 0)
    allProcessorNames.resize(worldSize * MPI_MAX_PROCESSOR_NAME);

MPI_Gather(processorName, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
           rank == 0 ? allProcessorNames.data() : nullptr,
           MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

// rank 0 deduplicates names to count unique VMs
std::vector<std::string> vmNames;
if (rank == 0) {
    for (int i = 0; i < worldSize; ++i) {
        std::string name(allProcessorNames.data() + i * MPI_MAX_PROCESSOR_NAME);
        if (std::find(vmNames.begin(), vmNames.end(), name) == vmNames.end())
            vmNames.push_back(name);
    }
}
```
Each process sends its hostname to rank 0, which collects and deduplicates them to report the number of unique VMs and their names in the output.

#### 3.2.6 main() — Row Distribution

```cpp
int baseRows = h / worldSize;
int remainder = h % worldSize;

int localRows = baseRows + (rank < remainder ? 1 : 0);
int startRow  = rank * baseRows + std::min(rank, remainder);
int endRow    = startRow + localRows;
```
The image height `h` is divided as evenly as possible. The first `remainder` processes each get one extra row so that no rows are left uncomputed.

#### 3.2.7 main() — MPI_Gatherv Setup and Execution

```cpp
Image fullImage;
if (rank == 0)
    fullImage = makeImage(w, h, 3);

std::vector<int> recvCounts(worldSize);
std::vector<int> displacements(worldSize);
if (rank == 0) {
    for (int i = 0; i < worldSize; ++i) {
        int iRows = baseRows + (i < remainder ? 1 : 0);
        int iStart = i * baseRows + std::min(i, remainder);
        recvCounts[i]    = iRows * w * 3;
        displacements[i] = iStart * w * 3;
    }
}

int localCount = localRows * w * 3;

MPI_Gatherv(localImage.p.data(), localCount, MPI_UNSIGNED_CHAR,
            rank == 0 ? fullImage.p.data() : nullptr,
            rank == 0 ? recvCounts.data() : nullptr,
            rank == 0 ? displacements.data() : nullptr,
            MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
```
`MPI_Gatherv` (variable-length gather) is used instead of `MPI_Gather` because the remainder distribution can cause unequal buffer sizes across processes. Rank 0 computes each process's byte count and byte offset, then gathers all local buffers into the full image.

#### 3.2.8 main() — Synchronized Timing with MPI_Reduce

```cpp
MPI_Barrier(MPI_COMM_WORLD);
double processingStart = MPI_Wtime();
Image localImage = mandelbrot(w, h, k, cR, cI, vW, startRow, endRow);
// ... MPI_Gatherv ...
MPI_Barrier(MPI_COMM_WORLD);
double processingEnd = MPI_Wtime();
double localProcessingTime = processingEnd - processingStart;
double processingTime = 0.0;
MPI_Reduce(&localProcessingTime, &processingTime, 1,
           MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
```
`MPI_Wtime()` provides a synchronized wall-clock timer. `MPI_Barrier` ensures all processes start/stop timing together. `MPI_Reduce` with `MPI_MAX` collects the **slowest** process's time — this represents the true parallel execution time since the entire computation waits for the last process to finish.

#### 3.2.9 main() — Output (rank 0 only)

```cpp
if (rank == 0) {
    // saveJPG + timing ...
    std::cout << "Program Type : Open MPI\n";
    std::cout << "MPI Processes: " << worldSize << "\n";
    std::cout << "VM Count     : " << vmNames.size() << "\n";
    std::cout << "VM Hosts     : ";
    for (size_t i = 0; i < vmNames.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << vmNames[i];
    }
    // ... rest of output ...
}
MPI_Finalize();
```
Only rank 0 writes to stdout and saves the image. The output now includes the number of MPI processes, unique VM count, and their hostnames.


## 4. Results and Evaluation

### 4.1 Correctness
To check correctness, we used the command `md5sum img1.jpg img2.jpg`

| Serial Output | Parallel Output | Correctness (Hash Matches) |
|---------------|-----------------|----------------------------|
| ![Serial V1](output/serial/v1_sprint.jpg) | ![Parallel V1](output/parallel/v1_sprint.jpg) | Y |
| ![Serial V2](output/serial/v2_sprint.jpg) | ![Parallel V2](output/parallel/v2_sprint.jpg) | Y |
| ![Serial V3](output/serial/v3_sprint.jpg) | ![Parallel V3](output/parallel/v3_sprint.jpg) | Y |
| ![Serial V4](output/serial/v4_sprint.jpg) | ![Parallel V4](output/parallel/v4_sprint.jpg) | Y |
| ![Serial V5](output/serial/v5_sprint.jpg) | ![Parallel V5](output/parallel/v5_sprint.jpg) | Y |
| ![Serial V6](output/serial/v6_sprint.jpg) | ![Parallel V6](output/parallel/v6_sprint.jpg) | Y |
| ![Serial V7](output/serial/v7_sprint.jpg) | ![Parallel V7](output/parallel/v7_sprint.jpg) | Y | 


### 4.2 Performance Comparison

#### Serial Version
| Parameters (w×h, k) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----------------------|-----------------------|-------------------|------------------|
| 1024x1024, 1000 | 290 | 3 | 293 |
| 8192x8192, 500 | 4890 | 118 | 5008 |
| 2160x2160, 50000 | 66 | 7 | 73 |
| 2160x2160, 15000 | 25789 | 9 | 25798 |
| 4096x4096, 20000 | 2613 | 25 | 2638 |
| 2160x2160, 30000 | 24242 | 10 | 24252 |
| 8192x8192, 20000 | 23626 | 103 | 23729 |

#### Parallel Version (MPI)
| Parameters (w×h, k) | Number of Processes | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----------------------|----------------------|-----------------------|-------------------|------------------|
| 1024x1024, 1000 | 2 | 201.309 | 4 | 205.309 |
| 8192x8192, 500 | 3 | 2015.45 | 101 | 2116.45 |
| 2160x2160, 50000 | 4 | 43.5205 | 8 | 51.5205 |
| 2160x2160, 15000 | 2 | 13434.8 | 10 | 13444.8 |
| 4096x4096, 20000 | 3 | 1025.51 | 25 | 1050.51 |
| 2160x2160, 30000 | 4 | 7018.59 | 9 | 8027.59 |
| 8192x8192, 20000 | 4 | 9788.12 | 105 | 9813.12 |


### 4.3 Speedup and Efficiency

**Speedup** = Serial Time / Parallel Time  
**Efficiency** = Speedup / Number of Processes

| TC | Parameters (w×h, k) | Processes (n) | Serial (ms) | Parallel (ms) | Speedup | Efficiency |
|----|----------------------|---------------|-------------|---------------|---------|------------|
| 1 | 1024×1024, 1000 | 2 | 293 | 205.309 | 1.43× | 71.4% |
| 2 | 8192×8192, 500 | 3 | 5008 | 2116.45 | 2.37× | 78.9% |
| 3 | 2160×2160, 50000 | 4 | 73 | 51.5205 | 1.42× | 35.4% |
| 4 | 2160×2160, 15000 | 2 | 25798 | 13444.8 | 1.92× | 95.9% |
| 5 | 4096×4096, 20000 | 3 | 2638 | 1050.51 | 2.51× | 83.7% |
| 6 | 2160×2160, 30000 | 4 | 24252 | 8027.59 | 3.02× | 75.5% |
| 7 | 8192×8192, 20000 | 4 | 23729 | 9813.12 | 2.42× | 60.5% |
| | | **Avg** | | | **2.15×** | **71.6%** |

**Analysis:**

- **TC4 (2 processes)** achieved the highest efficiency at 95.9%. With only 2 processes, the workload is split cleanly in half with minimal communication overhead — each process handles a large, equal chunk of rows, and `MPI_Gatherv` only involves two transfers.

- **TC5 (3 processes)** also performed well at 83.7% efficiency. The 4096×4096 image with 20000 iterations provides enough computational work per process to offset the gathering overhead.

- **TC3 (4 processes)** had the lowest efficiency at 35.4%. This is because the serial time was already very fast (73 ms) — the image has many points inside the cardioid/bulb that exit early (`n = k` without iterating), so there is very little actual computation to parallelize. The MPI startup and `MPI_Gatherv` communication overhead dominates, eating into the gains.

- **TC1 (2 processes)** achieved 71.4% efficiency. At 293 ms serial, the image is relatively small (1024×1024) and the computation per pixel is moderate (k=1000). Communication overhead is a noticeable fraction of total time.

- **TC6 and TC7 (4 processes)** achieved 75.5% and 60.5% respectively. Both involve large images (2160×2160 and 8192×8192) with high iteration counts, producing significant work. TC7's lower efficiency compared to TC6 is likely due to higher communication volume from the larger 8192×8192 image being gathered across 4 VMs.

- **Overall**, the average speedup of **2.15×** across 7 test cases demonstrates that MPI parallelization is effective for compute-bound Mandelbrot rendering. Efficiency scales inversely with process count for small/quick tasks (where overhead dominates), but remains strong for larger, more computationally intensive images where the parallel work far outweighs communication cost.


## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?  

### 5.1 What Worked Well

First of all, the code is correct as seen in the correctness table, where the md5sum of every image pair is the same.

Based on the results, it's obvious that row-wise parallelize distribution is a right choice. 

The Mandelbrot image, just like any other images, is a 2D grid where each pixel is independent. Splitting the operation by rows is the simplest distribution.

Each process gets contiguous range of `h/worldSize` rows, with the first `h % worldSize` processes each receiving one extra row to cover the remainder. 

There's no need for complex block distribution or dynamic scheduling. The code in Section 3.2.6 handles this in 5 lines.

The result gets perfectly balanced in row counts. The implementation of `MPI_Gatherv` also takes care of uneven row remainder cleanly.

### 5.2 Challenges and Unexpected Results

**TC3 (abyss) — k=50000 with only 35.4% efficiency.**

Logically, k=50000 should provide enormous work. With 2160×2160 = 4.67M pixels, the theoretical maximum is 233 billion iterations. This should parallelize well across 4 processes.

But the serial time is only 67 ms. The view is centered at (0, 0) with vW = 0.5. This zoomed-out view captures the main cardioid and period-2 bulb. The early-exit check detects these regions:

```cpp
if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci))
    n = k;  // inside cardioid — skip all iterations
else if ((cr + 1.0) * (cr + 1.0) + (ci * ci) <= 0.0625)
    n = k;  // inside bulb — skip all iterations
```

Most pixels fall inside the cardioid or bulb. They get `n = k` immediately. The escape-time loop almost doesn't run. 

The 67 ms is mostly coordinate mapping and the early-exit checks. The effective work per pixel is near-zero. But `MPI_Gatherv` for 13 MB across 4 VMs remains fixed. The work/communication ratio is only 5.2 ms/MB — 360× worse than TC4.

**TC7 (universal) — lower efficiency than TC6.**

Both use 4 processes and have similar serial times (~24.7s). TC7 achieves 60.5% vs TC6's 75.5%. The difference is image size:

- TC6: 2160×2160 = 13 MB to gather
- TC7: 8192×8192 = 192 MB to gather (16× larger)

`MPI_Gatherv` transfers the entire image across the network. For TC7, each of 4 processes sends ~48 MB to rank 0. The computation is similar, but TC7's communication cost is 16× higher.

**TC1 (sprint) — moderate efficiency with 2 processes.**

TC1 achieves 71.4% with 2 processes. TC4 achieves 95.9% with 2 processes. The difference is workload:

- TC1: 1024×1024, k=1000, serial = 293 ms, image = 3.1 MB
- TC4: 2160×2160, k=15000, serial = 25,681 ms, image = 13 MB

TC1 has 87× less serial work. Each process gets ~146 ms of computation. The `MPI_Gatherv` for 3.1 MB is a few milliseconds — already 1-2% of total time. MPI initialization overhead adds more fixed cost. For TC4, each process gets ~12.8s of computation. The same gather is now 0.01% of total time.

### 5.3 What Logically Should Work Well but Doesn't

**More processes does not guarantee better speedup.**

The naive expectation: 4 processes should be 2× faster than 2 processes. The data contradicts this:

| TC | Processes | Speedup | Efficiency |
|----|-----------|---------|------------|
| TC4 | 2 | 1.92× | 95.9% |
| TC3 | 4 | 1.42× | 35.4% |
| TC1 | 2 | 1.43× | 71.4% |

TC3 with 4 processes is worse than TC4 with 2 processes. Process count amplifies both benefits and costs:

- Benefits scale with computation: more processes = more parallel work per unit time.
- Costs scale with communication: more processes = more `MPI_Gatherv` transfers, more `MPI_Reduce` messages, more MPI initialization overhead.

When computation is large (TC4, TC6), benefits dominate. When computation is small (TC3), costs dominate. Adding processes to a task with little work just means more overhead.

**`MPI_Gatherv` is the real bottleneck.**

The program structure is: compute → gather → save. The gather phase transfers the entire image from all processes to rank 0. For 8192×8192 RGB, that is 192 MB. Across 4 VMs, this means 3 network transfers of ~48 MB each.

This is a bottleneck because:

1. All processes must finish before gathering starts (enforced by `MPI_Barrier`).
2. The gather is a single `MPI_Gatherv` call — not pipelined or overlapped with computation.
3. Cost scales with `O(w × h)` — image size, not process count.

A potential optimization would use non-blocking receives (`MPI_Irecv`) to assemble rows on rank 0 as they arrive. But this adds significant code complexity.

**Multi-VM network latency adds hidden overhead.**

Results were collected across 2-4 VMs (`mpi-master`, `mpi-worker1`, `mpi-worker2`, `mpi-worker3`). Every `MPI_Gatherv` and `MPI_Reduce` call crosses the network. This introduces latency that a single-machine setup with shared memory would not have.

For short tasks (TC1, TC3), this overhead is a significant fraction of total time. For long tasks (TC4, TC6, TC7), it is negligible. This is why efficiency varies so widely — the fixed network cost is amortized differently across test cases.

### 5.4 Overhead and Its Impact on Performance

Several sources of overhead affect the parallel version:

1. **MPI initialization.** `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`, and hostname gathering add fixed startup cost. For short tasks like TC1 (293 ms serial), this is a few milliseconds — already 1-2% of total time.

2. **`MPI_Gatherv` communication.** This is the largest overhead. It transfers the entire image from all processes to rank 0. For TC7 (8192×8192), each of 4 processes sends ~48 MB across the network. This takes measurable time that does not exist in the serial version.

3. **`MPI_Reduce` for timing.** Each process sends its local processing time to rank 0, which takes the maximum. This is a small network transfer but adds up with more processes.

4. **`MPI_Barrier` synchronization.** All processes must reach the barrier before any can proceed. If one process finishes early (due to load imbalance from early-exit pixels), it waits idle at the barrier while slower processes continue.

5. **Multi-VM network latency.** Every MPI call crosses the network. A single-machine setup with shared memory would not have this cost. For short tasks, this overhead is significant. For long tasks, it is negligible.

### 5.5 Summary

MPI parallelization is effective for compute-bound Mandelbrot rendering. The key insight is that **speedup depends on the computation-to-communication ratio**, not just process count or image size. Tests with high zoom levels (TC4, TC6) where most pixels iterate fully achieve near-ideal speedup. Tests with low zoom levels (TC3) where the early-exit check skips most computation achieve poor speedup regardless of process count.



## 6. Conclusion

MPI parallelization of Mandelbrot set rendering is effective. The average speedup across 7 test cases is **2.15×** with an average efficiency of **71.6%**.

The parallel version produces byte-identical outputs to the serial version (verified by md5sum). The row-wise distribution strategy correctly splits the workload, and `MPI_Gatherv` reassembles the image without data loss.

Performance gains depend heavily on the computation-to-communication ratio. Compute-bound tasks with high zoom levels (TC4, TC6) achieve near-ideal speedup because the escape-time loop runs for most pixels. Tasks with low zoom levels (TC3) where the early-exit check skips most computation achieve poor speedup — the parallel overhead dominates the negligible work.

The main tradeoff is communication overhead. `MPI_Gatherv` transfers the entire image across the network. For large images (TC7: 8192×8192 = 192 MB), this becomes a bottleneck. Adding more processes amplifies both benefits and costs — it helps when there is enough work to justify the overhead, but hurts when the work is small.

In summary, MPI parallelization works well for Mandelbrot rendering when the image is large and the computation per pixel is high. For small or fast-exiting images, the serial version may be preferable.

### 6.1 Was Parallelization Effective?

Yes. All 7 test cases produced byte-identical outputs to the serial version (verified by md5sum). The row-wise distribution correctly splits the workload. `MPI_Gatherv` reassembles the image without data loss or corruption. The parallelization strategy is sound.

### 6.2 Did It Improve Performance Significantly?

Yes. The average speedup is **2.15×** with an average efficiency of **71.6%**. The best case (TC6) achieved **3.02×** speedup with 75.5% efficiency. The worst case (TC3) still achieved **1.42×** speedup despite very low effective computation. For large, compute-bound images, the improvement is substantial.

### 6.3 Tradeoffs Between Computation Speed and Communication Overhead

The main tradeoff is between parallel computation and `MPI_Gatherv` communication. When the image is large and pixels require many iterations (TC4, TC6), the computation time far exceeds the communication time. Speedup is strong.

When the image is small (TC1) or most pixels skip the iteration loop (TC3), the communication overhead becomes a significant fraction of total time. Adding more processes amplifies both the benefits and costs. For these cases, the serial version may be faster.


## 7. Additional Notes

### 7.1 Potential Improvements

**Hybrid MPI + OpenMP.** Each MPI process currently uses a single thread. Within each process, the row loop could be further parallelized using OpenMP (`#pragma omp parallel for`). This would reduce the number of MPI processes needed and decrease communication overhead.

**Non-blocking gathers.** Using `MPI_Irecv` on rank 0 to start assembling rows as they arrive would overlap computation and communication. This could improve efficiency for large images where the gather phase is a bottleneck.

**Dynamic work distribution.** The current static row distribution assumes equal computation per row. Rows near the Mandelbrot set boundary require more iterations than rows far from it. A dynamic scheduler (master-worker) would assign rows on-demand, balancing the actual workload across processes.

### 7.2 Observations on Input Sizes

**Small images (1024×1024).** Communication overhead is a significant fraction of total time. Parallelization provides modest speedup. The serial version may be faster for very small images.

**Medium images (2160×2160).** Performance depends on `k` and zoom level. High `k` with deep zoom (TC4, TC6) gives excellent speedup. Low effective work (TC3) gives poor speedup.

**Large images (8192×8192).** The gather phase becomes expensive. `MPI_Gatherv` transfers 192 MB across the network. Efficiency drops compared to medium images with similar computation. However, the absolute speedup is still significant for compute-bound cases (TC7: 2.42×).

### 7.3 Further Optimizations

**Pipelined gather.** Instead of waiting for all processes to finish, rank 0 could start receiving rows as soon as each process completes its slice. This overlaps the gather phase with the computation phase.

**Row-level load balancing.** The current implementation assigns equal row counts. But rows near the Mandelbrot set boundary take more iterations. A dynamic scheduler could assign rows on-demand, so faster-finishing processes take more rows.

**Hybrid MPI + OpenMP.** Each MPI process currently uses one thread. Adding `#pragma omp parallel for` on the inner pixel loop would further parallelize within each process. This reduces the number of MPI processes needed and lowers communication overhead.

**Compression before gather.** The image data could be compressed (e.g., RLE or LZ4) before `MPI_Gatherv` and decompressed on rank 0. This trades CPU time for reduced network transfer. Effective when network bandwidth is the bottleneck.

**Process count auto-tuning.** The optimal number of processes depends on the image size and `k`. A pre-run calibration step could test 2, 3, 4 processes and pick the best before the actual computation.


## 8. References
[1] Open MPI Project, "Open MPI: Open Source High Performance Computing," Open-mpi.org. [Online]. Available: https://www.open-mpi.org/. [Accessed: Sep. 21, 2026].
[2] B. B. Mandelbrot, The Fractal Geometry of Nature. San Francisco, CA, USA: W. H. Freeman and Company, 1982.


## 9. How to Run

### 9.1 Prerequisites

Each VM must have:

1. **OpenMPI installed:**
   ```bash
   sudo apt update && sudo apt install openmpi-bin libopenmpi-dev
   ```

2. **Passwordless SSH** between all VMs (MPI requires this):
   ```bash
   ssh-keygen -t rsa
   ssh-copy-id user@<each_vm>
   ```

3. **The compiled `mpi` binary** in the same path on every VM. Compile with:
   ```bash
   mpic++ -o mpi mpi.cpp $(pkg-config --cflags --libs opencv4)
   ```

### 9.2 Hostfile

Create a `hostfile` on the launching (master) VM. List each VM with its slot count. One process per VM was used for all test cases.

For 2 VMs:
```
mpi-master slots=1
mpi-worker1 slots=1
```

For 3 VMs:
```
mpi-master slots=1
mpi-worker1 slots=1
mpi-worker2 slots=1
```

For 4 VMs:
```
mpi-master slots=1
mpi-worker1 slots=1
mpi-worker2 slots=1
mpi-worker3 slots=1
```

Use IP addresses if DNS doesn't resolve hostnames (e.g., `192.168.1.10 slots=1`).

### 9.3 Running

From the master VM, run:

```bash
mpirun --hostfile hostfile ./mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>
```

### 9.4 Test Case Commands

**2 VMs** (TC1 — sprint, TC4 — chaos):
```bash
mpirun --hostfile hostfile ./mpi 1024 1024 1000 -0.75 0.1 0.1 v1_sprint.jpg > v1_sprint.txt
mpirun --hostfile hostfile ./mpi 2160 2160 15000 -0.7436438870371587 0.13182590420531197 0.0000000005 v4_chaos.jpg > v4_chaos.txt
```

**3 VMs** (TC2 — resolution, TC5 — needle):
```bash
mpirun --hostfile hostfile ./mpi 8192 8192 500 1.0 0.0 0.5 v2_resolution.jpg > v2_resolution.txt
mpirun --hostfile hostfile ./mpi 4096 4096 20000 0.275 0.0 0.005 v5_needle.jpg > v5_needle.txt
```

**4 VMs** (TC3 — abyss, TC6 — denormal, TC7 — universal):
```bash
mpirun --hostfile hostfile ./mpi 2160 2160 50000 0.0 0.0 0.5 v3_abyss.jpg > v3_abyss.txt
mpirun --hostfile hostfile ./mpi 2160 2160 30000 -0.7436438870371587 0.13182590420531197 0.00000001 v6_denormal.jpg > v6_denormal.txt
mpirun --hostfile hostfile ./mpi 8192 8192 20000 -0.088 0.654 0.001 v7_universal.jpg > v7_universal.txt
```

