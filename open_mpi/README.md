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
Provide a short description of the purpose of this assignment, the Mandelbrot set plotting algorithm in the given code, and the goal of applying MPI parallelization.

Note that unlike the Sobel edge detection task, this program does **not** take an image as input — it *generates* an image purely from computed pixel values (the escape-time / Mandelbrot iteration count), then writes it out as a JPG. This means the workload to parallelize is the per-pixel iteration computation itself, not any image-processing step on existing pixel data.



## 2. Theory: Parallelizable Operations
Explain which operations or functions in the program can be parallelized and why.  
Examples:
- Each pixel's iteration count is independent → rows can be split across MPI processes.
- `saveJPG` is not parallelized → only rank 0 assembles and writes the final image.
## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Describe how the workload is divided among MPI processes (e.g., row-wise distribution, block distribution). Mention how many processes you tested.
 
Suggested approach: split the image height `h` into contiguous row ranges, one per rank. Each rank computes only its assigned rows into a local buffer. Rank 0 then gathers all local buffers (e.g., via `MPI_Gather` or `MPI_Send`/`MPI_Recv`) into the full image buffer and performs `saveJPG`.
 
### 3.2 Code Modifications
Document the changes you made to the code. Use **before vs after** snippets and provide explanations.
 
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
 
**After (parallel version with MPI — row distribution example):**
```cpp
int rowsPerProcess = h / world_size;
int startRow = rank * rowsPerProcess;
int endRow   = (rank == world_size - 1) ? h : (startRow + rowsPerProcess);
 
std::vector<unsigned char> localBuf((endRow - startRow) * w * 3);
 
for (int y = startRow; y < endRow; ++y) {
    for (int x = 0; x < w; ++x) {
        // ... compute pixel (x, y) ...
        int localY = y - startRow;
        localBuf[(localY * w + x) * 3 + 2] = r;
        localBuf[(localY * w + x) * 3 + 1] = g;
        localBuf[(localY * w + x) * 3 + 0] = b;
    }
}
 
// gather all ranks' rows into rank 0's full image buffer
MPI_Gather(localBuf.data(), localBuf.size(), MPI_UNSIGNED_CHAR,
           rank == 0 ? out.p.data() : nullptr, localBuf.size(), MPI_UNSIGNED_CHAR,
           0, MPI_COMM_WORLD);
```
 
**Explanation of changes:**
- Rows are split by `rank`/`world_size`; each process only computes its own slice into `localBuf`.
- `MPI_Gather` (or `MPI_Gatherv` for uneven splits) collects all ranks' rows into the full image on rank 0.
- Only rank 0 calls `saveJPG`.


## 4. Results and Evaluation

### 4.1 Correctness
- Did the parallel version produce the same output image as the serial version?  
- Since there is no input image (the image is generated, not read), correctness is verified by comparing the **serial output** against the **parallel output** for the same parameters (`w`, `h`, `k`, `cR`, `cI`, `vW`).

Example (replace with actual images):

| Serial Output | Parallel Output |
|---------------|-----------------|
| ![serial](path/to/serial_output.jpg) | ![parallel](path/to/parallel_output.jpg) |



### 4.2 Performance Comparison

#### Serial Version
| Parameters (w×h, k) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----------------------|-----------------------|-------------------|------------------|
|                      |                       |                   |                  |
|                      |                       |                   |                  |
|                      |                       |                   |                  |

#### Parallel Version (MPI)
| Parameters (w×h, k) | Number of Processes | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|----------------------|----------------------|-----------------------|-------------------|------------------|
|                      | 2                    |                       |                   |                  |
|                      | 4                    |                       |                   |                  |
|                      | 8                    |                       |                   |                  |
|                      | 2                    |                       |                   |                  |
|                      | 4                    |                       |                   |                  |
|                      | 8                    |                       |                   |                  |



### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / Number of Processes  



## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?  



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?  



## 7. Additional Notes (Optional)
- Suggestions for further improvement (e.g., using hybrid MPI + OpenMP).  
- Observations for different input sizes (small vs large images).  
- Any optimizations beyond the basic parallelization.  



## 8. References
List any references you used (books, lecture notes, research papers, or online sources).



## 9. How to Run
