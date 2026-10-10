#include <cuda_runtime.h>

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <string>
#include <opencv2/opencv.hpp>

using namespace std;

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

// image struct
struct Image {
    int w, h, c;
    std::vector<unsigned char> p;
    unsigned char* at(int x, int y) { return &p[(y * w + x) * c]; }
    const unsigned char* at(int x, int y) const { return &p[(y * w + x) * c]; }
    unsigned char& at(int x, int y, int ch) { return at(x, y)[ch]; }
    const unsigned char& at(int x, int y, int ch) const { return at(x, y)[ch]; }
};

Image makeImage(int w, int h, int c, unsigned char fill = 0) {
    return Image{w, h, c, std::vector<unsigned char>(w * h * c, fill)};
}

// ini buat image save (jpg), ini mau di serial atau paralel gaadabedanya
void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC3, const_cast<unsigned char*>(img.p.data()));
    cv::imwrite(f, mat);
}

// ganti color palete sesuai dengan yang kalian mau
__device__ void getColorPalete(double t, unsigned char& r, unsigned char& g, unsigned char& b) {
    constexpr unsigned char colors[][3] = {
        {35, 0, 10},
        {90, 5, 15},
        {160, 20, 20},
        {220, 55, 15},
        {250, 140, 20},
        {255, 240, 160}
    };
    constexpr int lastColor = 5;

    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;

    double scaled = t * lastColor;
    int index = static_cast<int>(scaled);
    if (index == lastColor) index = lastColor - 1;
    double ratio = scaled - index;

    r = static_cast<unsigned char>(colors[index][0] +
        (colors[index + 1][0] - colors[index][0]) * ratio);
    g = static_cast<unsigned char>(colors[index][1] +
        (colors[index + 1][1] - colors[index][1]) * ratio);
    b = static_cast<unsigned char>(colors[index][2] +
        (colors[index + 1][2] - colors[index][2]) * ratio);
}

// implementasi algoritmanya menggunakan CUDA
__global__ void mandelbrotKernel(unsigned char* pixels, int w, int h, int k,
    double cR, double cI, double vW, double vH) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) {
        return;
    }

    double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
    double ci = cI + vH / 2.0 - ((y + 0.5) / h) * vH;

    int n = 0;
    double zr = 0.0;
    double zi = 0.0;
    double q = (cr - 0.25) * (cr - 0.25) + (ci * ci);
    if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci)) {
        n = k;
    } else if ((cr + 1.0) * (cr + 1.0) + (ci * ci) <= 0.0625) {
        n = k;
    }

    while (zr * zr + zi * zi <= 4.0 && n < k) {
        double temp = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = temp;
        n++;
    }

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
}

// implementasi algoritmanya
Image mandelbrot(int w, int h, int k, double cR, double cI, double vW) {
    Image out = makeImage(w, h, 3);
    size_t imageBytes = static_cast<size_t>(w) * static_cast<size_t>(h) * out.c;
    double vH = vW * (double)h / (double)w;

    unsigned char* devicePixels = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&devicePixels), imageBytes) !=
        cudaSuccess) {
        return Image{};
    }

    dim3 block(CUDA_BLOCK_X, CUDA_BLOCK_Y);
    dim3 grid(
        (static_cast<unsigned int>(w) + block.x - 1) / block.x,
        (static_cast<unsigned int>(h) + block.y - 1) / block.y);

    mandelbrotKernel<<<grid, block>>>(
        devicePixels, w, h, k, cR, cI, vW, vH);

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

    cudaFree(devicePixels);
    return out;
}

int main(int argc, char* argv[]) {
    if (argc < 8) {
        std::cerr << "Usage: ./cuda <w> <h> <k> <cR> <cI> <vW> "
                     "<output.jpg> > <output.txt>\n";
        return 1;
    }

    int w = std::stoi(argv[1]);
    int h = std::stoi(argv[2]);
    int k = std::stoi(argv[3]);
    double cR = std::stod(argv[4]);
    double cI = std::stod(argv[5]);
    double vW = std::stod(argv[6]);
    std::string outputFile = argv[7];

    if (w <= 0 || h <= 0 || k <= 0 || vW <= 0.0) {
        std::cerr << "Error: w, h, k, vW must be > 0\n";
        return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image res = mandelbrot(w, h, k, cR, cI, vW);
    auto t1 = std::chrono::high_resolution_clock::now();
    if (res.p.empty()) {
        return 1;
    }
    saveJPG(res,outputFile);
    auto t2 = std::chrono::high_resolution_clock::now();

    auto tProc = std::chrono::duration_cast<std::chrono::milliseconds>(
        t1 - t0).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(
        t2 - t1).count();

    std::cout << "================ Mandelbrot Fractal Rendering ================\n";
    std::cout << "Program Type : CUDA\n";
    std::cout << "Block Size   : " << CUDA_BLOCK_X << "x"
              << CUDA_BLOCK_Y << "\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Width        : " << w << "\n";
    std::cout << "Height       : " << h << "\n";
    std::cout << "Max Iteration: " << k << "\n";
    std::cout << "Center Real  : " << cR << "\n";
    std::cout << "Center Imag  : " << cI << "\n";
    std::cout << "View Width   : " << vW << "\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << "  Processing : " << tProc << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";
}
