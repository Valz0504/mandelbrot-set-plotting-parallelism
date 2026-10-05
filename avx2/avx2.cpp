#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <string>
#include <algorithm>
#include <cstdint>
#include <immintrin.h>
#include <opencv2/opencv.hpp>

using namespace std;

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
inline void getColorPalete(double t, unsigned char& r, unsigned char& g, unsigned char& b) {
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

// implementasi algorimta nya
Image mandelbrot(int w, int h, int k, double cR, double cI, double vW) {
    Image out = makeImage(w, h, 3);
    double vH = vW * (double)h / (double)w;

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
            __m256d zr = zero;
            __m256d zi = zero;
            __m256d active = _mm256_andnot_pd(interior, valid);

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

            double zrValues[4], ziValues[4];
            std::int64_t iterations[4];
            _mm256_storeu_pd(zrValues, zr);
            _mm256_storeu_pd(ziValues, zi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(iterations), n);

            // Pewarnaan tetap per piksel menggunakan rumus serial.
            for (int lane = 0; lane < lanes; ++lane) {
                unsigned char r = 0, g = 0, b = 0;
                if (iterations[lane] < k) {
                    double real = zrValues[lane];
                    double imag = ziValues[lane];
                    double abs_z = std::sqrt(real * real + imag * imag);
                    double s = (double)iterations[lane] - std::log2(std::log(abs_z)) + 4.0;
                    double t = std::pow(std::log(1.0 + s) / std::log(1.0 + k), 0.5);

                    t = std::min(1.0, std::max(0.0, t));
                    getColorPalete(t, r, g, b);
                }

                out.at(x + lane, y, 2) = r;
                out.at(x + lane, y, 1) = g;
                out.at(x + lane, y, 0) = b;
            }
            x += lanes;
        }
    }
    return out;
}

int main(int argc,char*argv[]){
    if (argc < 8) {
        std::cerr << "Usage: ./avx2 <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>\n";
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
    saveJPG(res,outputFile);
    auto t2 = std::chrono::high_resolution_clock::now();

    auto tProc   = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t2-t1).count();

    std::cout << "================ Mandelbrot Fractal Rendering ================\n";
    std::cout << "Program Type : AVX2\n";
    std::cout << "SIMD Lanes   : 4 (double)\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Width        : " << w << "\n";
    std::cout << "Height       : " << h << "\n";
    std::cout << "Max Iteration: " << k << "\n";
    std::cout << "Center Real  : " << cR << "\n";
    std::cout << "Center Imag  : " << cI << "\n";
    std::cout << "View Width   : " << vW << "\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << "  Processing : " << tProc   << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";
}
