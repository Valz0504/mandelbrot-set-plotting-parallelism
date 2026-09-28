#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <string>
#include <opencv2/opencv.hpp>
#include <omp.h>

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

    #pragma omp parallel for schedule(dynamic)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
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

            while (zr*zr + zi*zi <= 4.0 && n < k) {
                double temp = zr*zr - zi*zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = temp;
                n++;
            }
            unsigned char r = 0, g = 0, b = 0;

            if (n < k) {
                double abs_z = std::sqrt(zr * zr + zi * zi);
                double s = (double)n - std::log2(std::log(abs_z)) + 4.0;
                double t = std::pow(std::log(1.0 + s) / std::log(1.0 + k), 0.5);

                t = std::min(1.0, std::max(0.0, t));

                getColorPalete(t, r, g, b);
            }

            out.at(x, y, 2) = r;
            out.at(x, y, 1) = g;
            out.at(x, y, 0) = b;
        }
    }
    return out;
}

int main(int argc,char*argv[]){
    if (argc < 8) {
        std::cerr << "Usage: ./mp <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>\n";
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


    auto t0 = std::chrono::high_resolution_clock::now();\
    Image res = mandelbrot(w, h, k, cR, cI, vW);
    auto t1 = std::chrono::high_resolution_clock::now();
    saveJPG(res,outputFile);
    auto t2 = std::chrono::high_resolution_clock::now();

    auto tProc   = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t2-t1).count();

    std::cout << "================ Mandelbrot Fractal Rendering ================\n";
    std::cout << "Program Type : OpenMP\n";
    std::cout << "Thread Count : " << omp_get_max_threads() << "\n";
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
