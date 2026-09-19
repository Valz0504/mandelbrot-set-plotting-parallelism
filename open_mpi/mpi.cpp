#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <string>
#include <opencv2/opencv.hpp>
#include <mpi.h>

using namespace std;

// image struct
struct Image
{
    int w, h, c;
    std::vector<unsigned char> p;
    unsigned char *at(int x, int y) { return &p[(y * w + x) * c]; }
    const unsigned char *at(int x, int y) const { return &p[(y * w + x) * c]; }
    unsigned char &at(int x, int y, int ch) { return at(x, y)[ch]; }
    const unsigned char &at(int x, int y, int ch) const { return at(x, y)[ch]; }
};

Image makeImage(int w, int h, int c, unsigned char fill = 0)
{
    return Image{w, h, c, std::vector<unsigned char>(w * h * c, fill)};
}

// ini buat image save (jpg), ini mau di serial atau paralel gaadabedanya

void saveJPG(const Image &img, const std::string &f)
{
    cv::Mat mat(img.h, img.w, CV_8UC3, const_cast<unsigned char *>(img.p.data()));
    cv::imwrite(f, mat);
}

// ganti color palete sesuai dengan yang kalian mau
inline void getColorPalete(double t, unsigned char &r, unsigned char &g, unsigned char &b)
{
    if (t <= 0.15)
    {
        double ratio = t / 0.15;
        r = 255;
        g = static_cast<unsigned char>(255.0 * (1.0 - 0.20 * ratio));
        b = static_cast<unsigned char>(255.0 * (1.0 - ratio));
    }
    else if (t <= 0.33)
    {
        double ratio = (t - 0.15) / 0.18;
        r = static_cast<unsigned char>(255.0 * (1.0 - 0.47 * ratio));
        g = static_cast<unsigned char>(255.0 * (0.80 - 0.68 * ratio));
        b = static_cast<unsigned char>(255.0 * (0.75 * ratio));
    }
    else if (t <= 0.67)
    {
        double ratio = (t - 0.33) / 0.34;
        r = static_cast<unsigned char>(255.0 * 0.53 * (1.0 - ratio));
        g = static_cast<unsigned char>(255.0 * 0.12 * (1.0 - ratio));
        b = static_cast<unsigned char>(255.0 * (0.75 - 0.15 * ratio));
    }
    else if (t <= 0.85)
    {
        double ratio = (t - 0.67) / 0.18;
        r = 0;
        g = static_cast<unsigned char>(255.0 * 0.40 * ratio);
        b = static_cast<unsigned char>(255.0 * (0.60 + 0.40 * ratio));
    }
    else
    {
        double ratio = (t - 0.85) / 0.15;
        r = static_cast<unsigned char>(255.0 * ratio);
        g = static_cast<unsigned char>(255.0 * (0.40 + 0.60 * ratio));
        b = 255;
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    if (argc < 8){
        if (rank == 0){
            std::cerr << "Usage: ./mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg>\n";
        }
        MPI_Finalize();
        return 1;
    }

    int w = std::stoi(argv[1]);
    int h = std::stoi(argv[2]);
    int k = std::stoi(argv[3]);
    double cR = std::stod(argv[4]);
    double cI = std::stod(argv[5]);
    double vW = std::stod(argv[6]);
    std::string outputFile = argv[7];

    if (w <= 0 || h <= 0 || k <= 0 || vW <= 0.0){
        if (rank == 0){
            std::cerr << "Error: w, h, k, and vW must be greater than 0\n";
        }
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}