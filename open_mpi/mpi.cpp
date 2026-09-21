#include <iostream>
#include <algorithm>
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
Image mandelbrot(int w, int h, int k, double cR, double cI, double vW,
                 int startRow, int endRow)
{
    Image out = makeImage(w, endRow - startRow, 3);
    double vH = vW * (double)h / (double)w;

    for (int y = startRow; y < endRow; ++y)
    {
        for (int x = 0; x < w; ++x)
        {
            double cr = cR - vW / 2.0 + ((x + 0.5) / w) * vW;
            double ci = cI + vH / 2.0 - ((y + 0.5) / h) * vH;

            int n = 0;
            double zr = 0.0;
            double zi = 0.0;
            double q = (cr - 0.25) * (cr - 0.25) + (ci * ci);
            if (q * (q + (cr - 0.25)) <= 0.25 * (ci * ci))
            {
                n = k;
            }
            else if ((cr + 1.0) * (cr + 1.0) + (ci * ci) <= 0.0625)
            {
                n = k;
            }

            while (zr * zr + zi * zi <= 4.0 && n < k)
            {
                double temp = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = temp;
                n++;
            }
            unsigned char r = 0, g = 0, b = 0;

            if (n < k)
            {
                double abs_z = std::sqrt(zr * zr + zi * zi);
                double s = (double)n - std::log2(std::log(abs_z)) + 4.0;
                double t = std::pow(std::log(1.0 + s) / std::log(1.0 + k), 0.5);

                t = std::min(1.0, std::max(0.0, t));

                getColorPalete(t, r, g, b);
            }

            int localY = y - startRow;
            out.at(x, localY, 2) = r;
            out.at(x, localY, 1) = g;
            out.at(x, localY, 0) = b;
        }
    }
    return out;
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    if (argc < 8)
    {
        if (rank == 0)
        {
            std::cerr << "Usage: ./mpi <w> <h> <k> <cR> <cI> <vW> <output.jpg> > <output.txt>\n";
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

    if (w <= 0 || h <= 0 || k <= 0 || vW <= 0.0)
    {
        if (rank == 0)
        {
            std::cerr << "Error: w, h, k, vW must be > 0\n";
        }
        MPI_Finalize();
        return 1;
    }

    char processorName[MPI_MAX_PROCESSOR_NAME] = {};
    int processorNameLength = 0;
    MPI_Get_processor_name(processorName, &processorNameLength);

    std::vector<char> allProcessorNames;
    if (rank == 0)
    {
        allProcessorNames.resize(worldSize * MPI_MAX_PROCESSOR_NAME);
    }

    MPI_Gather(
        processorName,
        MPI_MAX_PROCESSOR_NAME,
        MPI_CHAR,
        rank == 0 ? allProcessorNames.data() : nullptr,
        MPI_MAX_PROCESSOR_NAME,
        MPI_CHAR,
        0,
        MPI_COMM_WORLD);

    std::vector<std::string> vmNames;
    if (rank == 0)
    {
        for (int currentRank = 0; currentRank < worldSize; ++currentRank)
        {
            const char *name = allProcessorNames.data() + currentRank * MPI_MAX_PROCESSOR_NAME;
            std::string vmName(name);
            if (std::find(vmNames.begin(), vmNames.end(), vmName) == vmNames.end())
            {
                vmNames.push_back(vmName);
            }
        }
    }

    int baseRows = h / worldSize;
    int remainder = h % worldSize;

    int localRows = baseRows + (rank < remainder ? 1 : 0);
    int startRow = rank * baseRows + std::min(rank, remainder);
    int endRow = startRow + localRows;

    Image fullImage;
    if (rank == 0)
    {
        fullImage = makeImage(w, h, 3);
    }

    std::vector<int> recvCounts;
    std::vector<int> displacements;

    if (rank == 0)
    {
        recvCounts.resize(worldSize);
        displacements.resize(worldSize);
        for (int currentRank = 0; currentRank < worldSize; ++currentRank)
        {
            int currentRows = baseRows + (currentRank < remainder ? 1 : 0);
            int currentStart = currentRank * baseRows + std::min(currentRank, remainder);
            recvCounts[currentRank] = currentRows * w * 3;
            displacements[currentRank] = currentStart * w * 3;
        }
    }

    int localCount = localRows * w * 3;

    MPI_Barrier(MPI_COMM_WORLD);
    double processingStart = MPI_Wtime();
    Image localImage = mandelbrot(w, h, k, cR, cI, vW, startRow, endRow);
    MPI_Gatherv(
        localImage.p.data(),
        localCount,
        MPI_UNSIGNED_CHAR,
        rank == 0 ? fullImage.p.data() : nullptr,
        rank == 0 ? recvCounts.data() : nullptr,
        rank == 0 ? displacements.data() : nullptr,
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double processingEnd = MPI_Wtime();
    double localProcessingTime = processingEnd - processingStart;
    double processingTime = 0.0;
    MPI_Reduce(
        &localProcessingTime,
        &processingTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD);

    if (rank == 0)
    {
        auto outputStart = std::chrono::high_resolution_clock::now();
        saveJPG(fullImage, outputFile);
        auto outputEnd = std::chrono::high_resolution_clock::now();
        auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(outputEnd - outputStart).count();

        std::cout << "================ Mandelbrot Fractal Rendering ================\n";
        std::cout << "Program Type : Open MPI\n";
        std::cout << "MPI Processes: " << worldSize << "\n";
        std::cout << "VM Count     : " << vmNames.size() << "\n";
        std::cout << "VM Hosts     : ";
        for (std::size_t i = 0; i < vmNames.size(); ++i)
        {
            if (i > 0)
            {
                std::cout << ", ";
            }
            std::cout << vmNames[i];
        }
        std::cout << "\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Width        : " << w << "\n";
        std::cout << "Height       : " << h << "\n";
        std::cout << "Max Iteration: " << k << "\n";
        std::cout << "Center Real  : " << cR << "\n";
        std::cout << "Center Imag  : " << cI << "\n";
        std::cout << "View Width   : " << vW << "\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Timing (ms)\n";
        std::cout << "  Processing : " << processingTime * 1000.0 << "\n";
        std::cout << "  Output     : " << tOutput << "\n";
        std::cout << "======================================================\n";
    }

    MPI_Finalize();
    return 0;
}
