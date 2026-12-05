#pragma once

#include <fstream>
#include <vector>
#include <cstdint>

struct MNISTSample
{
    std::vector<double> pixels;
    int label;
};

class MNISTReader
{
public:
    MNISTReader();

    bool openDataset(
        const char* imagePath,
        const char* labelPath
    );

    bool readNext(MNISTSample& sample);

    bool reset();

    int getImageCount() const;
    int getRows() const;
    int getCols() const;
    int getCurrentIndex() const;
    bool isOpen() const;

private:
    bool readUInt32(std::ifstream& file, std::uint32_t& value);

    bool readImageHeader();
    bool readLabelHeader();

    std::ifstream imageFile;
    std::ifstream labelFile;

    int imageCount;
    int labelCount;
    int rows;
    int cols;
    int currentIndex;

    bool datasetOpen;
};