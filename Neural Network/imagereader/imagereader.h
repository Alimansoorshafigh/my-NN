
#pragma once

#include <vector>
#include <string>

class ImageReader
{
public:
    static bool loadBMP(
        const std::string& filePath,
        std::vector<double>& pixels,
        int targetWidth = 28,
        int targetHeight = 28
    );
};
