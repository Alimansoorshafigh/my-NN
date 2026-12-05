
#include "ImageReader.h"

#include <fstream>
#include <iostream>
#include <cstdint>
#include <algorithm>
#include <climits>

namespace
{
    uint16_t readUInt16(const unsigned char* data)
    {
        return static_cast<uint16_t>(data[0])
            | (static_cast<uint16_t>(data[1]) << 8);
    }

    uint32_t readUInt32(const unsigned char* data)
    {
        return static_cast<uint32_t>(data[0])
            | (static_cast<uint32_t>(data[1]) << 8)
            | (static_cast<uint32_t>(data[2]) << 16)
            | (static_cast<uint32_t>(data[3]) << 24);
    }

    int32_t readInt32(const unsigned char* data)
    {
        return static_cast<int32_t>(readUInt32(data));
    }
}

bool ImageReader::loadBMP(
    const std::string& filePath,
    std::vector<double>& pixels,
    int targetWidth,
    int targetHeight)
{
    if (targetWidth <= 0 || targetHeight <= 0)
        return false;

    std::ifstream file(filePath, std::ios::binary);

    if (!file.is_open())
    {
        std::cout << "Failed to open BMP file!\n";
        return false;
    }

    // BMP file header (14 bytes)
    unsigned char fileHeader[14];

    if (!file.read(reinterpret_cast<char*>(fileHeader), 14))
        return false;

    if (fileHeader[0] != 'B' || fileHeader[1] != 'M')
    {
        std::cout << "Invalid BMP file!\n";
        return false;
    }

    uint32_t pixelDataOffset = readUInt32(&fileHeader[10]);

    // DIB header size
    unsigned char dibSizeBytes[4];

    if (!file.read(reinterpret_cast<char*>(dibSizeBytes), 4))
        return false;

    uint32_t dibHeaderSize = readUInt32(dibSizeBytes);

    if (dibHeaderSize < 40)
    {
        std::cout << "Unsupported BMP header!\n";
        return false;
    }

    // Read first 40 bytes of DIB header
    unsigned char dibHeader[40] = {};

    std::copy(dibSizeBytes, dibSizeBytes + 4, dibHeader);

    if (!file.read(
        reinterpret_cast<char*>(&dibHeader[4]),
        36))
    {
        std::cout << "Failed to read DIB header!\n";
        return false;
    }

    int32_t width = readInt32(&dibHeader[4]);
    int32_t height = readInt32(&dibHeader[8]);

    uint16_t planes = readUInt16(&dibHeader[12]);
    uint16_t bitsPerPixel = readUInt16(&dibHeader[14]);
    uint32_t compression = readUInt32(&dibHeader[16]);

    if (width <= 0 ||
        height == 0 ||
        height == INT32_MIN ||
        planes != 1 ||
        (bitsPerPixel != 24 && bitsPerPixel != 32) ||
        compression != 0)
    {
        std::cout << "Unsupported BMP format!\n";
        return false;
    }

    bool topDown = (height < 0);
    int actualHeight = (height < 0) ? -height : height;

    int bytesPerPixel = bitsPerPixel / 8;

    // BMP rows are padded to multiples of 4 bytes
    size_t rowStride =
        ((static_cast<size_t>(width) * bytesPerPixel + 3) / 4) * 4;

    // Seek to pixel data
    file.seekg(pixelDataOffset, std::ios::beg);

    if (!file)
    {
        std::cout << "Failed to seek pixel data!\n";
        return false;
    }

    std::vector<unsigned char> rawPixels(rowStride * actualHeight);

    if (!file.read(
        reinterpret_cast<char*>(rawPixels.data()),
        static_cast<std::streamsize>(rawPixels.size())))
    {
        std::cout << "Failed to read BMP pixels!\n";
        return false;
    }

    // Convert to grayscale and normalize to [0, 1]
    std::vector<double> grayscale(
        static_cast<size_t>(width) * actualHeight);

    for (int y = 0; y < actualHeight; y++)
    {
        int sourceRow = topDown ? y : (actualHeight - 1 - y);

        for (int x = 0; x < width; x++)
        {
            size_t index =
                static_cast<size_t>(sourceRow) * rowStride
                + static_cast<size_t>(x) * bytesPerPixel;

            // BMP pixel order: B, G, R (and possibly A)
            double blue = rawPixels[index];
            double green = rawPixels[index + 1];
            double red = rawPixels[index + 2];

            double gray =
                0.299 * red +
                0.587 * green +
                0.114 * blue;

            grayscale[static_cast<size_t>(y) * width + x] =
                gray / 255.0;
        }
    }

    // Resize to target dimensions using nearest-neighbor
    pixels.resize(static_cast<size_t>(targetWidth) * targetHeight);

    for (int y = 0; y < targetHeight; y++)
    {
        int sourceY = std::min(
            y * actualHeight / targetHeight,
            actualHeight - 1);

        for (int x = 0; x < targetWidth; x++)
        {
            int sourceX = std::min(
                x * width / targetWidth,
                width - 1);

            pixels[static_cast<size_t>(y) * targetWidth + x] =
                grayscale[static_cast<size_t>(sourceY) * width + sourceX];
        }
    }

    std::cout << "BMP loaded successfully!\n";
    std::cout << "Original size: "
        << width << " x " << actualHeight << '\n';
    std::cout << "Converted size: "
        << targetWidth << " x " << targetHeight << '\n';

    return true;
}
