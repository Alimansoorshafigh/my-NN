#include "MNISTReader.h"

#include <iostream>
#include <limits>


MNISTReader::MNISTReader()
    : imageCount(0),
    labelCount(0),
    rows(0),
    cols(0),
    currentIndex(0),
    datasetOpen(false)
{
}


// خواندن یک عدد 4 بایتی به صورت Big-Endian
bool MNISTReader::readUInt32(
    std::ifstream& file,
    std::uint32_t& value)
{
    unsigned char bytes[4];

    file.read(reinterpret_cast<char*>(bytes), 4);

    if (!file)
        return false;

    value =
        (static_cast<std::uint32_t>(bytes[0]) << 24) |
        (static_cast<std::uint32_t>(bytes[1]) << 16) |
        (static_cast<std::uint32_t>(bytes[2]) << 8) |
        (static_cast<std::uint32_t>(bytes[3]));

    return true;
}


// خواندن Header فایل تصاویر
bool MNISTReader::readImageHeader()
{
    std::uint32_t magicNumber;
    std::uint32_t count;
    std::uint32_t rowCount;
    std::uint32_t colCount;

    if (!readUInt32(imageFile, magicNumber))
        return false;

    if (!readUInt32(imageFile, count))
        return false;

    if (!readUInt32(imageFile, rowCount))
        return false;

    if (!readUInt32(imageFile, colCount))
        return false;

    // Magic Number تصاویر MNIST باید 2051 باشد
    if (magicNumber != 2051)
        return false;

    // بررسی معتبر بودن ابعاد
    if (rowCount == 0 || colCount == 0)
        return false;

    // جلوگیری از overflow هنگام تبدیل به int
    if (count > static_cast<std::uint32_t>(
        std::numeric_limits<int>::max()))
        return false;

    if (rowCount > static_cast<std::uint32_t>(
        std::numeric_limits<int>::max()))
        return false;

    if (colCount > static_cast<std::uint32_t>(
        std::numeric_limits<int>::max()))
        return false;

    imageCount = static_cast<int>(count);
    rows = static_cast<int>(rowCount);
    cols = static_cast<int>(colCount);

    return true;
}


// خواندن Header فایل Labelها
bool MNISTReader::readLabelHeader()
{
    std::uint32_t magicNumber;
    std::uint32_t count;

    if (!readUInt32(labelFile, magicNumber))
        return false;

    if (!readUInt32(labelFile, count))
        return false;

    // Magic Number فایل Label باید 2049 باشد
    if (magicNumber != 2049)
        return false;

    if (count > static_cast<std::uint32_t>(
        std::numeric_limits<int>::max()))
        return false;

    labelCount = static_cast<int>(count);

    return true;
}


// باز کردن فایل تصاویر و فایل Labelها
bool MNISTReader::openDataset(
    const char* imagePath,
    const char* labelPath)
{
    // بستن فایل‌های قبلی، اگر باز باشند
    imageFile.close();
    labelFile.close();

    datasetOpen = false;
    currentIndex = 0;

    imageCount = 0;
    labelCount = 0;
    rows = 0;
    cols = 0;

    // باز کردن فایل‌ها در حالت Binary
    imageFile.open(imagePath, std::ios::binary);
    labelFile.open(labelPath, std::ios::binary);

    if (!imageFile.is_open() || !labelFile.is_open())
    {
        std::cerr << "Failed to open MNIST files.\n";
        return false;
    }

    // خواندن Header هر دو فایل
    if (!readImageHeader())
    {
        std::cerr << "Invalid image file header.\n";
        return false;
    }

    if (!readLabelHeader())
    {
        std::cerr << "Invalid label file header.\n";
        return false;
    }

    // تعداد تصاویر و Labelها باید برابر باشد
    if (imageCount != labelCount)
    {
        std::cerr << "Image count and label count do not match.\n";
        return false;
    }

    datasetOpen = true;

    std::cout << "MNIST dataset opened successfully!\n";
    std::cout << "Images: " << imageCount << '\n';
    std::cout << "Rows: " << rows << '\n';
    std::cout << "Columns: " << cols << '\n';

    return true;
}


// خواندن تصویر بعدی و Label آن
bool MNISTReader::readNext(MNISTSample& sample)
{
    if (!datasetOpen)
        return false;

    if (currentIndex >= imageCount)
        return false;

    const std::size_t pixelCount =
        static_cast<std::size_t>(rows) *
        static_cast<std::size_t>(cols);

    std::vector<unsigned char> rawPixels(pixelCount);

    // خواندن داده خام پیکسل‌ها
    imageFile.read(
        reinterpret_cast<char*>(rawPixels.data()),
        static_cast<std::streamsize>(rawPixels.size())
    );

    if (!imageFile)
        return false;

    // خواندن یک Label
    unsigned char rawLabel;

    labelFile.read(reinterpret_cast<char*>(&rawLabel), 1);

    if (!labelFile)
        return false;

    // تبدیل پیکسل‌ها از 0-255 به 0.0-1.0
    sample.pixels.resize(pixelCount);

    for (std::size_t i = 0; i < pixelCount; i++)
    {
        sample.pixels[i] =
            static_cast<double>(rawPixels[i]) / 255.0;
    }

    sample.label = static_cast<int>(rawLabel);

    currentIndex++;

    return true;
}


// برگشت به اولین تصویر دیتاست
bool MNISTReader::reset()
{
    if (!datasetOpen)
        return false;

    imageFile.clear();
    labelFile.clear();

    imageFile.seekg(16, std::ios::beg);
    labelFile.seekg(8, std::ios::beg);

    if (!imageFile || !labelFile)
        return false;

    currentIndex = 0;

    return true;
}


// Getterها

int MNISTReader::getImageCount() const
{
    return imageCount;
}

int MNISTReader::getRows() const
{
    return rows;
}

int MNISTReader::getCols() const
{
    return cols;
}

int MNISTReader::getCurrentIndex() const
{
    return currentIndex;
}

bool MNISTReader::isOpen() const
{
    return datasetOpen;
}