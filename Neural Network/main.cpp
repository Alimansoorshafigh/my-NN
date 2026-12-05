#include "network/network.h"
#include "MNISTreader/MNISTReader.h"
#include "./Constants/Constants.h"
#include "./imagereader/imagereader.h"

#include <iostream>
#include <vector>
#include <iomanip>


bool trainModel = true;
bool loadModel = true;


// =====================================
// Predict a digit from a custom image
// =====================================

void predictMyImage(Network& network)
{
    std::vector<double> pixels;

    if (!ImageReader::loadBMP("3.bmp", pixels))
    {
        std::cout << "Failed to load my_digit.bmp!\n";
        return;
    }

    std::cout << "\nImage pixel values:\n";

    for (int y = 0; y < 28; y++)
    {
        for (int x = 0; x < 28; x++)
        {
            int index = y * 28 + x;

            if (pixels[index] > 0.5)
                std::cout << "# ";
            else
                std::cout << ". ";
        }

        std::cout << '\n';
    }

    if (pixels.size() != Constants::inputSize)
    {
        std::cout << "Invalid image input size!\n";
        std::cout << "Expected: " << Constants::inputSize
            << " | Received: " << pixels.size() << '\n';
        return;
    }

    if (!network.forward(pixels))
    {
        std::cout << "Network forward failed!\n";
        return;
    }

    const auto& output = network.getResult();

    int predictedDigit = 0;

    for (int i = 1; i < static_cast<int>(output.size()); i++)
    {
        if (output[i] > output[predictedDigit])
        {
            predictedDigit = i;
        }
    }

    // =====================================
    // Display prediction
    // =====================================
    std::cout << "\n========== Prediction ==========\n";

    std::cout << "Predicted digit: "
        << predictedDigit << '\n';

    std::cout << "Confidence: "
        << std::fixed << std::setprecision(2)
        << output[predictedDigit] * 100.0
        << "%\n";

    std::cout << "\nAll probabilities:\n";

    for (int i = 0; i < static_cast<int>(output.size()); i++)
    {
        std::cout << i << " : "
            << std::fixed << std::setprecision(2)
            << output[i] * 100.0
            << "%\n";
    }

    std::cout << "==============================\n";
}

int main()
{
    // Create Network

    Network network(Constants::layersNeuronCount, Constants::inputSize);








    //===============================================================>

    if (loadModel) {
        if (!network.loadModel("mnist_model.dat"))
        {
            std::cout << "Failed to load model!\n";
            return 1;
        }
    }

    if (trainModel) {
        // 2. Open Training Dataset
        MNISTReader reader;

        if (!reader.openDataset(
            "dataset/train-images.idx3-ubyte",
            "dataset/train-labels.idx1-ubyte"))
        {
            std::cout << "Failed to open training dataset!\n";
            return 1;
        }

        std::cout << "\nTraining dataset opened successfully!\n";
        std::cout << "Images: " << reader.getImageCount() << '\n';
        std::cout << "Rows: " << reader.getRows() << '\n';
        std::cout << "Columns: " << reader.getCols() << '\n';


        // 3. Training Settings
        

        std::cout << "\nTraining started!\n";
        std::cout << "Samples: " << Constants::trainingSamples << '\n';
        std::cout << "Epochs: " << Constants::epochs << '\n';
        std::cout << "Learning Rate: " << Constants::learningRate << "\n\n";


        // 4. Training Loop
        for (int epoch = 0; epoch < Constants::epochs; epoch++)
        {
            if (!reader.reset())
            {
                std::cout << "Failed to reset training dataset!\n";
                return 1;
            }

            double totalLoss = 0.0;
            int processedSamples = 0;

            for (int i = 0; i < Constants::trainingSamples; i++)
            {
                MNISTSample sample;

                if (!reader.readNext(sample))
                {
                    std::cout << "Failed to read sample: " << i << '\n';
                    break;
                }

                const std::vector<double>& inputs = sample.pixels;
                const int correctLabel = sample.label;

                // Forward Propagation
                if (!network.forward(inputs))
                {
                    std::cout << "Forward failed at sample: " << i << '\n';
                    return 1;
                }

                // Calculate Loss
                double loss = network.calculateLoss(correctLabel);
                totalLoss += loss;

                // Output Gradients
                std::vector<double> outputGradients =
                    network.calculateOutputGradients(correctLabel);

                // Calculate Gradients for all layers
                const size_t layerCount = network.getLayers().size();
                const size_t lastLayer = layerCount - 1;

                std::vector<std::vector<double>> layerGradients(layerCount);

                layerGradients[lastLayer] = outputGradients;

                // Backpropagation through hidden layers
                for (int layerIndex = static_cast<int>(lastLayer) - 1;
                    layerIndex >= 0;
                    layerIndex--)
                {
                    layerGradients[layerIndex] =
                        network.calculateHiddenGradients(
                            layerIndex,
                            layerGradients[layerIndex + 1]
                        );
                }

                // Calculate Weight Gradients
                std::vector<std::vector<std::vector<double>>> allWeightGradients(
                    layerCount
                );

                for (size_t layerIndex = 0;
                    layerIndex < layerCount;
                    layerIndex++)
                {
                    allWeightGradients[layerIndex] =
                        network.calculateWeightGradients(
                            layerIndex,
                            layerGradients[layerIndex],
                            inputs
                        );
                }

                // IMPORTANT: Update only after calculating ALL gradients
                network.updateNetwork(
                    layerGradients,
                    allWeightGradients,
                    Constants::learningRate
                );

                // Count this sample once
                processedSamples++;

                // Print progress
                if ((i + 1) % 5000 == 0)
                {
                    std::cout << "Samples: "
                        << (i + 1) << " / " << Constants::trainingSamples
                        << " | Average Loss: "
                        << std::fixed << std::setprecision(6)
                        << totalLoss / processedSamples
                        << '\n';
                }
            }

            // Epoch Summary - outside the sample loop
            if (processedSamples == 0)
            {
                std::cout << "No samples were trained!\n";
                return 1;
            }

            std::cout << "\nEpoch " << (epoch + 1)
                << " completed. | Average Loss: "
                << std::fixed << std::setprecision(6)
                << totalLoss / processedSamples
                << "\n\n";
        }


        // 5. Save model - after ALL epochs
        if (network.saveModel("mnist_model.dat"))
        {
            std::cout << "Model saved successfully!\n";
        }
        else
        {
            std::cout << "Failed to save model!\n";
            return 1;
        }


        // 6. Predict custom image - after training
        std::cout << "\nTraining completed successfully!\n";
    }

    std::cout << "\nTesting my own image...\n";

    predictMyImage(network);

    return 0;
}
