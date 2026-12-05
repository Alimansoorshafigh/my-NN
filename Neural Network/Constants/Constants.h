#pragma once
#include <vector>

namespace Constants
{
    const std::vector<int> layersNeuronCount = { 1024, 512, 265, 128, 64, 10 };
    
    const int inputSize = 784;

    const int trainingSamples = 1000;
    
    const int epochs = 1;

    const double learningRate = 0.01;

}