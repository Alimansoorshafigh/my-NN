#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include "../neuron/neuron.h"

enum class ActivationType
{
    ReLU,
    Softmax
};

class Layer
{
public:
    Layer(int inputSize, int neuronCount, ActivationType activationType);

    ActivationType activationType;






    bool forward(const std::vector<double>& inputs);

    std::vector<double> getResult() const;
    

    // For modifying neurons
    std::vector<Neuron>& getNeurons()
    {
        return neurons;
    }

    // For read-only access
    const std::vector<Neuron>& getNeurons() const
    {
        return neurons;
    }

private:

    std::vector<Neuron> neurons;
    
    std::vector<double> layerResult;

    const int neuronCount;
};
