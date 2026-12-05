#include "layer.h"

Layer::Layer(int inputSize, int neuronCount, ActivationType activationType) :
    neuronCount(neuronCount),
    neurons([&]() {
    std::vector<Neuron> temp;

    for (int i = 0; i < neuronCount; ++i) {
        temp.emplace_back(inputSize);
    }
    
    return temp;
        }()),
    activationType(activationType),
    layerResult(neuronCount, 0.0)
{}












namespace {
    double ReLU(double num) {
        return std::max(0.0, num);
    }
}

bool Layer::forward(const std::vector<double>& inputs)
{
    for (std::size_t i = 0; i < neuronCount; i++)
    {
        if (!neurons[i].forward(inputs)) {
            return false;
        }
        else {
            layerResult[i] = neurons[i].getResult();
        }
    }

    if (activationType == ActivationType::ReLU) {
        for (std::size_t i = 0; i < layerResult.size(); ++i) {
            layerResult[i] = ReLU(layerResult[i]);
        }
    }
    else if (activationType == ActivationType::Softmax) {
        double maxValue = *std::max_element(
            layerResult.begin(),
            layerResult.end()
        );

        double sum = 0.0;

        for (std::size_t i = 0; i < layerResult.size(); ++i) {
            layerResult[i] = std::exp(layerResult[i] - maxValue);
            sum += layerResult[i];
        }

        for (std::size_t i = 0; i < layerResult.size(); ++i) {
            layerResult[i] /= sum;
        }
    }
    return true;
}

std::vector<double> Layer::getResult() const
{
    return layerResult;
}