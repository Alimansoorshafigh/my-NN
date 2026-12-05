#include "Neuron.h"

namespace
{
    std::mt19937& getRandomGenerator()
    {
        static std::random_device rd;
        static std::mt19937 generator(rd());
        return generator;
    }
}

Neuron::Neuron(int inputSize) :
    weights(inputSize),
    bias(0.0),
    result(0.0),
    inputSize(inputSize)
{
    double standardDeviation = std::sqrt(2.0 / inputSize);
    std::normal_distribution<double> distribution(0.0, standardDeviation);

    for (std::size_t i = 0; i < weights.size(); ++i)
    {
        weights[i] = distribution(getRandomGenerator());
    }
}






double Neuron::getResult() const
{
    return result;
}

bool Neuron::forward(const std::vector<double>& inputs)
{

    if (inputs.size() != weights.size()) {
        return false;
    }

    result = bias;
    
    for (std::size_t i = 0; i < inputSize; i++)
    {
        result += inputs[i] * weights[i];
    }

    return true;
}

void Neuron::updateParameters(const std::vector<double>& weightGradients, double biasGradient, double learningRate)
{
    if (weightGradients.size() == weights.size()) {
        
        for (std::size_t i = 0; i < weights.size(); i++)
        {
                
            weights[i] = weights[i] - (learningRate * weightGradients[i]);
        }
 
        bias = bias - (learningRate * biasGradient);
    }
}

const std::vector<double>& Neuron::getWeights() const
{
    return weights;
}

double Neuron::getBias() const
{
    return bias;
}

bool Neuron::setParameters(
    const std::vector<double>& newWeights,
    double newBias)
{
    if (newWeights.size() != weights.size())
        return false;

    weights = newWeights;
    bias = newBias;

    return true;
}