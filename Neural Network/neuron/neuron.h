
#pragma once
#include <vector>
#include <cstddef>
#include <random>
#include <iostream>
#include <iterator>

class Neuron
{
    public:
        Neuron(int inputSize);





        double getResult() const;

        bool forward(const std::vector<double>& inputs);
        
        void updateParameters(const std::vector<double>& weightGradients, double biasGradient, double learningRate);

        const std::vector<double>& getWeights() const;

        double getBias() const;

        bool setParameters(const std::vector<double>& newWeights, double newBias);

    private:

        std::vector<double> weights;
        
        double bias;

        double result;
        
        const int inputSize;
        
};
