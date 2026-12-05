#include "network.h"

Network::Network(const std::vector<int>& layersNeuronCount,int inputSize) : 
    layers([&]() {
        std::vector<Layer> temp;

        temp.emplace_back(inputSize, layersNeuronCount[0], ActivationType::ReLU);

        for (int i = 1; i < layersNeuronCount.size(); ++i) {
            temp.emplace_back(
                layersNeuronCount[i - 1],
                layersNeuronCount[i],
                i != layersNeuronCount.size() - 1 ? ActivationType::ReLU : ActivationType::Softmax
            );
        }

        return temp;
    }()),
    networkResult(layersNeuronCount.back(), 0.0)
{}

bool Network::saveModel(const std::string& filePath) const
{
    std::ofstream file(filePath, std::ios::binary);

    if (!file.is_open()) return false;

    // File signature
    
    file.write(magic, sizeof(magic));
    
    // Number of layers
    
    uint32_t layerCount = static_cast<uint32_t>(layers.size());
    
    file.write(reinterpret_cast<const char*>(&layerCount), sizeof(layerCount));




    for (const Layer& layer : layers)
    {
        const auto& neurons = layer.getNeurons();

        // Activation type
        int32_t activation = static_cast<int32_t>(layer.activationType);
        file.write(reinterpret_cast<const char*>(&activation), sizeof(activation));

        // Number of neurons in this layer
        uint32_t neuronCount = static_cast<uint32_t>(neurons.size());
        file.write(reinterpret_cast<const char*>(&neuronCount), sizeof(neuronCount));

        for (const Neuron& neuron : neurons)
        {
            const auto& weights = neuron.getWeights();

            // Weight count
            uint32_t weightCount = static_cast<uint32_t>(weights.size());
            file.write(reinterpret_cast<const char*>(&weightCount), sizeof(weightCount));

            // Weights
            file.write(
                reinterpret_cast<const char*>(weights.data()),
                weights.size() * sizeof(double)
            );

            // Bias
            double bias = neuron.getBias();
            file.write(reinterpret_cast<const char*>(&bias), sizeof(bias));
        }
    }

    return file.good();
}

bool Network::loadModel(const std::string& filePath)
{
    std::ifstream file(filePath, std::ios::binary);

    if (!file.is_open()) return false;


    // Check model file signature

    const char expectedMagic[8] = { 'M','N','I','S','T','N','N','1' };
    
    char magic[8];

    file.read(magic, sizeof(magic));

    if (!file || std::memcmp(magic, expectedMagic, sizeof(magic)) != 0) return false;


    // Read layer count

    uint32_t layerCount = 0;

    file.read(reinterpret_cast<char*>(&layerCount), sizeof(layerCount));

    if (!file || layerCount != layers.size()) return false;

    // Temporary storage: don't change network until the file is validated
    std::vector<std::vector<std::vector<double>>> loadedWeights(layerCount);
    std::vector<std::vector<double>> loadedBiases(layerCount);

    for (uint32_t l = 0; l < layerCount; l++)
    {
        int32_t activation = 0;
        uint32_t neuronCount = 0;

        file.read(reinterpret_cast<char*>(&activation), sizeof(activation));
        file.read(reinterpret_cast<char*>(&neuronCount), sizeof(neuronCount));

        if (!file)
            return false;

        const auto& neurons = layers[l].getNeurons();

        if (neuronCount != neurons.size())
            return false;

        if (activation != static_cast<int32_t>(layers[l].activationType))
            return false;

        loadedWeights[l].resize(neuronCount);
        loadedBiases[l].resize(neuronCount);

        for (uint32_t n = 0; n < neuronCount; n++)
        {
            uint32_t weightCount = 0;

            file.read(reinterpret_cast<char*>(&weightCount), sizeof(weightCount));

            if (!file)
                return false;

            if (weightCount != neurons[n].getWeights().size())
                return false;

            loadedWeights[l][n].resize(weightCount);

            file.read(
                reinterpret_cast<char*>(loadedWeights[l][n].data()),
                weightCount * sizeof(double)
            );

            file.read(
                reinterpret_cast<char*>(&loadedBiases[l][n]),
                sizeof(double)
            );

            if (!file)
                return false;
        }
    }

    // Apply loaded parameters after successful validation
    for (size_t l = 0; l < layers.size(); l++)
    {
        auto& neurons = layers[l].getNeurons();

        for (size_t n = 0; n < neurons.size(); n++)
        {
            if (!neurons[n].setParameters(
                loadedWeights[l][n],
                loadedBiases[l][n]))
            {
                return false;
            }
        }
    }

    return true;
}














bool Network::forward(const std::vector<double>& inputs)
{
    for (std::size_t i = 0; i < layers.size(); i++)
    {
        if (!layers[i].forward(i == 0 ? inputs : layers[i - 1].getResult())) {
            return false;
        }
    }

    networkResult = layers.back().getResult();

    /*for (int i = 0; i < networkResult.size(); i++) {
        
        std::cout << networkResult[i] << " | ";
    }

    std::cout << std::endl;*/


    auto maxIt = std::max_element(networkResult.begin(),networkResult.end());

    int predictedDigit = static_cast<int>(std::distance(networkResult.begin(), maxIt));

    //std::cout << "Predicted digit: " << predictedDigit << '\n';
    //std::cout << "Probability: " << *maxIt << '\n';
    //std::cout << "Probability: " << *maxIt * 100 << '\n';


    return true;
}

std::vector<double> Network::getResult() const {
    return networkResult;
}

double Network::calculateLoss(int correctLabel) const
{
    if (networkResult.size() != 10 ||
        correctLabel < 0 ||
        correctLabel >= 10)
    {
        throw std::invalid_argument("Invalid input for calculateLoss");
    }

    double probability = networkResult[correctLabel];

    probability = std::max(probability, 1e-15);

    return -std::log(probability);
}

double Network::calculateLoss(int correctLabel)
{
    if (correctLabel < 0 || correctLabel >= networkResult.size())
    {
        return -1.0;
    }

    double correctProbability = networkResult[correctLabel];

    correctProbability = std::max(correctProbability, 1e-15);

    return -std::log(correctProbability);
}

std::vector<double> Network::calculateOutputGradients(int correctLabel)
{
    std::vector<double> outputGradients(networkResult.size(), 0.0);

    if (correctLabel < 0 || correctLabel >= static_cast<int>(networkResult.size()))
    {
        return {};
    }

    for (std::size_t i = 0; i < networkResult.size(); i++)
    {
        double target = (i == correctLabel) ? 1.0 : 0.0;

        outputGradients[i] = networkResult[i] - target;
    }

    return outputGradients;
}

std::vector<std::vector<double>> Network::calculateOutputWeightGradients(int correctLabel) {

    std::vector<double> outputGradients = calculateOutputGradients(correctLabel);

    const std::vector<double>& previousLayerOutputs = layers[layers.size() - 2].getResult();

    std::vector<std::vector<double>> weightGradients(outputGradients.size());

    for (std::size_t i = 0; i < outputGradients.size(); i++)
    {
        weightGradients[i].resize(previousLayerOutputs.size());

        for (std::size_t j = 0; j < previousLayerOutputs.size(); j++)
        {
            weightGradients[i][j] =
                outputGradients[i] * previousLayerOutputs[j];
        }
    }

    return weightGradients;
}

void Network::updateOutputLayer(int correctLabel, double learningRate)
{
    std::vector<double> outputGradients =
        calculateOutputGradients(correctLabel);

    std::vector<std::vector<double>> weightGradients =
        calculateOutputWeightGradients(correctLabel);

    Layer& outputLayer = layers.back();

    for (std::size_t i = 0; i < outputLayer.getNeurons().size(); i++)
    {
        outputLayer.getNeurons()[i].updateParameters(
            weightGradients[i],
            outputGradients[i],
            learningRate
        );
    }
}

std::vector<double> Network::calculateHiddenGradients(std::size_t layerIndex, const std::vector<double>& nextLayerGradients) {
    if (layerIndex + 1 >= layers.size())
    {
        return {};
    }

    Layer& currentLayer = layers[layerIndex];
    Layer& nextLayer = layers[layerIndex + 1];

    if (nextLayerGradients.size() != nextLayer.getNeurons().size())
    {
        return {};
    }

    std::vector<double> hiddenGradients(currentLayer.getNeurons().size(), 0.0);

    for (std::size_t j = 0; j < currentLayer.getNeurons().size(); j++)
    {
        double sum = 0.0;

        for (std::size_t k = 0; k < nextLayer.getNeurons().size(); k++)
        {
            const std::vector<double>& weights =
                nextLayer.getNeurons()[k].getWeights();

            sum += nextLayerGradients[k] * weights[j];
        }

        double z = currentLayer.getNeurons()[j].getResult();

        double reluDerivative = (z > 0.0) ? 1.0 : 0.0;

        hiddenGradients[j] = sum * reluDerivative;
    }

    return hiddenGradients;
}

std::vector<std::vector<double>> Network::calculateWeightGradients(std::size_t layerIndex, const std::vector<double>& layerGradients, const std::vector<double>& inputs) {
    if (layerIndex >= layers.size())
    {
        return {};
    }

    Layer& currentLayer = layers[layerIndex];

    // Determine inputs to this layer
    std::vector<double> previousOutputs;

    if (layerIndex == 0)
    {
        previousOutputs = inputs;
    }
    else
    {
        previousOutputs = layers[layerIndex - 1].getResult();
    }

    const auto& neurons = currentLayer.getNeurons();

    // Validate gradient count
    if (layerGradients.size() != neurons.size())
    {
        return {};
    }

    std::vector<std::vector<double>> weightGradients(neurons.size());

    for (std::size_t j = 0; j < neurons.size(); j++)
    {
        const auto& weights = neurons[j].getWeights();

        // Validate input/weight count
        if (weights.size() != previousOutputs.size())
        {
            return {};
        }

        weightGradients[j].resize(weights.size());

        for (std::size_t i = 0; i < weights.size(); i++)
        {
            weightGradients[j][i] =
                layerGradients[j] * previousOutputs[i];
        }
    }

    return weightGradients;
}

void Network::updateNetwork( const std::vector<std::vector<double>>& allLayerGradients, const std::vector<std::vector<std::vector<double>>> &allWeightGradients, double learningRate) {
    if (allLayerGradients.size() != layers.size() ||
        allWeightGradients.size() != layers.size())
    {
        return;
    }

    for (std::size_t layerIndex = 0; layerIndex < layers.size(); layerIndex++)
    {
        Layer& currentLayer = layers[layerIndex];
        auto& neurons = currentLayer.getNeurons();

        if (allLayerGradients[layerIndex].size() != neurons.size() ||
            allWeightGradients[layerIndex].size() != neurons.size())
        {
            return;
        }

        for (std::size_t neuronIndex = 0; neuronIndex < neurons.size(); neuronIndex++)
        {
            neurons[neuronIndex].updateParameters(
                allWeightGradients[layerIndex][neuronIndex],
                allLayerGradients[layerIndex][neuronIndex],
                learningRate
            );
        }
    }
}