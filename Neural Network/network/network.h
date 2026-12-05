#pragma once

#include "../layer/layer.h"

#include <algorithm>
#include <iostream>
#include <cstdint>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>


class Network
{
	public:

		Network(const std::vector<int>& layersNeuronCount, int inputSize);

		bool saveModel(const std::string& filePath) const;

		bool loadModel(const std::string& filePath);











		bool forward(const std::vector<double>& inputs);

		std::vector<double> getResult() const;

		double calculateLoss(int correctLabel) const;

		double calculateLoss(int correctLabel);

		std::vector<double> calculateOutputGradients(int correctLabel);

		std::vector<std::vector<double>> calculateOutputWeightGradients(int correctLabel);

		void updateOutputLayer(int correctLabel, double learningRate);

		std::vector<double> calculateHiddenGradients(std::size_t layerIndex, const std::vector<double>& nextLayerGradients);

		std::vector<std::vector<double>> calculateWeightGradients(std::size_t layerIndex,const std::vector<double>& layerGradients,const std::vector<double>& inputs);

		void updateNetwork(const std::vector<std::vector<double>>& allLayerGradients, const std::vector<std::vector<std::vector<double>>>& allWeightGradients,double learningRate);

		std::vector<Layer>& getLayers()
		{
			return layers;
		}



	private:

		std::vector<Layer> layers;

		std::vector<double> networkResult;

		const char magic[8] = { 'M','N','I','S','T','N','N','1' };
};