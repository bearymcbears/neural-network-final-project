#include "NeuralNetwork.h"
#include "NeuralFunctions.h"


NeuralNetwork::NeuralNetwork(std::vector<Layer> layers) {
	this->layers = layers;
}

std::vector<double> NeuralNetwork::calculateOuput(const std::vector<double>& inputValues) {
	std::vector<double> values = inputValues;

	for (int i = 0; i < layers.size(); i++) {
		values = layers[i].calculateOutput(values);
	}

	return values;
}

double NeuralNetwork::calculateLoss(const std::vector<double>& inputValues, const std::vector<double>& expectedValues) {
	std::vector<double> values = NeuralNetwork::calculateOuput(inputValues);
	double totalCost = 0;

	for (int i = 0; i < values.size(); i++) {
		totalCost += Neural::nodeCost(values[i], expectedValues[i]);
	}

	return totalCost / values.size();
}