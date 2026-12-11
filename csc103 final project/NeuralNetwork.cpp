#include "NeuralNetwork.h"

NeuralNetwork::NeuralNetwork(std::vector<double> layers) {

}

std::vector<double> CalculateOuput(std::vector<double> inputValues) {
	std::vector<double> values = inputValues;

	for (int i = 0; i < layers.size(); i++) {
		values = layers[i].CalculateOutput(values);
	}

	return values;
}