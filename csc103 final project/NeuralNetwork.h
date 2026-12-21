#ifndef NEURALNETWORK_H
#define NEURALNETWORK_H

#include "Layer.h"
#include "Node.h"
#include <vector>


class NeuralNetwork {
	std::vector<Layer> layers;
	
	public:
		NeuralNetwork(std::vector<Layer> layers);

		// gets the values of the whole network
		std::vector<double> calculateOuput(const std::vector<double>& inputValues);
		std::vector<double> calculateOuput(const std::vector<double>& inputValues,int layerNum);//how many layers back from the last do you wanna be
		//runs the first layerNum layers, 0 returns the input unchanged

		// get the overall loss of network
		double calculateLoss(const std::vector<double>& inputValues, const std::vector<double>& expectedValues);
		
		void calculateGradients(const std::vector<double>& inputValues, const std::vector<double>& expectedValues);

		void train(const std::vector<std::vector<double>>* trainingData, const std::vector<std::vector<double>>* expectedValues, double learningRate);

		int saveNetwork();
		int loadNetwork();
};

#endif