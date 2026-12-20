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
		//btw it starts at 1 not 0 so ye

		// get the overall loss of network
		double calculateLoss(const std::vector<double>& inputValues, const std::vector<double>& expectedValues);
		
		void calculateGradients(const std::vector<double>& inputValues, const std::vector<double>& expectedValues);

		void train(const std::vector<std::vector<double>>* trainingData, const std::vector<std::vector<double>>* expectedValues, double learningRate);
};