#include "Layer.h"
#include "Node.h"
#include <vector>


class NeuralNetwork {
	std::vector<Layer> layers;
	
	public:
		NeuralNetwork(std::vector<Layer> layers);

		// gets the values of the whole network
		std::vector<double> calculateOuput(const std::vector<double>& inputValues);

		// get the overall loss of network
		double calculateLoss(const std::vector<double>& inputValues, const std::vector<double>& expectedValues);

};