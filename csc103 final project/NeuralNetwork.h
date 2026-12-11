#include "Layer.h"
#include "Node.h"
#include "NeuralFunctions.h"
#include <vector>


class NeuralNetwork {
	std::vector<Layer> layers;
	
	public:
		NeuralNetwork(std::vector<Layer> layers);

		std::vector<double> CalculateOuput(std::vector<double>& inputValues) {
			std::vector<double> values = inputValues;

			for (int i = 0; i < layers.size(); i++) {
				values = layers[i].CalculateOutput(values);
			}

			return values;
		}

		double CalculateLoss(std::vector<double>& inputValues, std::vector<double>& expectedValues) {
			std::vector<double> values = inputValues;
			double totalCost = 0;

			for (int i = 0; i < inputValues.size(); i++) {
				
			}
			

		}
};