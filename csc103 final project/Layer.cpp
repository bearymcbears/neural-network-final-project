#include "Layer.h"
#include "Activation.h"
#include "cassert"


Layer::Layer(std::vector<Node> nodes) : nodes(nodes) {}


std::vector<Node>& Layer::getNodes() {
	return nodes;
}
std::vector<double> Layer::calculateOutput(const std::vector<double>& values) {
	std::vector<double> outputValues;

	for (int i = 0; i < nodes.size(); i++) {
		double sum = 0;
		assert(values.size() == nodes[i].weightsIn.size());

		for (int j = 0; j < nodes[i].weightsIn.size(); j++) {
			sum += values[j] * nodes[i].weightsIn[j];
		}
		
		sum += nodes[i].bias;
		outputValues.push_back(nodes[i].activation(sum));
	}

	return outputValues;
}