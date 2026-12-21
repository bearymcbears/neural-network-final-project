#include "NeuralNetwork.h"
#include "NeuralFunctions.h"
#include "Activation.h"
#include <cassert>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

NeuralNetwork::NeuralNetwork(std::vector<Layer> layers):layers(layers) {
	
}

std::vector<double> NeuralNetwork::calculateOuput(const std::vector<double>& inputValues) {
	std::vector<double> values = inputValues;

	for (int i = 0; i < layers.size(); i++) {
		values = layers[i].calculateOutput(values);
	}

	//return Neural::softMax(values); dont wanna do the softmax deirvative rn
	return values;
}



std::vector<double> NeuralNetwork::calculateOuput(const std::vector<double>& inputValues, int layerNum) {
	assert(layerNum >= 0 && layerNum < layers.size() && "jus checkibng that tge specific layer you want exists");//0 just gives back the input, the first layer uses that in backprop
	
	std::vector<double> values = inputValues;

	for (int i = 0; i < layerNum; i++) {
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


void NeuralNetwork::calculateGradients(const std::vector<double>& inputValues, const std::vector<double>& expectedValues) {

	//this first parts just for the last layer so we can start the gradient descent process
	Layer& curr = layers.at(layers.size() - 1);//last layer


	std::vector<double> predicted = calculateOuput(inputValues);//wehat dioe we think the valye is
	std::vector<double> last = calculateOuput(inputValues, layers.size() - 1);//last layers outputs

	assert((curr.getNodes().size() == predicted.size()) && (curr.getNodes().size() == expectedValues.size()) && "if the output vector is different sized than the output layer or the expected is different from the output we have problems");

	// does the final layer, the ouput layer gradients
	for (int i = 0; i < curr.getNodes().size();i++) {//iterate over every node
		Node& currNode = curr.getNodes()[i];
		//JUST TO BE CLEAR THIS IS A TEMP VARIABLE RIGHT NOW WE WILL UPDATE THE ACTUAL NEURAL NETWORK LATER WILSON BE CAREFUL>
		//currNode.biasGradient = 2 * (predicted[i] - expectedValues[i]) * AccFunc::derivativeReLU(predicted[i]);//multioply how the loss is changing,(BTW THIS ONLY WORKS FOR RELU SINCE INSTEAD OF THE WEIGHTED SUM I PUT THE OUTPUT CUZ IT WORKS WITH HOW THE DERIVATIVE IS CALCULATED)
		//since this is the bias its just added to the activation so just ther derivative of the activation will tell us how the bias is changing it since its linear
		
		currNode.biasGradient = 2 * (predicted[i] - expectedValues[i]);//now last layer is using identity so no derivative
		
		currNode.totalBiasGradient += currNode.biasGradient;

		//knw we calcuakfte the weight gradient fir each one
		currNode.weightGradient = std::vector < double>(currNode.weightsIn.size());
		for (int j = 0;j < currNode.weightsIn.size();j++) {
			currNode.weightGradient[j] = currNode.biasGradient * last[j];//weights are added like biases but mutliplied too so the derivative will be multiplied by the activation.
			currNode.totalWeightGradient[j] = currNode.totalWeightGradient[j] + currNode.weightGradient[j];
		}

		// store gradient
		
		curr.getNodes()[i].biasGradient = currNode.biasGradient;
		curr.getNodes()[i].weightGradient = currNode.weightGradient;
	}

	// calculates all the layers before the final output layer gradients
	for (int i = layers.size() - 2; i >= 0; i--) {
		Layer& layer = layers.at(i);
		Layer& next = layers.at(i + 1);
		predicted = calculateOuput(inputValues, i + 1);
		last = calculateOuput(inputValues, i);

		for (int j = 0; j < layer.getNodes().size(); j++) {//iterate over every node
			Node& currNode = layer.getNodes()[j];

			double sum = 0;
			for (int k = 0; k < next.getNodes().size(); k++) {
				sum += next.getNodes()[k].biasGradient * next.getNodes()[k].weightsIn[j];
			}

			currNode.biasGradient = sum * AccFunc::derivativeReLU(predicted[j]);
			currNode.totalBiasGradient += currNode.biasGradient;

			currNode.weightGradient = std::vector<double>(currNode.weightsIn.size());
			for (int k = 0; k < currNode.weightsIn.size(); k++) {
				currNode.weightGradient[k] = currNode.biasGradient * last[k];//weights are added like biases but mutliplied too so the derivative will be multiplied by the activation.
				currNode.totalWeightGradient[k] += currNode.weightGradient[k];
			}
		}
	}
}

void NeuralNetwork::train(const std::vector<std::vector<double>>* trainingData, const std::vector<std::vector<double>>* expectedValues, double learningRate) {
	for (int i = 0; i < layers.size(); i++) {
		Layer* layer = &layers[i];
		for (int j = 0; j < layer->getNodes().size(); j++) {
			Node* node = &layer->getNodes()[j];
			for (int k = 0; k < node->totalWeightGradient.size(); k++) {
				node->totalWeightGradient[k] = 0;
			}
			node->totalBiasGradient = 0;
		}
	}

	for (int i = 0; i < trainingData->size(); i++) {
		calculateGradients((*trainingData)[i], (*expectedValues)[i]);
	}

	for (int i = 0; i < layers.size(); i++) {
		Layer* layer = &layers[i];
		for (int j = 0; j < layer->getNodes().size(); j++) {
			Node* node = &layer->getNodes()[j];

			for (int k = 0; k < node->weightsIn.size(); k++) {
				node->weightsIn[k] -= ((node->totalWeightGradient[k] / trainingData->size()) * learningRate);
			}
			node->bias -= ((node->totalBiasGradient / trainingData->size()) * learningRate);
		}
	}
}

int NeuralNetwork::saveNetwork() {
	std::ofstream outFS;

	outFS.open("network.txt");
	if (!outFS.is_open()) {
		std::cout << "Could not open network.txt." << std::endl;
		return 1;
	}

	outFS << std::setprecision(17);

	outFS << "layers:" << layers.size() << std::endl;
	for (int i = 0; i < layers.size(); i++) {
		outFS << "layer" << i << ":" << layers[i].getNodes().size() << "nodes" << std::endl;
		for (int j = 0; j < layers[i].getNodes().size(); j++) {
			outFS << "bias" << j << ":" << layers[i].getNodes()[j].bias << std::endl;
			for (int k = 0; k < layers[i].getNodes()[j].weightsIn.size(); k++) {
				outFS << k << ":" << layers[i].getNodes()[j].weightsIn[k] << std::endl;
			}
		}
	}

	outFS.close();

	return 0;
}

int NeuralNetwork::loadNetwork() {
	std::ifstream inFS;

	inFS.open("network.txt");
	if (!inFS.is_open()) {
		std::cout << "Could not open network.txt." << std::endl;
		return 1;
	}

	int layerCount = 0;
	std::vector<int> nodeCounts;
	std::vector<std::vector<Node>> loadedNodes;

	std::string line;
	while (std::getline(inFS, line)) {
		size_t colon = line.find(':');
		if (colon == std::string::npos) {
			std::cout << "network.txt has a line without a ':'." << std::endl;
			return 1;
		}

		std::string name = line.substr(0, colon);
		double value;
		try {
			value = std::stod(line.substr(colon + 1));
		}
		catch (...) {
			std::cout << "network.txt has a line without a number." << std::endl;
			return 1;
		}

		if (name == "layers") {
			layerCount = static_cast<int>(value);
		}
		else if (name.rfind("layer", 0) == 0) {
			loadedNodes.push_back(std::vector<Node>());
			nodeCounts.push_back(static_cast<int>(value));
		}
		else if (name.rfind("bias", 0) == 0) {
			if (loadedNodes.empty()) {
				std::cout << "network.txt has a bias before any layer." << std::endl;
				return 1;
			}
			Node node{};
			node.bias = value;
			loadedNodes.back().push_back(node);
		}
		else {
			if (loadedNodes.empty() || loadedNodes.back().empty()) {
				std::cout << "network.txt has a weight before any bias." << std::endl;
				return 1;
			}
			loadedNodes.back().back().weightsIn.push_back(value);
		}
	}

	inFS.close();

	if (layerCount <= 0 || loadedNodes.size() != layerCount) {
		std::cout << "network.txt says " << layerCount << " layers but has " << loadedNodes.size() << "." << std::endl;
		return 1;
	}

	for (int i = 0; i < loadedNodes.size(); i++) {
		if (loadedNodes[i].empty() || loadedNodes[i].size() != nodeCounts[i]) {
			std::cout << "network.txt layer " << i << " says " << nodeCounts[i] << " nodes but has " << loadedNodes[i].size() << "." << std::endl;
			return 1;
		}

		size_t weightCount = (i == 0) ? loadedNodes[0][0].weightsIn.size() : loadedNodes[i - 1].size();
		for (int j = 0; j < loadedNodes[i].size(); j++) {
			if (weightCount == 0 || loadedNodes[i][j].weightsIn.size() != weightCount) {
				std::cout << "network.txt layer " << i << " node " << j << " has the wrong number of weights." << std::endl;
				return 1;
			}
		}
	}

	// the file has to be the same shape as the network made in main, otherwise an old network.txt would replace it
	if (loadedNodes.size() != layers.size()) {
		std::cout << "network.txt has " << loadedNodes.size() << " layers but this network has " << layers.size() << "." << std::endl;
		return 1;
	}
	for (int i = 0; i < loadedNodes.size(); i++) {
		std::vector<Node>& current = layers[i].getNodes();
		if (loadedNodes[i].size() != current.size() || loadedNodes[i][0].weightsIn.size() != current[0].weightsIn.size()) {
			std::cout << "network.txt layer " << i << " is a different size than this network's layer " << i << "." << std::endl;
			return 1;
		}
	}

	std::vector<Layer> loaded;
	for (int i = 0; i < loadedNodes.size(); i++) {
		for (int j = 0; j < loadedNodes[i].size(); j++) {
			Node& node = loadedNodes[i][j];
			node.activation = layers[i].getNodes()[j].activation; // not saved in the file, so keep the one main gave this layer
			node.weightGradient.assign(node.weightsIn.size(), 0.0);
			node.totalWeightGradient.assign(node.weightsIn.size(), 0.0);
			node.biasGradient = 0.0;
			node.totalBiasGradient = 0.0;
		}
		loaded.push_back(Layer(loadedNodes[i]));
	}

	layers = loaded;
	return 0;
}