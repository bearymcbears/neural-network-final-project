#include "NeuralNetwork.h"
#include "NeuralFunctions.h"
#include "Activation.h"
#include <cassert>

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
	assert(layerNum >= 1 && layerNum < layers.size() && "jus checkibng that tge specific layer you want exists");
	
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
		currNode.biasGradient = 2 * (predicted[i] - expectedValues[i]) * AccFunc::derivativeReLU(predicted[i]);//multioply how the loss is changing,(BTW THIS ONLY WORKS FOR RELU SINCE INSTEAD OF THE WEIGHTED SUM I PUT THE OUTPUT CUZ IT WORKS WITH HOW THE DERIVATIVE IS CALCULATED)
		//since this is the bias its just added to the activation so just ther derivative of the activation will tell us how the bias is changing it since its linear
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