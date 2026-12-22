// RESOURCES https://www.youtube.com/watch?v=hfMk-kjRv4c&t=652s

#include "NeuralNetwork.h"
#include "Activation.h"
#include "File.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// builds one layer with count# of nodes and inputs as starting weights
// lev says to use mersenne twister for the random numbers
Layer makeLayer(int count, int inputs, std::mt19937& rng, double (*activation)(double)) {
	std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / inputs));// random starting weights scaled for ReLU so the signal doesnt blow up or die out
	std::vector<Node> nodes(count);

	for (Node& node : nodes) {
		node.weightsIn.resize(inputs);
		for (double& w : node.weightsIn) {
			w = dist(rng);
		}
		node.bias = 0.01; // small positive value so relu actiavtes at start
		node.weightGradient.assign(inputs, 0.0);
		node.totalWeightGradient.assign(inputs, 0.0);
		node.biasGradient = 0.0;
		node.totalBiasGradient = 0.0;
		node.activation = activation;
	}
	return Layer(nodes);
}

// what the network guessed
int argmax(const std::vector<double>& values) {
	return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

// how good it is guessing percent, not loss
double accuracy(NeuralNetwork& network, const std::vector<Image>& data) {
	int correct = 0;
	for (const Image& img : data) {
		if (argmax(network.calculateOuput(img.image)) == argmax(img.label)) {
			correct++;
		}
	}
	return static_cast<double>(correct) / data.size();
}

int main(int argc, char* argv[]) {
	std::string dir = argc > 1 ? argv[1] : "Resource/";
	if (dir.back() != '/' && dir.back() != '\\') {
		dir += '/';
	}

	constexpr int INPUTS = 28 * 28;
	constexpr int HIDDEN = 128;
	constexpr int HIDDEN2 = 64;
	constexpr int OUTPUTS = 10;
	constexpr int BATCH_SIZE = 32;
	constexpr double LEARNING_RATE = 0.0001;

	std::cout << "Loading MNIST from " << dir << "\n";
	std::vector<Image> trainSet = loadImage(dir + "TrainingData/train-images.idx3-ubyte", dir + "TrainingData/train-labels.idx1-ubyte");
	std::vector<Image> testSet = loadImage(dir + "TestData/t10k-images.idx3-ubyte", dir + "TestData/t10k-labels.idx1-ubyte");
	if (trainSet.empty() || testSet.empty()) {
		std::cerr << "\nCouldn't load MNIST, check the folder path\n";
		return 1;
	}
	std::cout << trainSet.size() << " training images, " << testSet.size() << " test images\n";

	std::mt19937 rng(103); 
	NeuralNetwork network({ makeLayer(HIDDEN, INPUTS, rng,AccFunc::ReLU),makeLayer(HIDDEN2, HIDDEN, rng,AccFunc::ReLU), makeLayer(OUTPUTS, HIDDEN2, rng,AccFunc::identity) });//the every layer is relu but the last one which is a new identity activation since we accidnetly left it as a purely relu function but negative percetns should be allowed pure relu kinda ruins the functions outputs and stops a whole input space also i made it bigger to fit the size i done remember where i saw the 128 64 10 but it worked well before.

	if (std::ifstream("network.txt").is_open()) {
		if (network.loadNetwork() == 0) {
			std::cout << "Loaded network from network.txt\n";
		}
		else {
			std::cout << "Starting with a new network, network.txt gets overwritten after the first epoch\n";
		}
	}

	std::cout << "Test accuracy before training: " << accuracy(network, testSet) * 100 << "%\n";

	std::vector<int> order(trainSet.size());
	std::iota(order.begin(), order.end(), 0);

	// trains forever, one epoch is one pass through all the training images
	// stop it with ctrl+c or by closing the window
	std::cout << "Training until stopped (ctrl+c to stop)\n";
	int epoch = 0;
	while (true) {
		epoch++;
		std::shuffle(order.begin(), order.end(), rng); // randomized order so epoch batch differs

		for (size_t start = 0; start < order.size(); start += BATCH_SIZE) {
			size_t end = std::min(start + BATCH_SIZE, order.size());

			std::vector<std::vector<double>> inputs;
			std::vector<std::vector<double>> expected;
			for (size_t i = start; i < end; i++) {
				inputs.push_back(trainSet[order[i]].image);
				expected.push_back(trainSet[order[i]].label);
			}

			network.train(&inputs, &expected, LEARNING_RATE);

			size_t batchNum = start / BATCH_SIZE;
			if (batchNum % 200 == 0) {
				std::cout << "  epoch " << epoch << ", batch " << batchNum << ", loss " << network.calculateLoss(inputs[0], expected[0]) << "\n";
			}
		}

		std::cout << "Epoch " << epoch << " test accuracy: " << accuracy(network, testSet) * 100 << "%\n";
		network.saveNetwork();
	}
}
