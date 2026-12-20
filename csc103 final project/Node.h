#ifndef NODE_H
#define NODE_H

#include <vector>

// struct used to encapsulate all the data 
struct Node {
	std::vector<double> weightsIn; // strength of connection between this node and all nodes in prev layer
	double bias;
	std::vector<double> weightGradient;//gradient for every weigth
	std::vector<double> totalWeightGradient;
	double biasGradient;//gradient for da bias
	double totalBiasGradient;
	double (*activation)(double); // function pointer to different activation functions
};

#endif 
