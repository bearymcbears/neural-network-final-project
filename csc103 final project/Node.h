#ifndef NODE_H
#define NODE_H

#include <vector>

struct Node {
	std::vector<double> weightsIn;
	double bias;
	double (*activation)(double);
};

#endif 
