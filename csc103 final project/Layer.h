#ifndef LAYER_H
#define LAYER_H

#include "Node.h"
#include <vector>
#include <array>

class Layer {
	public:
		Layer(std::vector<Node> nodes);
		std::vector<double> CalculateOutput(std::vector<double> values);
	private:
		std::vector<Node> nodes;	
		std::vector<double> valuesIn;
};

#endif


