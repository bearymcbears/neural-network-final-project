#ifndef LAYER_H
#define LAYER_H

#include "Node.h"
#include <vector>
#include <array>

class Layer {
	public:
		Layer(std::vector<Node> nodes); 
		// takes values, applies weights, add bias, and activate. gives output this layer
		std::vector<double> calculateOutput(const std::vector<double>& values); 
		std::vector<Node>& getNodes();
		
	private:
		std::vector<Node> nodes;	
};

#endif


