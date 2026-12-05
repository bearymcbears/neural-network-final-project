#ifndef LAYER_H
#define LAYER_H

#include "Node.h"
#include <vector>
#include <array>

template <std::size_t N>
class Layer {
	public:
		Layer(std::vector<Node> nodes);
	private:
		std::vector<Node> nodes;
		double[] CalculateOutput(const std::array<int, N>& arr);
};

#endif


