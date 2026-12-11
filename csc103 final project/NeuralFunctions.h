#ifndef LOSS_H
#define LOSS_H
#include "Layer.h"
#include <vector>

namespace Loss {
	double NodeCost(double outputValue, double expectedValue) {
		double error = expectedValue - outputValue;
		return error * error;
	};

};

#endif 