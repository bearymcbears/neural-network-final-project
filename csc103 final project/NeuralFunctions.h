#ifndef NEURALFUNCTIONS_H
#define NEURALFUNCTIONS_H
#include "Layer.h"
#include <vector>

namespace Neural {
	double NodeCost(double outputValue, double expectedValue) {
		double error = expectedValue - outputValue;
		return error * error;
	};

};

#endif 