#ifndef NEURALFUNCTIONS_H
#define NEURALFUNCTIONS_H
#include "Layer.h"
#include <vector>
#include <cassert>
#include <algorithm>
#include <cmath>


namespace Neural {
	inline double nodeCost(double outputValue, double expectedValue) {
		double error = expectedValue - outputValue;
		return error * error;
	};

	inline std::vector<double> softMax(const std::vector<double>& inputs) {//used to turn the outputs to percents its more complicated than lets say dividing by the sum or another way to normalize since it handles negatives cleaner adn makes the largest nunvr amplfied
		assert(!inputs.empty() && "makes sure the siuze isnr 0");//makes sure not broken
		
		int maxVal=inputs[0];
		for (int i = 1;i < inputs.size();i++) {
			if (inputs[i] > maxVal) { maxVal = inputs[i]; }
		}//finds the max its for safety so softmax doesnt overflow
	
		std::vector<double> normalizedOutputs(inputs.size());//the output vector
		double sum = 0.0;//the sum for each step
		for (int i = 0; i < inputs.size(); i++) {//iterate over the outputs and inputs
			normalizedOutputs[i] = std::exp(inputs[i] - maxVal);//set the value at the output
			sum += normalizedOutputs[i];//find the sum at the same timea safd setting for speeds sake
		}

		for (double& val : normalizedOutputs) {
			val /= sum;//divide evertrgning real quick to get thge softmax vecrtior
		}

		return normalizedOutputs;
	}

	

};

#endif 