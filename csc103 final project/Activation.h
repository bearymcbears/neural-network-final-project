#ifndef ACTIVATION_H
#define ACTIVATION_H

#include <cmath>

namespace AccFunc {//a namespace to keep global clean adna fnuice
    //inline functions so if we redifine it somewhere else maybe for a quick activation it wont break just good practice
    inline double ReLU(double x) {//commonly used activation
        return x > 0 ? x : 0;
    }
    inline double derivativeReLU(double x) {//derivative of the RELU actovation wea uised it for backprop
        return x > 0 ? 1 : 0;
    }

    inline double sigmoid(double x) {//signoid commonly useda ctivation for smoother boundry cuts apparantly works better for basic training
        return 1.0 / (1.0 + std::exp(-x));//risk of overflow since exp grows fast
    }
    inline double derivativeSigmoid(double x) {// signoiud defivative for backprop
        return (std::exp(-x))/((1+std::exp(-x))*(1+std::exp(-x)));//big ruisk of overflow since exp grows fast
    }

    inline double identity(double x) {
        return x;
    }
}

#endif
