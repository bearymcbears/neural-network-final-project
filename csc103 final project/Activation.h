#ifndef ACTIVATION_h
#define ACTIVATION_H

#include <cmath>

namespace AccFunc {
    inline double ReLU(double x) {
        return x > 0 ? x : 0;
    }

    inline double Sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }
}

#endif
