#ifndef ACTIVATION_FUNCTIONS_H
#define ACTIVATION_FUNCTIONS_H

#include <Eigen/Dense>
#include <cmath>
#include <algorithm>

class ActivationFunctions {
public:
    static double relu(double x) {
        return std::max(0.0, x);
    }

    static double tanh(double x) {
        return std::tanh(x);
    }

    static Eigen::VectorXd softmax(const Eigen::VectorXd& z) {
        double max_coeff = z.maxCoeff();
        Eigen::VectorXd exp_z = (z.array() - max_coeff).exp();
        double sum = exp_z.sum();
        return exp_z / sum;
    }

    static double reluDerivative(double x) {
        return x > 0 ? 1.0 : 0.0;
    }

    static double sigmoidDerivative(double x) {
        return x * (1.0 - x);
    }

    static double tanhDerivative(double x) {
        return 1.0 - x * x;
    }
};

#endif