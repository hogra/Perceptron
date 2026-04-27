#include "Layer.h"
#include "ActivationFunctions.h"
#include <iostream>
#include <random>
#include <stdexcept>
#include <cmath>

Layer::Layer(int input_size, int output_size, const std::string& activation_name)
        : weights(output_size, input_size),
          biases(output_size),
          output(output_size),
          weightsGradient(output_size, input_size),
          biasesGradient(output_size),
          activation_name(activation_name) {

    if (activation_name == "relu") {
        activation_func = ActivationFunctions::relu;
    }
    else if (activation_name == "sigmoid") {
        activation_func = [](double x) {
            return 1.0 / (1.0 + exp(-std::max(-6.0, std::min(6.0, x))));
        };
    }
    else if (activation_name == "tanh") {
        activation_func = ActivationFunctions::tanh;
    }
    else if (activation_name == "softmax") {
        activation_func = [](double x) { return x; }; // Softmax is applied as a vector function in forwardPass
    }
    else {
        throw std::invalid_argument("Unsupported activation function: " + activation_name);
    }

    initializeWeights(input_size, output_size);
}

Eigen::VectorXd Layer::forwardPass(const Eigen::VectorXd& input) {
    inputCache = input; // Сохраняем вход для backward pass
    output = weights * input + biases;

    if (activation_name == "softmax") {
        output = ActivationFunctions::softmax(output);
    } else {
        output = output.unaryExpr(activation_func);
    }

    return output;
}

Eigen::VectorXd Layer::backwardPassOutputLayer(const Eigen::VectorXd& outputGradient) {
    Eigen::VectorXd current_delta; // outputGradient = dL/da (градиент от следующего слоя)
    if (activation_name == "softmax") {
        current_delta = outputGradient; // Для softmax + cross-entropy dL/da = dL/dz
    } else {
        auto activationDerivative = [this](double x) {
            if (activation_name == "relu") {
                return ActivationFunctions::reluDerivative(x);
            } else if (activation_name == "sigmoid") {
                return ActivationFunctions::sigmoidDerivative(x);
            } else if (activation_name == "tanh") {
                return ActivationFunctions::tanhDerivative(x);
            }
            throw std::runtime_error("Unsupported activation function derivative for " + activation_name);
        };
        Eigen::VectorXd activationDeriv = output.unaryExpr(activationDerivative);

        current_delta = outputGradient.cwiseProduct(activationDeriv);
    }
    // Накопление градиентов
    weightsGradient += current_delta * inputCache.transpose();
    biasesGradient += current_delta;

    return current_delta;
}

Eigen::VectorXd Layer::backwardPassHiddenLayer(
        const Eigen::VectorXd& nextLayerDelta,
        const Eigen::MatrixXd& nextLayerWeights) {
    if (nextLayerDelta.size() != nextLayerWeights.rows()) {
        std::stringstream ss;
        ss << "Next layer delta size (" << nextLayerDelta.size()
           << ") mismatch with next layer weights rows (" << nextLayerWeights.rows()
           << ") during matrix multiplication (W_T * dL/dz_next).";
        throw std::invalid_argument(ss.str());
    }
    Eigen::VectorXd dL_da_current = nextLayerWeights.transpose() * nextLayerDelta;

    auto activationDerivative = [this](double x) {
        if (activation_name == "relu") {
            return ActivationFunctions::reluDerivative(x);
        } else if (activation_name == "sigmoid") {
            return ActivationFunctions::sigmoidDerivative(x);
        } else if (activation_name == "tanh") {
            return ActivationFunctions::tanhDerivative(x);
        }
        throw std::runtime_error("Unsupported activation function derivative for " + activation_name);
    };
    Eigen::VectorXd activationDeriv = output.unaryExpr(activationDerivative);

    Eigen::VectorXd current_delta = dL_da_current.cwiseProduct(activationDeriv);

    weightsGradient += current_delta * inputCache.transpose();
    biasesGradient += current_delta;

    return current_delta;
}

void Layer::updateWeights(double learningRate) {
    double grad_norm = weightsGradient.norm();

    if (grad_norm > 0.5) { // Отсечение градиентов (защита от "взрыва")
        weightsGradient = (weightsGradient / grad_norm) * 0.5;
        biasesGradient = (biasesGradient / grad_norm) * 0.5;
    }

    weights -= learningRate * (weightsGradient + 0.001 * weights); // Обновление весов с L2-регуляризацией
    biases -= learningRate * biasesGradient;
}

void Layer::resetGradients() {
    weightsGradient.setZero();
    biasesGradient.setZero();
}

void Layer::initializeWeights(int input_size, int output_size) {
    std::random_device rd;
    std::mt19937 gen(rd());
    double range = 0.01;
    std::uniform_real_distribution<> dis(-range, range);

    for (int i = 0; i < weights.rows(); ++i) {
        for (int j = 0; j < weights.cols(); ++j) {
            weights(i, j) = dis(gen);
        }
        biases(i) = dis(gen);
    }
}
