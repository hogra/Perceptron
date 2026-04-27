#ifndef LAYER_H
#define LAYER_H

#include <Eigen/Dense>
#include <functional>
#include <string>
#include "ActivationFunctions.h"

class Layer {
public:
    Layer(int input_size, int output_size, const std::string& activation_name);

    Eigen::VectorXd forwardPass(const Eigen::VectorXd& input);
    Eigen::VectorXd backwardPassOutputLayer(const Eigen::VectorXd& outputGradient);
    Eigen::VectorXd backwardPassHiddenLayer(
            const Eigen::VectorXd& nextLayerGradient,
            const Eigen::MatrixXd& nextLayerWeights);
    void updateWeights(double learningRate);
    void resetGradients();

    const Eigen::MatrixXd& getWeights() const { return weights; }
    const Eigen::VectorXd& getBiases() const { return biases; }
    const Eigen::VectorXd& getOutput() const { return output; }
    const std::string& getActivationName() const { return activation_name; }
    const Eigen::MatrixXd& getWeightsGradient() const { return weightsGradient; }
    const Eigen::VectorXd& getBiasesGradient() const { return biasesGradient; }

    // Сеттеры
    void setWeights(const Eigen::MatrixXd& new_weights);
    void setBiases(const Eigen::VectorXd& new_biases);

private:
    Eigen::MatrixXd weights;
    Eigen::VectorXd biases;
    Eigen::VectorXd output;
    Eigen::MatrixXd weightsGradient;
    Eigen::VectorXd biasesGradient;
    Eigen::VectorXd inputCache;
    std::function<double(double)> activation_func;
    std::string activation_name;

    void initializeWeights(int input_size, int output_size);
};

#endif
