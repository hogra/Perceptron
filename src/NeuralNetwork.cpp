#include "NeuralNetwork.h"
#include <stdexcept>
#include <memory>

NeuralNetwork::NeuralNetwork() = default;

// Перемещает вектор слоев из другого объекта.
NeuralNetwork::NeuralNetwork(NeuralNetwork&& other) noexcept
        : layers(std::move(other.layers)) {}

// Перемещает вектор слоев из другого объекта, обрабатывая самоприсваивание.
NeuralNetwork& NeuralNetwork::operator=(NeuralNetwork&& other) noexcept {
    if (this != &other) {
        layers = std::move(other.layers);
    }
    return *this;
}

void NeuralNetwork::addLayer(int inputSize, int outputSize, const std::string& activation) {
    auto new_layer = std::make_unique<Layer>(inputSize, outputSize, activation);
    layers.push_back(std::move(new_layer));
}

// Выполняет прямой проход через нейронную сеть
Eigen::VectorXd NeuralNetwork::forwardPass(const Eigen::VectorXd& input) {
    if (layers.empty()) {
        throw std::runtime_error("В сети нет слоев");
    }

    Eigen::VectorXd current = input;
    for (const auto& layer_ptr : layers) {
        current = layer_ptr->forwardPass(current);
    }
    return current;
}

Layer* NeuralNetwork::getLayer(int index) {
    checkLayerIndex(index);
    return layers[index].get();
}


void NeuralNetwork::checkLayerIndex(int index) const {
    if (index < 0 || static_cast<size_t>(index) >= layers.size()) {
        throw std::out_of_range("Индекс слоя выходит за границы");
    }
}
