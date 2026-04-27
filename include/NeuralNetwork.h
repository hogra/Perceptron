#ifndef NEURALNETWORK_H
#define NEURALNETWORK_H

#include "Layer.h"
#include <memory>
#include <vector>

class NeuralNetwork {
public:
    NeuralNetwork();

    // Конструктор перемещения
    // Позволяет перемещать объекты NeuralNetwork, что необходимо при возврате из функций.
    NeuralNetwork(NeuralNetwork&& other) noexcept;

    // Оператор присваивания перемещением
    // Позволяет присваивать один перемещаемый объект NeuralNetwork другому.
    NeuralNetwork& operator=(NeuralNetwork&& other) noexcept;

    // Удаляем операции копирования
    // Это важно, так как NeuralNetwork содержит unique_ptr, который не копируется.
    NeuralNetwork(const NeuralNetwork&) = delete;
    NeuralNetwork& operator=(const NeuralNetwork&) = delete;

    // Операции с сетью
    void addLayer(int inputSize, int outputSize, const std::string& activation);
    Eigen::VectorXd forwardPass(const Eigen::VectorXd& input);

    // Доступ к слоям
    Layer* getLayer(int index);
    const Layer* getLayer(int index) const;
    int getLayerCount() const { return layers.size(); }

private:
    std::vector<std::unique_ptr<Layer>> layers;

    // Объявление приватной константной функции-члена.
    // Важно, чтобы 'const' присутствовал как здесь, так и в определении.
    void checkLayerIndex(int index) const;
};

#endif // NEURALNETWORK_H
