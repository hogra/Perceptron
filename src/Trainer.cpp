#include "Trainer.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <iomanip>
#include <iostream>

void Trainer::train(NeuralNetwork& net,
                    const TrainingData* trainData,
                    int dataSize,
                    int epochs,
                    double learningRate,
                    [[maybe_unused]] int batch_size) {

    if (dataSize <= 0 || epochs <= 0) {
        std::cerr << "Неверные параметры обучения" << std::endl;
        return;
    }

    int* indices = new int[dataSize];
    for (int i = 0; i < dataSize; i++) {
        indices[i] = i;
    }

    double best_loss = std::numeric_limits<double>::max();
    const int patience = 10;
    int no_improvement = 0;

    std::random_device rd;
    std::mt19937 g(rd());

    for (int epoch = 0; epoch < epochs; epoch++) {
        std::shuffle(indices, indices + dataSize, g);
        double epochLoss = 0.0;

        for (int i = 0; i < dataSize; i += batch_size) {
            int current_batch_size = std::min(batch_size, dataSize - i);
            if (current_batch_size <= 0) continue;

            // Сброс градиентов для текущего батча ПЕРЕД обработкой точек данных
            for (int k = 0; k < net.getLayerCount(); ++k) {
                net.getLayer(k)->resetGradients();
            }

            TrainingData* batch = new TrainingData[current_batch_size];
            for (int j = 0; j < current_batch_size; j++) {
                batch[j] = trainData[indices[i + j]];
            }

            // Обработка каждой точки данных в батче
            for (int j = 0; j < current_batch_size; ++j) {
                const auto& data_point = batch[j];
                Eigen::VectorXd output = net.forwardPass(data_point.input);
                Eigen::VectorXd current_delta; // Это будет последовательно представлять dL/dz для текущего слоя

                // Вычисление начальной дельты для выходного слоя
                Layer* outputLayer = net.getLayer(net.getLayerCount() - 1);
                Eigen::VectorXd output_error_dL_da = output - data_point.target;
                current_delta = outputLayer->backwardPassOutputLayer(output_error_dL_da);


                // Усиление градиента для бинарного классификатора
                if (outputLayer->getActivationName() == "sigmoid") {
                    if (data_point.target(0) > 0.5) { // Цель 1.0 (Сбой)
                        current_delta *= 100.0; // Увеличенный коэффициент усиления
                    }
                }

                // Обратный проход через скрытые слои
                for (int k = net.getLayerCount() - 2; k >= 0; k--) {
                    Layer* layer = net.getLayer(k);
                    Layer* nextLayer = net.getLayer(k + 1);
                    current_delta = layer->backwardPassHiddenLayer(current_delta, nextLayer->getWeights());

                    // Проверка current_delta после каждого обратного прохода скрытого слоя
                    if (current_delta.array().isNaN().any() || current_delta.array().isInf().any()) {
                        std::cerr << "Ошибка: Обнаружены NaN/Inf в current_delta после обратного прохода для слоя "
                        << k << " в эпоху " << epoch << ", батч " << i/batch_size << ", образец " << j << std::endl;
                        continue;
                    }
                }
            }

            for (int k = 0; k < net.getLayerCount(); ++k) {
                Layer* layer = net.getLayer(k);
                layer->updateWeights(learningRate / current_batch_size);
            }

            delete[] batch;
        }

        for (int i = 0; i < dataSize; i++) {
            Eigen::VectorXd output = net.forwardPass(trainData[i].input);
            if (output.size() != trainData[i].target.size()) {
                std::cerr << "Ошибка: Несоответствие размера вывода (" << output.size() << ") и размера цели (" <<
                trainData[i].target.size() << ") при расчете потерь по индексу данных " << i << std::endl;
                continue;
            }
            Eigen::VectorXd error_vec = output - trainData[i].target;
            epochLoss += error_vec.squaredNorm();
        }
        if (dataSize > 0) {
            epochLoss /= dataSize;
        } else {
            epochLoss = 0.0;
        }

        if (std::isnan(epochLoss) || std::isinf(epochLoss)) {
            std::cerr << "Ошибка: Потери эпохи NaN или Inf. Обучение прекращено." << std::endl;
            break;
        }

        if (epochLoss < best_loss) {
            best_loss = epochLoss;
            no_improvement = 0;
        } else {
            no_improvement++;
            if (no_improvement >= patience) {
                std::cout << "Ранняя остановка на эпохе " << epoch + 1 << " из-за отсутствия улучшений.\n";
                break;
            }
        }

        if (epoch % 10 == 0 && epoch > 0 && no_improvement > 0) {
            learningRate *= 0.9;
            std::cout << "Скорость обучения скорректирована до: " << learningRate << std::endl;
        }

        std::cout << "Эпоха: " << epoch + 1 << "/" << epochs
                  << ", Потери: " << std::fixed << std::setprecision(6) << epochLoss << std::endl;
    }

    delete[] indices;
}
