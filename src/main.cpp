#include "NeuralNetwork.h"
#include "Trainer.h"
#include "DataLoader.h"
#include <iostream>
#include <map>
#include <windows.h>
#include <random>
#include <numeric>
#include <iomanip>
#include <vector>

NeuralNetwork createBinaryClassifier() {
    NeuralNetwork net;
    net.addLayer(5, 128, "relu");
    net.addLayer(128, 64, "relu");
    net.addLayer(64, 1, "sigmoid");
    return net;
}

NeuralNetwork createFailureClassifier(int output_size) {
    NeuralNetwork net;
    net.addLayer(5, 128, "relu");
    net.addLayer(128, 64, "relu");
    net.addLayer(64, output_size, "softmax");
    return net;
}

void analyzeFailurePatterns(const EquipmentData* data, int count) {
    std::map<std::string, std::vector<double>> failure_stats;

    for (int i = 0; i < count; ++i) {
        if (data[i].has_failure) {
            failure_stats[data[i].failure_type].push_back(data[i].rotational_speed);
        }
    }

    for (const auto& entry : failure_stats) {
        const std::string& type = entry.first;
        const std::vector<double>& speeds = entry.second;
        if (speeds.empty()) continue;

        double avg = std::accumulate(speeds.begin(), speeds.end(), 0.0) / speeds.size();
        auto minmax = std::minmax_element(speeds.begin(), speeds.end());

        std::cout << type << ": avg_speed=" << avg
                  << " min=" << *minmax.first << " max=" << *minmax.second
                  << " count=" << speeds.size() << "\n";
    }
}

std::vector<Eigen::VectorXd> generateRandomTestCases() {
    std::vector<Eigen::VectorXd> test_cases;
    std::random_device rd;
    std::mt19937 gen(rd());

    std::uniform_real_distribution<> dist_air_temp(295.0, 305.0);
    std::uniform_real_distribution<> dist_proc_temp(305.0, 315.0);
    std::uniform_real_distribution<> dist_rot_speed(1165.0, 2890.0); // Use double for consistency
    std::uniform_real_distribution<> dist_torque(0.0, 80.0);
    std::uniform_real_distribution<> dist_tool_wear(0.0, 255.0);

    for (int i = 0; i < 10; ++i) {
        Eigen::VectorXd test_case(5);
        test_case << dist_air_temp(gen),
                dist_proc_temp(gen),
                dist_rot_speed(gen),
                dist_torque(gen),
                dist_tool_wear(gen);
        test_cases.push_back(test_case);
    }
    return test_cases;
}

void testModel(NeuralNetwork& binary_net,
               NeuralNetwork& failure_net,
               const Eigen::VectorXd& normalized_input,
               const Eigen::VectorXd& original_input,
               const std::map<std::string, int>& failure_types) {

    std::cout << "\nПрогноз для входных данных: " << original_input.transpose() << "\n";

    Eigen::VectorXd binary_pred = binary_net.forwardPass(normalized_input);
    bool has_failure = binary_pred(0) > 0.5;

    if (has_failure) {
        std::cout << "  Результат бинарного классификатора: ОТКАЗ ОБНАРУЖЕН (вероятность: "
        << std::fixed << std::setprecision(2) << binary_pred(0) * 100 << "%)\n";

        if (failure_net.getLayerCount() > 0 && !failure_types.empty()) {
            Eigen::VectorXd failure_pred = failure_net.forwardPass(normalized_input);
            int predicted_type_index = 0;
            double confidence = failure_pred.maxCoeff(&predicted_type_index);

            std::string failure_name = "Неизвестно";
            for (const auto& entry : failure_types) {
                if (entry.second == predicted_type_index) {
                    failure_name = entry.first;
                    break;
                }
            }
            std::cout << "  Предсказанный тип отказа: " << failure_name
                      << " (уверенность: " << std::fixed << std::setprecision(2) << confidence * 100 << "%)\n";
        } else {
            std::cout << "  Классификатор типов отказов не обучен или нет типов отказов.\n";
        }
    } else {
        std::cout << "  Результат бинарного классификатора: Отказ не обнаружен (вероятность отказа: "
        << std::fixed << std::setprecision(2) << binary_pred(0) * 100 << "%)\n";
    }
}

int main() {
    SetConsoleOutputCP(CP_UTF8);

    DataLoader loader("data/data.csv");
    if (!loader.loadData()) {
        std::cerr << "Не удалось загрузить данные!" << std::endl;
        return 1;
    }
    const int data_count = loader.getCount();
    const EquipmentData* data = loader.getData();
    std::cout << "Загружено " << data_count << " записей.\n";

    analyzeFailurePatterns(data, data_count);

    Eigen::VectorXd means(5), stds(5);
    means.setZero();
    stds.setZero();

    for (int i = 0; i < data_count; ++i) {
        means(0) += data[i].air_temperature;
        means(1) += data[i].process_temperature;
        means(2) += data[i].rotational_speed;
        means(3) += data[i].torque;
        means(4) += data[i].tool_wear;
    }
    means /= data_count;

    for (int i = 0; i < data_count; ++i) {
        stds(0) += pow(data[i].air_temperature - means(0), 2);
        stds(1) += pow(data[i].process_temperature - means(1), 2);
        stds(2) += pow(data[i].rotational_speed - means(2), 2);
        stds(3) += pow(data[i].torque - means(3), 2);
        stds(4) += pow(data[i].tool_wear - means(4), 2);
    }
    stds = (stds / data_count).array().sqrt();
    for (int i = 0; i < 5; ++i) {
        if (stds(i) < 1e-6) stds(i) = 1.0;
    }

    Trainer::TrainingData* binary_data = new Trainer::TrainingData[data_count];
    int binary_data_size = 0;

    Trainer::TrainingData* failure_type_data = new Trainer::TrainingData[data_count];
    int failure_type_data_size = 0;

    std::map<std::string, int> failure_types;

    for (int i = 0; i < data_count; ++i) {
        Eigen::VectorXd current_input(5);
        current_input << data[i].air_temperature, data[i].process_temperature, data[i].rotational_speed, data[i].torque,
        data[i].tool_wear;
        Eigen::VectorXd normalized_input = (current_input - means).cwiseQuotient(stds);

        binary_data[binary_data_size].input = normalized_input;
        binary_data[binary_data_size].target = Eigen::VectorXd(1);
        binary_data[binary_data_size].target << (data[i].has_failure ? 1.0 : 0.0);
        binary_data_size++;

        if (data[i].has_failure && data[i].failure_type != "No Failure") {
            if (failure_types.find(data[i].failure_type) == failure_types.end()) {
                int new_id = failure_types.size();
                failure_types[data[i].failure_type] = new_id;
            }
            failure_type_data[failure_type_data_size].input = normalized_input;
            failure_type_data_size++;
        }
    }

    int current_failure_idx = 0;
    for (int i = 0; i < data_count; ++i) {
        if (data[i].has_failure && data[i].failure_type != "No Failure") {
            if (current_failure_idx < failure_type_data_size) {
                failure_type_data[current_failure_idx].target = Eigen::VectorXd::Zero(failure_types.size());
                failure_type_data[current_failure_idx].target(failure_types[data[i].failure_type]) = 1.0;
                current_failure_idx++;
            }
        }
    }

    NeuralNetwork binary_net = createBinaryClassifier();
    Trainer trainer;
    std::cout << "\n--- Начало обучения бинарного классификатора ---\n";
    trainer.train(binary_net, binary_data, binary_data_size, 30, 0.001, 32);
    std::cout << "--- Обучение бинарного классификатора завершено ---\n";


    NeuralNetwork failure_net;
    if (failure_type_data_size > 0 && failure_types.size() > 0) {
        failure_net = createFailureClassifier(failure_types.size());
        std::cout << "\n--- Начало обучения классификатора типов отказов ---\n";
        trainer.train(failure_net, failure_type_data, failure_type_data_size, 30, 0.001, 16);
        std::cout << "--- Обучение классификатора типов отказов завершено ---\n";
    } else {
        std::cout << "\nНедостаточно данных для обучения классификатора типов отказов.\n";
    }

    std::cout << "\n--- Прогноз на 10 случайных входных данных ---\n";
    auto random_test_cases = generateRandomTestCases();
    for (const auto& test_case : random_test_cases) {
        Eigen::VectorXd normalized_case = (test_case - means).cwiseQuotient(stds);
        testModel(binary_net, failure_net, normalized_case, test_case, failure_types);
    }

    delete[] binary_data;
    delete[] failure_type_data;

    return 0;
}
