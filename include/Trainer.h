#ifndef TRAINER_H
#define TRAINER_H

#include "NeuralNetwork.h"

class Trainer {
public:
    struct TrainingData {
        Eigen::VectorXd input;
        Eigen::VectorXd target;
    };

    void train(NeuralNetwork& network,
               const TrainingData* trainingData,
               int dataSize,
               int epochs,
               double learningRate,
               int batchSize = 32);

};

#endif