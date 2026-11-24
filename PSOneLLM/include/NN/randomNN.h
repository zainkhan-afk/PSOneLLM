// NN/randomNN.h
#ifndef RANDOMNN_H
#define RANDOMNN_H

#include "NN/network.h"

void buildRandomMLP(Network *nn, int numLayer, int inputSizes[]);
void freeRandomMLP(Network *nn);

#endif //RANDOMNN_H