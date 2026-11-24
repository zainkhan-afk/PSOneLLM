// NN/network.h

#ifndef NETWORK_H
#define NETWORK_H

#include "primitives/matrix.h"
#include "NN/layers/base.h"

typedef struct{
    BaseLayer* layers;
    int numLayers;
} Network;


void networkForward(Network *nn, Matrix *x, Matrix *y, ForwardCtx *ctx);

#endif