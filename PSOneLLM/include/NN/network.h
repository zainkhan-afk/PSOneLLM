// NN/network.h

#ifndef NETWORK_H
#define NETWORK_H

#include "primitives/matrix.h"
#include "NN/layers/base.h"

#define MAX_LAYERS 16

typedef struct{
    BaseLayer *layers[MAX_LAYERS];
    Matrix outs[MAX_LAYERS];
    int numLayers;
} Network;


void networkForward(Network *nn, Matrix *x, ForwardCtx *ctx);
void addLayer(Network *nn, BaseLayer *layer);

#endif