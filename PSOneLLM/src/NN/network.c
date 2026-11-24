#include "NN/network.h"

void networkForward(Network *nn, Matrix *x, Matrix *y, ForwardCtx *ctx){
    for (int i = 0; i < nn->numLayers; i++){
        nn->layers[i].forward(&nn->layers[i], x, y, ctx);
    }
}