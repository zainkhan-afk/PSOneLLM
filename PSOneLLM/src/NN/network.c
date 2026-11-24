#include "NN/network.h"


void addLayer(Network *nn, BaseLayer *layer){
    assert(nn->numLayers < MAX_LAYERS);
    nn->layers[nn->numLayers] = layer;
    nn->numLayers++;
}

void networkForward(Network *nn, Matrix *x, ForwardCtx *ctx){
    const Matrix *in = x;
    for (int i = 0; i < nn->numLayers; i++){
        //nn->layers[i]->forward(nn->layers[i], in, )
        nn->layers[i]->forward(nn->layers[i], in, &nn->outs[i], ctx);
        in = &nn->outs[i];
    }
}