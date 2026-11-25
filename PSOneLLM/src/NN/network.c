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


LinearLayer *createLinearLayer(int in, int out){
    LinearLayer *ll  = malloc(sizeof(LinearLayer));
    int *wBuff = malloc(in * out * sizeof(int));
    assert(ll && wBuff);

    Matrix w;
    matrixInitRandom(&w, out, in, wBuff);
    initLinearLayer(ll, &w);

    return ll;
}

AttentionLayer *createAttentionLayer(int dim, int nHeads, int nKVHeads){
    AttentionLayer *al = malloc(sizeof(AttentionLayer));
    assert(al);

    int nRep = (int)nHeads / nKVHeads;
    int headDim = (int)dim / nHeads;

    LinearLayer *wq = createLinearLayer(dim, nHeads * headDim);
    LinearLayer *wk = createLinearLayer(dim, nKVHeads * headDim);
    LinearLayer *wv = createLinearLayer(dim, nKVHeads * headDim);
    LinearLayer *wo = createLinearLayer(nHeads * headDim, dim);

    initAttention(al, dim, nHeads, nKVHeads, nRep, headDim, wq, wk, wv, wo);

    return al;
}