// NN/layers/attention.c

#include "NN/layers/attention.h"

void initAttention(AttentionLayer *al, int dim, int nHeads, int nKVHeads, int nRep, int headDim
, LinearLayer *wq, LinearLayer *wk, LinearLayer *wv, LinearLayer *wo){
    al->dim = dim;
    al->nHeads = nHeads;
    al->nKVHeads = nKVHeads;
    al->nRep = nRep;
    al->headDim = headDim;

    al->wq = wq;
    al->wk = wk;
    al->wv = wv;
    al->wo = wo;


    al->base.forward = attentionForward;
    al->base.destroy = attentionDestroy;
}
void attentionForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    AttentionLayer *al = (AttentionLayer *)layer;

    matrixMatrixMultiplyTranspose(x, al->wq, &al->xq); // [T x 64]
    matrixMatrixMultiplyTranspose(x, al->wk, &al->xk); // [T x 32]
    matrixMatrixMultiplyTranspose(x, al->wv, &al->xv); // [T x 32]

    // Apply Rotary Embeddings here
}

void attentionDestroy(BaseLayer *layer){
    AttentionLayer *a = (AttentionLayer *)layer;
    a->wq->base.destroy(a->wq);
    a->wk->base.destroy(a->wk);
    a->wv->base.destroy(a->wv);
    a->wo->base.destroy(a->wo);
    // free scratch buffers / KV cache
    free(a);
}