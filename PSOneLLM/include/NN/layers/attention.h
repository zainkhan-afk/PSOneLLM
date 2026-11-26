// NN/layers/attention.h

#ifndef ATTENTION_H
#define ATTENTION_H

#include "NN/layers/base.h"
#include "NN/layers/linear.h"

typedef struct{
    BaseLayer base;

    int dim;
    int nHeads;
    int nKVHeads;
    int nRep;
    int headDim;

    Matrix xq;

    Matrix xk;
    Matrix xkInterleaved;

    Matrix xv;
    Matrix xvInterleaved;

    LinearLayer *wq;
    LinearLayer *wk;
    LinearLayer *wv;
    LinearLayer *wo;

} AttentionLayer;

void initAttention(AttentionLayer *al, int dim, int nHeads, int nKVHeads, int nRep, int headDim,
    LinearLayer *wq, LinearLayer *wk, LinearLayer *wv, LinearLayer *wo
);
void attentionForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void attentionDestroy(BaseLayer *layer);

#endif