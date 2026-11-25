// NN/layers/attention.h

#ifndef ATTENTION_H
#define ATTENTION_H

#include "NN/layers/base.h"
#include "NN/layers/linear.h"

typedef struct{
    BaseLayer base;

    int nHeads;
    int nKVHeads;
    int nRep;
    int headDim;

    LinearLayer wq;
    LinearLayer wk;
    LinearLayer wv;
    LinearLayer wo;

} AttentionLayer;

void initAttention(AttentionLayer *al, int nHeads, int nKVHeads, int nRep, int headDim);
void attentionForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);

#endif