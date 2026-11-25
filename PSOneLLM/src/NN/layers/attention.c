// NN/layers/attention.c

#include "NN/layers/attention.h"

void initAttention(AttentionLayer *al, int nHeads, int nKVHeads, int nRep, int headDim){
    al->nHeads = nHeads;
    al->nKVHeads = nKVHeads;
    al->nRep = nRep;
    al->headDim = headDim;

    al->base.forward = attentionForward;
}
void attentionForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    
}