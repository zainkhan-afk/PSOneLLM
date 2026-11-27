// NN/shallowTransformer.h
#ifndef SHALLOW_TRANSFORMER_H
#define SHALLOW_TRANSFORMER_H

#include "NN/network.h"

typedef struct{
    Network nn;
    EmbeddingLayer *el;

} ShallowTransformer;

void buildShallowTransformer(ShallowTransformer *st);
void forwardShallowTransformer(ShallowTransformer *st, Matrix* x, ForwardCtx *ctx);
void freeShallowTransformer(ShallowTransformer *st);
void buildForwardContext(ForwardCtx *ctx);

#endif //SHALLOW_TRANSFORMER_H