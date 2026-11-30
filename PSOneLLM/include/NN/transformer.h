// NN/transformer.h
#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include "NN/network.h"

typedef struct{
    Network nn;
    EmbeddingLayer *el;

} Transformer;

void buildTransformer(Transformer *st);
void forwardTransformer(Transformer *st, int tokID, ForwardCtx *ctx);
void freeTransformer(Transformer *st);
void buildForwardContext(ForwardCtx *ctx);

#endif //TRANSFORMER_H