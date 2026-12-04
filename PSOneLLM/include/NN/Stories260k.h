// NN/Stories260k.h
#ifndef STORIES260K_H
#define STORIES260K_H

#include "NN/network.h"

typedef struct{
    Network nn;
    EmbeddingLayer *el;

} Stories260k;

void buildStories260k(Stories260k *st);
void forwardStories260k(Stories260k *st, int tokID, ForwardCtx *ctx);
void freeStories260k(Stories260k *st);
void buildForwardContext(ForwardCtx *ctx);

#endif //STORIES260K_H