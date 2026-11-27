// NN/layers/embedding.h

#ifndef EMBEDDING_LAYER_H
#define EMBEDDING_LAYER_H

#include "NN/layers/base.h"
#include "primitives/matrix.h"

typedef struct {
    BaseLayer base;
    Matrix emb;

} EmbeddingLayer;


void initEmbeddingLayer(EmbeddingLayer *el, Matrix *w);
void embeddingForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void embeddingDecode(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void embeddingDestroy(BaseLayer * layer);


#endif // EMBEDDING_LAYER_H