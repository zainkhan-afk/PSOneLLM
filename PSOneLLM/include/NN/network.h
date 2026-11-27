// NN/network.h

#ifndef NETWORK_H
#define NETWORK_H

#include "primitives/matrix.h"
#include "NN/layers/base.h"
#include "NN/layers/attention.h"
#include "NN/layers/feedForward.h"
#include "NN/layers/RMSNorm.h"
#include "NN/layers/transformer.h"
#include "NN/layers/embedding.h"

#define MAX_LAYERS 16

typedef struct{
    BaseLayer *layers[MAX_LAYERS];
    Matrix outs[MAX_LAYERS];
    int numLayers;
} Network;


void networkForward(Network *nn, Matrix *x, ForwardCtx *ctx);
void addLayer(Network *nn, BaseLayer *layer);
LinearLayer *createLinearLayer(int in, int out);
AttentionLayer *createAttentionLayer(int dim, int nHeads, int nKVHeads);
FeedForwardLayer *createFeedForwardLayer(int in, int hidden, int out);
RMSNormLayer *createRMSNormLayer(int dim, int eps);
TransformerLayer *createTransformerLayer(int dim, int nHeads, int nKVHeads, int ffHidden, int eps); 
EmbeddingLayer *createEmbeddingLayer(int vocabSize, int dim);
int greedySelection(ForwardCtx *ctx);

#endif