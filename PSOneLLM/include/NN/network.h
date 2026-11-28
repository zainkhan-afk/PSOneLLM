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

typedef struct 
{
    int *attWQ;   
    int *attWK;   
    int *attWV;   
    int *attWO;
    
    int *attRMSNorm;

    int *ffW1;
    int *ffW2;
    int *ffW3;

    int *ffRMSNorm;
} TransformerWeights;


void networkForward(Network *nn, Matrix *x, ForwardCtx *ctx);
void addLayer(Network *nn, BaseLayer *layer);
LinearLayer *createLinearLayer(int in, int out, int *weights);
AttentionLayer *createAttentionLayer(int dim, int nHeads, int nKVHeads, int *weightsQ, int *weightsK, int *weightsV, int *weightsO);
FeedForwardLayer *createFeedForwardLayer(int in, int hidden, int out, int *weights1, int *weights2, int *weights3);
RMSNormLayer *createRMSNormLayer(int dim, int eps, int *weights);
TransformerLayer *createTransformerLayer(int dim, int nHeads, int nKVHeads, int ffHidden, int eps, const TransformerWeights *tWeights); 
EmbeddingLayer *createEmbeddingLayer(int vocabSize, int dim, int *weights);
int greedySelection(ForwardCtx *ctx);

#endif