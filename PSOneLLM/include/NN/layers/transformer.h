// NN/layers/transformer.h

#ifndef TRANSFORMER_LAYER_H
#define TRANSFORMER_LAYER_H

#include "NN/layers/base.h"
#include "NN/layers/attention.h"
#include "NN/layers/linear.h"
#include "NN/layers/RMSNorm.h"
#include "NN/layers/feedForward.h"



typedef struct{
    BaseLayer base;

    AttentionLayer *at;
    RMSNormLayer *atNorm;
    RMSNormLayer *ffNorm;
    FeedForwardLayer *ff;


} TransformerLayer;

void initTransformer(TransformerLayer *tl, AttentionLayer *at, RMSNormLayer *atNorm, FeedForwardLayer *ff, RMSNormLayer *ffNorm);
void transformerForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void transformerDestroy(BaseLayer *layer);


#endif //TRANSFORMER_LAYER_H