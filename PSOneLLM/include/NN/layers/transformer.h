// NN/layers/transformer.h

#ifndef TRANSFORMER_LAYER_H
#define TRANSFORMER_LAYER_H

#include "NN/layers/base.h"
#include "NN/layers/attention.h"
#include "NN/layers/linear.h"
#include "NN/layers/RMSNorm.h"



typedef struct{
    BaseLayer base;

    AttentionLayer *att;
    RMSNormLayer *attNorm;
    RMSNormLayer *ffNorm;


} TransformerLayer;

void initTransformer(TransformerLayer *tl);
void transformerForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx);
void transformerDestroy(BaseLayer *layer);


#endif //TRANSFORMER_LAYER_H