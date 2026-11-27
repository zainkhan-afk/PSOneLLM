// NN/shallowTransformer.c

#include "NN/shallowTransformer.h"
#include "NN/config.h"

void buildShallowTransformer(ShallowTransformer *st){
    st->nn.numLayers = 0;
    st->el = createEmbeddingLayer(VOCAB_SIZE, MAX_DIM);
    TransformerLayer *tl = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS);
    RMSNormLayer *rmsL = createRMSNormLayer(MAX_DIM, NORM_EPS);
    addLayer(&st->nn, tl);
    addLayer(&st->nn, rmsL);
}

void forwardShallowTransformer(ShallowTransformer *st, Matrix* x, ForwardCtx *ctx){
    st->el->base.forward(st->el, x, &ctx->layerOutputBuffer, ctx);
    networkForward(&st->nn, &ctx->layerOutputBuffer, ctx);
    
    Matrix xLast;
    matrixInit(&xLast, 1, ctx->layerOutputBuffer.cols, &ctx->layerOutputBuffer.data[(ctx->seqLen - 1) * ctx->layerOutputBuffer.cols]);
    embeddingDecode(st->el, &xLast, &ctx->output, ctx);
}

void freeShallowTransformer(ShallowTransformer *st){
}