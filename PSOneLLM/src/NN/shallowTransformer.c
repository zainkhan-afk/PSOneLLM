// NN/shallowTransformer.c

#include "NN/shallowTransformer.h"
#include "NN/config.h"
#include "primitives/tables.h"

void buildShallowTransformer(ShallowTransformer *st){
    st->nn.numLayers = 0;
    st->el = createEmbeddingLayer(VOCAB_SIZE, MAX_DIM);
    TransformerLayer *tl = createTransformerLayer(MAX_DIM, N_HEADS, N_KV_HEADS, FF_HIDDEN_SIZE, NORM_EPS);
    RMSNormLayer *rmsL = createRMSNormLayer(MAX_DIM, NORM_EPS);
    addLayer(&st->nn, tl);
    addLayer(&st->nn, rmsL);
}

void forwardShallowTransformer(ShallowTransformer *st, Matrix* x, ForwardCtx *ctx){
    assert(ctx->seqLen > 0 && ctx->seqLen <= MAX_SEQ_LEN);
    
    ctx->layerOutputBuffer.rows = ctx->seqLen;
    ctx->transformerBuffer.rows = ctx->seqLen;
    ctx->ffBuffer1.rows         = ctx->seqLen;
    ctx->ffBuffer2.rows         = ctx->seqLen;

    st->el->base.forward(st->el, x, &ctx->layerOutputBuffer, ctx);
    networkForward(&st->nn, &ctx->layerOutputBuffer, ctx);
    
    Matrix xLast;
    matrixInit(&xLast, 1, ctx->layerOutputBuffer.cols, &ctx->layerOutputBuffer.data[(ctx->seqLen - 1) * ctx->layerOutputBuffer.cols]);
    embeddingDecode(st->el, &xLast, &ctx->output, ctx);
}

void freeShallowTransformer(ShallowTransformer *st){
}


void buildForwardContext(ForwardCtx *ctx){
    matrixInit(&ctx->freqsCos, MAX_SEQ_LEN, HEAD_DIM / 2, &freqsCosTable[0][0]);
    matrixInit(&ctx->freqsSin, MAX_SEQ_LEN, HEAD_DIM / 2, &freqsSinTable[0][0]);
    
    int *scoresBuff = malloc(MAX_SEQ_LEN * sizeof(int));
    matrixInit(&ctx->scores, MAX_SEQ_LEN, 1, scoresBuff);

    int *ffBuffer1Data  = malloc(MAX_SEQ_LEN * FF_HIDDEN_SIZE * sizeof(int));
    int *ffBuffer2Data  = malloc(MAX_SEQ_LEN * FF_HIDDEN_SIZE * sizeof(int));
    matrixInit(&ctx->ffBuffer1, MAX_SEQ_LEN, FF_HIDDEN_SIZE, ffBuffer1Data);
    matrixInit(&ctx->ffBuffer2, MAX_SEQ_LEN, FF_HIDDEN_SIZE, ffBuffer2Data);


    int *transformerBufferData = malloc(MAX_SEQ_LEN * MAX_DIM * sizeof(int));
    matrixInit(&ctx->transformerBuffer, MAX_SEQ_LEN, MAX_DIM, transformerBufferData);

    int *outputData = malloc(MAX_SEQ_LEN * sizeof(int));
    matrixInit(&ctx->output, 1, MAX_SEQ_LEN, outputData);

    int *layerOutputBufferData = malloc(MAX_SEQ_LEN * MAX_DIM * sizeof(int));
    matrixInit(&ctx->layerOutputBuffer, MAX_SEQ_LEN, MAX_DIM, layerOutputBufferData);



    // Matrix scores; // [512 x 1]

    // Matrix ffBuffer1; // [512 x 172]
    // Matrix ffBuffer2; // [512 x 172]

    // Matrix transformerBuffer; // [512 x 64]

    // Matrix output; // [1 x 512]
    // Matrix layerOutputBuffer; // [512 x 64]
}