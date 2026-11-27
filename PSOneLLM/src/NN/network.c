#include "NN/network.h"
#include "NN/config.h"


void addLayer(Network *nn, BaseLayer *layer){
    assert(nn->numLayers < MAX_LAYERS);
    nn->layers[nn->numLayers] = layer;
    nn->numLayers++;
}

void networkForward(Network *nn, Matrix *x, ForwardCtx *ctx){
    const Matrix *in = x;
    for (int i = 0; i < nn->numLayers; i++){
        nn->layers[i]->forward(nn->layers[i], in, &ctx->layerOutputBuffer, ctx);
        in = &ctx->layerOutputBuffer;
    }
}


LinearLayer *createLinearLayer(int in, int out){
    LinearLayer *ll  = malloc(sizeof(LinearLayer));
    int *wBuff = malloc(in * out * sizeof(int));
    assert(ll && wBuff);

    Matrix w;
    matrixInitRandom(&w, out, in, wBuff);
    initLinearLayer(ll, &w);

    return ll;
}

AttentionLayer *createAttentionLayer(int dim, int nHeads, int nKVHeads){
    AttentionLayer *al = malloc(sizeof(AttentionLayer));
    assert(al);

    int nRep = nHeads / nKVHeads;
    int headDim = dim / nHeads;

    LinearLayer *wq = createLinearLayer(dim, nHeads * headDim);
    LinearLayer *wk = createLinearLayer(dim, nKVHeads * headDim);
    LinearLayer *wv = createLinearLayer(dim, nKVHeads * headDim);
    LinearLayer *wo = createLinearLayer(nHeads * headDim, dim);


    Matrix xq, xk, xv;
    int *qBuff = malloc(MAX_SEQ_LEN * dim * sizeof(int));
    int *kBuff = malloc(MAX_SEQ_LEN * nKVHeads * headDim * sizeof(int));
    int *vBuff = malloc(MAX_SEQ_LEN * nKVHeads * headDim * sizeof(int));

    matrixInit(&xq, MAX_SEQ_LEN, dim, qBuff);
    matrixInit(&xk, MAX_SEQ_LEN, nKVHeads * headDim, kBuff);
    matrixInit(&xv, MAX_SEQ_LEN, nKVHeads * headDim, vBuff);



    initAttention(al, dim, nHeads, nKVHeads, nRep, headDim, wq, wk, wv, wo, &xq, &xk, &xv);

    return al;
}


FeedForwardLayer *createFeedForwardLayer(int in, int hidden, int out){
    FeedForwardLayer *ff = malloc(sizeof(FeedForwardLayer));

    initFeedForward(ff, createLinearLayer(in, hidden),
                        createLinearLayer(hidden, out), 
                        createLinearLayer(in, hidden));

    return ff;
}


RMSNormLayer *createRMSNormLayer(int dim, int eps){
    RMSNormLayer *rmsl = malloc(sizeof(RMSNormLayer));

    int *wBuff = malloc(dim * sizeof(int));
    Matrix w;
    matrixInitRandom(&w, dim, 1, wBuff);
    initRMSNormLayer(rmsl, dim, eps, &w);

    return rmsl;
}

TransformerLayer *createTransformerLayer(int dim, int nHeads, int nKVHeads, int ffHidden, int eps){
    TransformerLayer *tl = malloc(sizeof(TransformerLayer));
    initTransformer(tl, createAttentionLayer(dim, nHeads, nKVHeads), 
                        createRMSNormLayer(dim, eps), 
                        createFeedForwardLayer(dim, ffHidden, dim), 
                        createRMSNormLayer(dim, eps));

    return tl;
}


EmbeddingLayer *createEmbeddingLayer(int vocabSize, int dim){
    EmbeddingLayer *el = malloc(sizeof(EmbeddingLayer));
    int *wBuff = malloc(vocabSize * dim * sizeof(int));
    Matrix w;
    // matrixInit(&w, vocabSize, dim, wBuff);
    matrixInitRandom(&w, vocabSize, dim, wBuff);
    initEmbeddingLayer(el, &w);
    return el;
}

int greedySelection(ForwardCtx *ctx){
    int best = 0;
    for (int i = 1; i < VOCAB_SIZE; i++)
        if (ctx->output.data[i] > ctx->output.data[best]) best = i;
    return best;
}