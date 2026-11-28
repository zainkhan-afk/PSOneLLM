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


LinearLayer *createLinearLayer(int in, int out, int *weights){
    assert(weights);
    LinearLayer *ll  = malloc(sizeof(LinearLayer));
    assert(ll);

    Matrix w;
    matrixInit(&w, out, in, weights);

    initLinearLayer(ll, &w);

    return ll;
}

AttentionLayer *createAttentionLayer(int dim, int nHeads, int nKVHeads, int *weightsQ, int *weightsK, int *weightsV, int *weightsO){
    assert(weightsQ && weightsK && weightsV && weightsO);
    AttentionLayer *al = malloc(sizeof(AttentionLayer));
    assert(al);

    int nRep = nHeads / nKVHeads;
    int headDim = dim / nHeads;

    LinearLayer *wq = createLinearLayer(dim, nHeads * headDim, weightsQ);
    LinearLayer *wk = createLinearLayer(dim, nKVHeads * headDim, weightsK);
    LinearLayer *wv = createLinearLayer(dim, nKVHeads * headDim, weightsV);
    LinearLayer *wo = createLinearLayer(nHeads * headDim, dim, weightsO);


    Matrix xq, xk, xv;
    int *qBuff = malloc(MAX_SEQ_LEN * dim * sizeof(int));
    int *kBuff = malloc(MAX_SEQ_LEN * nKVHeads * headDim * sizeof(int));
    int *vBuff = malloc(MAX_SEQ_LEN * nKVHeads * headDim * sizeof(int));

    assert(qBuff && kBuff && vBuff);

    matrixInit(&xq, MAX_SEQ_LEN, dim, qBuff);
    matrixInit(&xk, MAX_SEQ_LEN, nKVHeads * headDim, kBuff);
    matrixInit(&xv, MAX_SEQ_LEN, nKVHeads * headDim, vBuff);



    initAttention(al, dim, nHeads, nKVHeads, nRep, headDim, wq, wk, wv, wo, &xq, &xk, &xv);

    return al;
}


FeedForwardLayer *createFeedForwardLayer(int in, int hidden, int out, int *weights1, int *weights2, int *weights3){
    assert(weights1 && weights2 && weights3);
    FeedForwardLayer *ff = malloc(sizeof(FeedForwardLayer));
    assert(ff);

    initFeedForward(ff, createLinearLayer(in, hidden, weights1),
                        createLinearLayer(hidden, out, weights2), 
                        createLinearLayer(in, hidden, weights3));

    return ff;
}


RMSNormLayer *createRMSNormLayer(int dim, int eps, int *weights){
    assert(weights);
    RMSNormLayer *rmsl = malloc(sizeof(RMSNormLayer));
    assert(rmsl);

    Matrix w;
    matrixInit(&w, dim, 1, weights);
    initRMSNormLayer(rmsl, dim, eps, &w);

    return rmsl;
}

TransformerLayer *createTransformerLayer(int dim, int nHeads, int nKVHeads, int ffHidden, int eps, const TransformerWeights *tWeights){
    TransformerLayer *tl = malloc(sizeof(TransformerLayer));
    assert(tl);
    initTransformer(tl, createAttentionLayer(dim, nHeads, nKVHeads, 
                                                tWeights->attWQ, tWeights->attWK, 
                                                tWeights->attWV, tWeights->attWO), 
                        createRMSNormLayer(dim, eps, tWeights->attRMSNorm), 
                        createFeedForwardLayer(dim, ffHidden, dim, tWeights->ffW1, 
                                                tWeights->ffW2, tWeights->ffW3), 
                        createRMSNormLayer(dim, eps, tWeights->ffRMSNorm));

    return tl;
}


EmbeddingLayer *createEmbeddingLayer(int vocabSize, int dim, int *weights){
    assert(weights);
    EmbeddingLayer *el = malloc(sizeof(EmbeddingLayer));
    assert(el);
    Matrix w;
    matrixInit(&w, vocabSize, dim, weights);
    initEmbeddingLayer(el, &w);
    return el;
}

int greedySelection(ForwardCtx *ctx){
    int best = 0;
    for (int i = 1; i < VOCAB_SIZE; i++)
        if (ctx->output.data[i] > ctx->output.data[best]) best = i;
    return best;
}