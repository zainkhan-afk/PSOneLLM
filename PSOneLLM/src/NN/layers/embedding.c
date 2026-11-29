#include "NN/layers/embedding.h"


void initEmbeddingLayer(EmbeddingLayer *el, Matrix *w){
    el->emb = *w;

    // el->base.forward = embeddingForward;
    el->base.destroy = embeddingDestroy;
}

void embeddingForward(BaseLayer *layer, int tokID, Matrix *y, ForwardCtx *ctx){
    /*
    Embedding size : 512 x 64
    x : int
    y size: 1 x 64
    */
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    assert(y->cols == el->emb.cols);
    
    assert(tokID >= 0 && tokID < el->emb.rows);
    for (int yC = 0; yC < el->emb.cols; yC++){
        int v = getMatrixValueAt(&el->emb, tokID, yC);
        setMatrixValueAt(y, 0, yC, v);
    }
}


void embeddingDecode(BaseLayer *layer, Matrix *x, Matrix *y, ForwardCtx *ctx){
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    matrixMatrixMultiplyTranspose(x, &el->emb, y);
}

void embeddingDestroy(BaseLayer * layer){
    EmbeddingLayer *el = (EmbeddingLayer *) layer;
    // free(el->emb.data);
    free(el);
}