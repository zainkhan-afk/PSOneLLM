// NN/layers/attention.c

#include "NN/layers/attention.h"
#include "primitives/mathFunctions.h"
#include "NN/config.h"
#include "primitives/tables.h"

void initAttention(AttentionLayer *al, int dim, int nHeads, int nKVHeads, int nRep, int headDim
, LinearLayer *wq, LinearLayer *wk, LinearLayer *wv, LinearLayer *wo,
Matrix *xq, Matrix *xk, Matrix *xv
){
    al->dim = dim;
    al->nHeads = nHeads;
    al->nKVHeads = nKVHeads;
    al->nRep = nRep;
    al->headDim = headDim;

    al->wq = wq;
    al->wk = wk;
    al->wv = wv;
    al->wo = wo;

    al->xq = *xq;
    al->xk = *xk;
    al->xv = *xv;


    al->base.forward = attentionForward;
    al->base.destroy = attentionDestroy;
}
void attentionForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    AttentionLayer *al = (AttentionLayer *)layer;

    al->xq.rows = ctx->seqLen;
    al->xk.rows = ctx->seqLen;
    al->xv.rows = ctx->seqLen;


    al->wq->base.forward(&al->wq->base, x, &al->xq, ctx); // [T x 64]
    al->wq->base.forward(&al->wk->base, x, &al->xk, ctx); // [T x 32]
    al->wq->base.forward(&al->wv->base, x, &al->xv, ctx); // [T x 32]

    // matrixMatrixMultiplyTranspose(x, &al->wq->w, &al->xq); // [T x 64]
    // matrixMatrixMultiplyTranspose(x, &al->wk->w, &al->xk); // [T x 32]
    // matrixMatrixMultiplyTranspose(x, &al->wv->w, &al->xv); // [T x 32]

    // Apply Rotary Embeddings here
    applyRoPE(&al->xq, ctx, al->headDim);
    applyRoPE(&al->xk, ctx, al->headDim);

    // Attention calculation
    for (int h = 0; h < al->nHeads; h++){
        int g = h / al->nRep;
        int qc = h * al->headDim;
        int kc = g * al->headDim;
        
        for (int r = 0; r < ctx->seqLen; r++){
            // Calculating Scors
            int maxVal = -2147483647;
            for (int c = 0; c <= r; c++){
                long long dotProd = 0;
                for (int d = 0; d < al->headDim; d++){    
                    dotProd += (long long) getMatrixValueAt(&al->xq, r, qc + d) * getMatrixValueAt(&al->xk, c, kc + d);
                }
                int s = (int) (dotProd * INV_SQRT8 >> (2 * 12));
                setMatrixValueAt(&ctx->scores, c, 0, s);
                if (s > maxVal) maxVal = s;
            }

            // Softmax Calulation
            long long sum = 0;
            for (int c = 0; c <= r; c++){
                int v = getMatrixValueAt(&ctx->scores, c, 0) - maxVal;
                int e = fixedExp(v);
                setMatrixValueAt(&ctx->scores, c, 0, e);
                sum += e;
            }

            for (int c = 0; c <= r; c++){
                int e = getMatrixValueAt(&ctx->scores, c, 0);
                setMatrixValueAt(&ctx->scores, c, 0, (int)(((long long)e << 12) / sum));
            }

            // Calulcate the output
            for (int d = 0; d < al->headDim; d++){    
                long long acc = 0;  
                for (int c = 0; c <= r; c++){
                    acc += (long long)getMatrixValueAt(&ctx->scores, c, 0) * getMatrixValueAt(&al->xv, c, kc + d);
                }
                setMatrixValueAt(y, r, qc + d, (int)(acc >> 12));
            }
        }
    }
    
    assert(y->cols == al->nHeads * al->headDim && y->cols <= al->dim);
    for (int r = 0; r < ctx->seqLen; r++){
        int tmp[al->dim];                                    // one row: 64 ints = 256 bytes
        for (int c = 0; c < y->cols; c++) tmp[c] = getMatrixValueAt(y, r, c);

        Matrix rowIn, rowOut;
        matrixInit(&rowIn,  1, y->cols, tmp);
        matrixInit(&rowOut, 1, al->wo->w.rows, &y->data[r * y->cols]);   // view of row r of y
        matrixMatrixMultiplyTranspose(&rowIn, &al->wo->w, &rowOut);
    }
}

void attentionDestroy(BaseLayer *layer){
    AttentionLayer *a = (AttentionLayer *)layer;
    a->wq->base.destroy(&a->wq->base);
    a->wk->base.destroy(&a->wk->base);
    a->wv->base.destroy(&a->wv->base);
    a->wo->base.destroy(&a->wo->base);
    // free scratch buffers / KV cache
    free(a);
}


void applyRoPE(Matrix *x, ForwardCtx *ctx, int headDim){
   for (int r = 0; r<ctx->seqLen; r++){
    for (int c = 0; c<x->cols-1; c+=2){
        int i = (c % headDim) / 2;
        int cTheta = getMatrixValueAt(&ctx->freqsCos, r, i);
        int sTheta = getMatrixValueAt(&ctx->freqsSin, r, i);
        
        int v1 = getMatrixValueAt(x, r, c);
        int v2 = getMatrixValueAt(x, r, c+1);

        setMatrixValueAt(x, r, c,   (int)(((long long)v1*cTheta - (long long)v2*sTheta) >> 12));
        setMatrixValueAt(x, r, c+1, (int)(((long long)v1*sTheta + (long long)v2*cTheta) >> 12));
    }
   }
}
