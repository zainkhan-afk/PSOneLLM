#include "NN/layers/RMSNorm.h"
#include <psxgte.h>

void initRMSNormLayer(RMSNormLayer *rl, int dim, int eps, Matrix *w){
    rl->dim = dim;
    rl->eps = eps;

    rl->w = *w;

    rl->base.forward = RMSNormForward;
    rl->base.destroy = RMSNormDestroy;
}
void RMSNormForward(BaseLayer *layer, const Matrix *x, Matrix *y, ForwardCtx *ctx){
    /*
    The same thing with tensors:
    ms      = (x * x).mean(dim=-1, keepdim=True)   # (T, 1)
    inv_rms = 1.0 / torch.sqrt(ms + 1e-5)          # (T, 1)
    y       = x * inv_rms * g                      # (T,64) * (T,1) * (64,) -> (T, 64)
    

    x: SeqLen x 64
    y: SeqLen x 64
    */
    RMSNormLayer *rl = (RMSNormLayer *) layer;
    for (int r = 0; r < ctx->seqLen; r++){
        long long sum = 0;
        for (int c = 0; c < x->cols; c++){
            int v = getMatrixValueAt(x, r, c);
            sum += (long long)v * v;
        }
        int ms  = (int)((sum >> 12) / x->cols);              // mean of squares
        int rms = SquareRoot12(ms + rl->eps);
        int inv = (int)(((long long)4096 << 12) / rms);      // 1.0 / rms

        for (int c = 0; c < x->cols; c++){
            long long v = ((long long)getMatrixValueAt(x, r, c) * inv) >> 12;
            v = (v * getMatrixValueAt(&rl->w, c, 0)) >> 12;
            setMatrixValueAt(y, r, c, (int)v);
        }
    }
}

void RMSNormDestroy(BaseLayer * layer){
    RMSNormLayer *rl = (RMSNormLayer *) layer;
    // free(rl->w.data);
    free(rl);
}