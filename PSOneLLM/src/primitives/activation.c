#include <psxgte.h>
#include <assert.h>

#include "primitives/activations.h"
#include "primitives/mathFunctions.h"

void Sigmoid(const Matrix *x, Matrix *y){
}

void ReLU(const Matrix *x, Matrix *y){
    assert(x->cols == y->cols && x->rows == y->rows && x->cols == 1);
    for (int i = 0; i<x->rows; i++){
        if (x->data[i] <= 0){y->data[i] = 0;}
        else{y->data[i] = x->data[i];}
    }
}

static int fixedSiLU(int v){
    if (v >= 0){
        int e = fixedExp(-v);                          // e^-x, between 0 and 1.0
        int s = (4096 << 12) / (4096 + e);             // sigmoid(x) = 1 / (1 + e^-x)
        return (int)(((long long)v * s) >> 12);        // x * sigmoid(x)
    }
    int e = fixedExp(v);                               // e^x, between 0 and 1.0
    return (v * e) / (4096 + e);                       // x * e^x / (1 + e^x), in one step
}

void SiLU(const Matrix *x, Matrix *y){
    assert(x->rows == y->rows && x->cols == y->cols);
    for (int i = 0; i < x->rows * x->cols; i++){
        y->data[i] = fixedSiLU(x->data[i]);
    }
}

void Softmax(const Matrix *x, Matrix *y){
}