#include <psxgte.h>
#include <assert.h>

#include "primitives/activations.h"

void Sigmoid(const Matrix *x, Matrix *y){
}

void ReLU(const Matrix *x, Matrix *y){
    assert(x->cols == y->cols && x->rows == y->rows && x->cols == 1);
    for (int i = 0; i<x->rows; i++){
        if (x->data[i] <= 0){y->data[i] = 0;}
        else{y->data[i] = x->data[i];}
    }
}

void SiLU(const Matrix *x, Matrix *y){
}

void Softmax(const Matrix *x, Matrix *y){
}