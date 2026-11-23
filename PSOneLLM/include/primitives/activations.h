// activations.h
#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H
#include "matrix.h"

void Sigmoid(const Matrix *x, Matrix *y);
void ReLU(const Matrix *x, Matrix *y);
void SiLU(const Matrix *x, Matrix *y);
void Softmax(const Matrix *x, Matrix *y);

#endif // ACTIVATIONS_H