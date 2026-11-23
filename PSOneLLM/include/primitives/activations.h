// activations.h
#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H
#include "vector.h"

void Sigmoid(const Vector *x, Vector *y);
void ReLU(const Vector *x, Vector *y);
void SiLU(const Vector *x, Vector *y);
void Softmax(const Vector *x, Vector *y);

#endif // ACTIVATIONS_H