// activation.h
#ifndef ACTIVATION_H
#define ACTIVATION_H
#include "vector.h"

void Sigmoid(const Vector *x, Vector *y);
void ReLU(const Vector *x, Vector *y);
void SiLU(const Vector *x, Vector *y);

#endif // ACTIVATION_H