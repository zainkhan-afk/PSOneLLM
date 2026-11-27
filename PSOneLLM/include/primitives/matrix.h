// primitives/matrix.h
#ifndef MATRIX_H
#define MATRIX_H


#include <assert.h>
#include <stdlib.h>

typedef struct {
    int rows;
    int cols;
    int *data;

} Matrix;


void matrixInit(Matrix *m, int rows, int cols, int *buffer);
void matrixInitRandom(Matrix *m, int rows, int cols, int *buffer);
void matrixInitConstant(Matrix *m, int rows, int cols, int *buffer, int val);
int getMatrixValueAt(Matrix *m, int r, int c);
void setMatrixValueAt(Matrix *m, int r, int c, int v);
void matrixMatrixMultiply(Matrix *m1, Matrix *m2, Matrix *mOut);
void matrixMatrixMultiplyTranspose(Matrix *m1, Matrix *m2, Matrix *mOut);
void matrixMatrixAddition(Matrix *m1, Matrix *m2, Matrix *mOut);
void matrixMatrixElementWiseMultiply(Matrix *m1, Matrix *m2, Matrix *mOut);

#endif // MATRIX_H