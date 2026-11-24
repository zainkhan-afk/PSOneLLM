#include "primitives/matrix.h"
#include <assert.h>

void matrixInit(Matrix *m, int rows, int cols, int *buffer){
    m->rows = rows;
    m->cols = cols;
    m->data = buffer;
}

int getMatrixValueAt(Matrix *m, int r, int c){
    return m->data[r * m->cols + c];
}

void setMatrixValueAt(Matrix *m, int r, int c, int v){
    m->data[r * m->cols + c] = v;
}


void matrixMatrixMultiply(Matrix *m1, Matrix *m2, Matrix *mOut){
    assert(m1->cols == m2->rows);
    assert(mOut->rows == m1->rows && mOut->cols == m2->cols);

    for (int i = 0; i < m1->rows; i++){
        for (int k = 0; k < m2->cols; k++){
            int sum = 0;
            for (int j = 0; j < m1->cols; j++){
                sum += getMatrixValueAt(m1, i, j)*getMatrixValueAt(m2, j, k);
            }
            mOut->data[k + i*mOut->cols] = sum;

        }
    }
}


void matrixMatrixMultiplyTranspose(Matrix *m1, Matrix *m2, Matrix *mOut){
    assert(m1->cols == m2->cols);
    assert(mOut->rows == m1->rows && mOut->cols == m2->rows);

    for (int i = 0; i < m1->rows; i++){
        for (int k = 0; k < m2->rows; k++){
            int sum = 0;
            for (int j = 0; j < m1->cols; j++){
                sum += getMatrixValueAt(m1, i, j)*getMatrixValueAt(m2, k, j);
            }
            mOut->data[k + i*mOut->cols] = sum;

        }
    }    
}


void matrixMatrixAddition(Matrix *m1, Matrix *m2, Matrix *mOut){
    assert(m1->cols == m2->cols && m1->rows == m2->rows);
    assert(mOut->rows == m1->rows && mOut->cols == m1->cols);

    for (int i = 0; i < mOut->rows; i++){
        for (int j = 0; j < mOut->cols; j++){
            setMatrixValueAt(mOut, i, j, getMatrixValueAt(m1, i, j) + getMatrixValueAt(m2, i, j));
        }
    }
}