#include "primitives/matrix.h"
#include "NN/config.h"

void matrixInit(Matrix *m, int rows, int cols, int *buffer){
    m->rows = rows;
    m->cols = cols;
    m->data = buffer;
}

void matrixInitRandom(Matrix *m, int rows, int cols, int *buffer){
    matrixInit(m, rows, cols, buffer);
    for (int r = 0; r < rows; r++){
        for (int c = 0; c < cols; c++){
            int v = -4096 + rand() % (4096 - (-4096) + 1);
            setMatrixValueAt(m, r, c, v);
        }
    }
}

void matrixInitConstant(Matrix *m, int rows, int cols, int *buffer, int val){
    matrixInit(m, rows, cols, buffer);
    for (int r = 0; r < rows; r++){
        for (int c = 0; c < cols; c++){
            setMatrixValueAt(m, r, c, val);
        }
    }   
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
            long long sum = 0;
            for (int j = 0; j < m1->cols; j++){
                // using longs to count for overflow
                sum += (long long)getMatrixValueAt(m1, i, j)*getMatrixValueAt(m2, j, k);
            }
            mOut->data[k + i*mOut->cols] = (int) (sum >> 12);

        }
    }
}


void matrixMatrixMultiplyTranspose(Matrix *m1, Matrix *m2, Matrix *mOut){
    assert(m1->cols == m2->cols);
    assert(mOut->rows == m1->rows && mOut->cols == m2->rows);

    for (int i = 0; i < m1->rows; i++){
        for (int k = 0; k < m2->rows; k++){
            long long sum = 0;
            for (int j = 0; j < m1->cols; j++){
                sum += (long long)getMatrixValueAt(m1, i, j)*getMatrixValueAt(m2, k, j);
            }
            mOut->data[k + i*mOut->cols] = (int) (sum >> 12);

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


void matrixMatrixElementWiseMultiply(Matrix *m1, Matrix *m2, Matrix *mOut){
    assert(m1->cols == m2->cols && m1->rows == m2->rows);
    assert(mOut->rows == m1->rows && mOut->cols == m1->cols);

    for (int i = 0; i < mOut->rows; i++){
        for (int j = 0; j < mOut->cols; j++){
            long long v = (long long) getMatrixValueAt(m1, i, j) * getMatrixValueAt(m2, i, j);
            setMatrixValueAt(mOut, i, j, (int) (v >> FRAC_BITS));
        }
    }
}