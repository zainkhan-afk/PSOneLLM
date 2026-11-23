#include "matrix.h"


void matrixInit(Matrix *m, int rows, int cols, int *buffer){
    m->rows = rows;
    m->cols = cols;
    m->data = buffer;
}

int getMatrixValueAt(Matrix *m, int r, int c){
    return m->data[r * m->cols + c];
}

int setMatrixValueAt(Matrix *m, int r, int c, int v){
    m->data[r * m->cols + c] = v;
}