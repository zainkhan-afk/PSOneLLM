#include "vector.h"


void vectorInit(Vector *vec, int rows, int *buffer){
    vec->rows = rows;
    vec->data = buffer;
}

int getVectorValueAt(Vector *vec, int i){
    return vec->data[i];
}

int setVectorValueAt(Vector *vec, int i, int v){
    vec->data[i] = v;
}