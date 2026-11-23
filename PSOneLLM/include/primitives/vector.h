// vector.h

typedef struct {
    int rows;
    int *data;

} Vector;


void vectorInit(Vector *vec, int rows, int *buffer);
int getVectorValueAt(Vector *vec, int i);
int setVectorValueAt(Vector *vec, int i, int v);