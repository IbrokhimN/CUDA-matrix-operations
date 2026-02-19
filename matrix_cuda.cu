#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

#define EPS 1e-12
#define TILE 16

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                 \
            exit(EXIT_FAILURE);                                                  \
        }                                                                       \
    } while (0)

typedef struct { size_t rows, cols; double *data; } Matrix;

static Matrix *mat_create(size_t r, size_t c) {
    Matrix *m = (Matrix*)malloc(sizeof(Matrix));
    if (!m) return NULL;
    m->rows = r; m->cols = c;
    m->data = (double*)calloc(r * c, sizeof(double));
    if (!m->data) { free(m); return NULL; }
    return m;
}
static void mat_free(Matrix *m) { if (m) { free(m->data); free(m); } }
static Matrix *mat_clone(const Matrix *a) {
    Matrix *b = mat_create(a->rows, a->cols);
    if (b) memcpy(b->data, a->data, sizeof(double)*a->rows*a->cols);
    return b;
}
static inline double mget(const Matrix *m,size_t i,size_t j){return m->data[i*m->cols+j];}
static inline void   mset(Matrix *m,size_t i,size_t j,double v){m->data[i*m->cols+j]=v;}

static void mat_print(const Matrix *m) {
    if (!m) { printf("(null)\n"); return; }
    printf("Matrix %zux%zu:\n", m->rows, m->cols);
    for (size_t i = 0; i < m->rows; ++i) {
        for (size_t j = 0; j < m->cols; ++j)
            printf("%10.4g ", mget(m,i,j));
        printf("\n");
    }
}

// cuda kernels

__global__ void k_add_sub(const double *A, const double *B, double *C,
                           size_t n, int sub) {
    for (size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        C[i] = A[i] + (sub ? -B[i] : B[i]);
}

__global__ void k_matmul(const double *A, const double *B, double *C,
                          size_t M, size_t K, size_t N) {
    __shared__ double sA[TILE][TILE];
    __shared__ double sB[TILE][TILE];
    size_t row = blockIdx.y * TILE + threadIdx.y;
    size_t col = blockIdx.x * TILE + threadIdx.x;
    double acc = 0.0;
    size_t tiles = (K + TILE - 1) / TILE;
    for (size_t t = 0; t < tiles; ++t) {
        size_t ar = row,        ac = t*TILE + threadIdx.x;
        size_t br = t*TILE + threadIdx.y, bc = col;
        sA[threadIdx.y][threadIdx.x] = (ar < M && ac < K) ? A[ar*K + ac] : 0.0;
        sB[threadIdx.y][threadIdx.x] = (br < K && bc < N) ? B[br*N + bc] : 0.0;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row*N + col] = acc;
}

__global__ void k_transpose(const double *A, double *T, size_t rows, size_t cols) {
    __shared__ double tile[TILE][TILE+1];
    size_t r = blockIdx.y*TILE + threadIdx.y;
    size_t c = blockIdx.x*TILE + threadIdx.x;
    if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = A[r*cols + c];
    __syncthreads();
    r = blockIdx.x*TILE + threadIdx.y;
    c = blockIdx.y*TILE + threadIdx.x;
    if (r < cols && c < rows) T[r*rows + c] = tile[threadIdx.x][threadIdx.y];
}

// fills matrix with numbers in range (min, max)
__global__ void k_random(double *A, size_t n, double minv, double maxv,
                          unsigned long long seed) {
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned long long s = seed ^ (i * 6364136223846793005ULL + 1442695040888963407ULL);
        s ^= s >> 33; s *= 0xff51afd7ed558ccdULL;
        s ^= s >> 33; s *= 0xc4ceb9fe1a85ec53ULL;
        s ^= s >> 33;
        double r = (double)(s >> 11) / (double)(1ULL << 53);
        A[i] = minv + (maxv - minv) * r;
    }
}

// gpu ops

static Matrix *gpu_add_sub(const Matrix *a, const Matrix *b, int sub) {
    if (!a||!b||a->rows!=b->rows||a->cols!=b->cols) return NULL;
    size_t n = a->rows * a->cols;
    double *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, n*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dB, n*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dC, n*sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dA, a->data, n*sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, b->data, n*sizeof(double), cudaMemcpyHostToDevice));
    int thr = 256, blk = (int)((n+255)/256);
    if (blk > 65535) blk = 65535;
    k_add_sub<<<blk,thr>>>(dA,dB,dC,n,sub);
    CUDA_CHECK(cudaGetLastError());
    Matrix *c = mat_create(a->rows, a->cols);
    CUDA_CHECK(cudaMemcpy(c->data, dC, n*sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return c;
}

static Matrix *gpu_multiply(const Matrix *a, const Matrix *b) {
    if (!a||!b||a->cols!=b->rows) return NULL;
    size_t M=a->rows, K=a->cols, N=b->cols;
    double *dA,*dB,*dC;
    CUDA_CHECK(cudaMalloc(&dA, M*K*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dB, K*N*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dC, M*N*sizeof(double)));
    CUDA_CHECK(cudaMemset(dC, 0, M*N*sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dA,a->data,M*K*sizeof(double),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB,b->data,K*N*sizeof(double),cudaMemcpyHostToDevice));
    dim3 thr(TILE,TILE);
    dim3 blk((unsigned)((N+TILE-1)/TILE),(unsigned)((M+TILE-1)/TILE));
    k_matmul<<<blk,thr>>>(dA,dB,dC,M,K,N);
    CUDA_CHECK(cudaGetLastError());
    Matrix *c = mat_create(M,N);
    CUDA_CHECK(cudaMemcpy(c->data,dC,M*N*sizeof(double),cudaMemcpyDeviceToHost));
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return c;
}

static Matrix *gpu_transpose(const Matrix *a) {
    size_t R=a->rows, C=a->cols;
    double *dA,*dT;
    CUDA_CHECK(cudaMalloc(&dA,R*C*sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dT,R*C*sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dA,a->data,R*C*sizeof(double),cudaMemcpyHostToDevice));
    dim3 thr(TILE,TILE);
    dim3 blk((unsigned)((C+TILE-1)/TILE),(unsigned)((R+TILE-1)/TILE));
    k_transpose<<<blk,thr>>>(dA,dT,R,C);
    CUDA_CHECK(cudaGetLastError());
    Matrix *t = mat_create(C,R);
    CUDA_CHECK(cudaMemcpy(t->data,dT,R*C*sizeof(double),cudaMemcpyDeviceToHost));
    cudaFree(dA); cudaFree(dT);
    return t;
}

static void gpu_fill_random(Matrix *m, double minv, double maxv) {
    size_t n = m->rows * m->cols;
    double *dA;
    CUDA_CHECK(cudaMalloc(&dA, n*sizeof(double)));
    int thr=256, blk=(int)((n+255)/256);
    if (blk>65535) blk=65535;
    unsigned long long seed = (unsigned long long)time(NULL);
    k_random<<<blk,thr>>>(dA,n,minv,maxv,seed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(m->data,dA,n*sizeof(double),cudaMemcpyDeviceToHost));
    cudaFree(dA);
}

static double mat_determinant(const Matrix *a) {
    if (!a || a->rows!=a->cols) return 0.0;
    size_t n=a->rows;
    double *mat=(double*)malloc(n*n*sizeof(double));
    memcpy(mat,a->data,n*n*sizeof(double));
    double det=1.0; int sgn=1;
    for (size_t i=0;i<n;++i){
        size_t piv=i;
        for (size_t r=i;r<n;++r)
            if (fabs(mat[r*n+i])>fabs(mat[piv*n+i])) piv=r;
        if (fabs(mat[piv*n+i])<EPS){det=0.0;break;}
        if (piv!=i){
            for (size_t c=0;c<n;++c){double t=mat[i*n+c];mat[i*n+c]=mat[piv*n+c];mat[piv*n+c]=t;}
            sgn=-sgn;
        }
        double pivot=mat[i*n+i];
        det*=pivot;
        for (size_t r=i+1;r<n;++r){
            double f=mat[r*n+i]/pivot;
            for (size_t c=i;c<n;++c) mat[r*n+c]-=f*mat[i*n+c];
        }
    }
    free(mat);
    return det*(double)sgn;
}

static Matrix *mat_inverse(const Matrix *a) {
    if (!a||a->rows!=a->cols) return NULL;
    size_t n=a->rows;
    double *E=(double*)malloc(n*2*n*sizeof(double));
    for (size_t i=0;i<n;++i)
        for (size_t j=0;j<n;++j){
            E[i*(2*n)+j]=mget(a,i,j);
            E[i*(2*n)+(n+j)]=(i==j)?1.0:0.0;
        }
    for (size_t i=0;i<n;++i){
        size_t piv=i;
        for (size_t r=i;r<n;++r)
            if (fabs(E[r*(2*n)+i])>fabs(E[piv*(2*n)+i])) piv=r;
        if (fabs(E[piv*(2*n)+i])<EPS){free(E);return NULL;}
        if (piv!=i)
            for (size_t c=0;c<2*n;++c){double t=E[i*(2*n)+c];E[i*(2*n)+c]=E[piv*(2*n)+c];E[piv*(2*n)+c]=t;}
        double d=E[i*(2*n)+i];
        for (size_t c=0;c<2*n;++c) E[i*(2*n)+c]/=d;
        for (size_t r=0;r<n;++r){
            if (r==i) continue;
            double f=E[r*(2*n)+i];
            if (fabs(f)<EPS) continue;
            for (size_t c=0;c<2*n;++c) E[r*(2*n)+c]-=f*E[i*(2*n)+c];
        }
    }
    Matrix *inv=mat_create(n,n);
    for (size_t i=0;i<n;++i)
        for (size_t j=0;j<n;++j)
            inv->data[i*n+j]=E[i*(2*n)+(n+j)];
    free(E);
    return inv;
}

static Matrix *cpu_multiply(const Matrix *a, const Matrix *b) {
    if (!a||!b||a->cols!=b->rows) return NULL;
    size_t M=a->rows,K=a->cols,N=b->cols;
    Matrix *c=mat_create(M,N);
    for (size_t i=0;i<M;++i)
        for (size_t k=0;k<K;++k){
            double aik=mget(a,i,k);
            for (size_t j=0;j<N;++j)
                c->data[i*N+j]+=aik*b->data[k*N+j];
        }
    return c;
}

static int mat_save(const Matrix *m, const char *fn) {
    FILE *f=fopen(fn,"w"); if (!f) return 0;
    fprintf(f,"%zu %zu\n",m->rows,m->cols);
    for (size_t i=0;i<m->rows;++i){
        for (size_t j=0;j<m->cols;++j) fprintf(f,"%.12g ",mget(m,i,j));
        fprintf(f,"\n");
    }
    fclose(f); return 1;
}
// i use arch btw :3
static Matrix *mat_load(const char *fn) {
    FILE *f=fopen(fn,"r"); if (!f) return NULL;
    size_t r,c;
    if (fscanf(f,"%zu %zu",&r,&c)!=2){fclose(f);return NULL;}
    Matrix *m=mat_create(r,c);
    for (size_t i=0;i<r*c;++i)
        if (fscanf(f,"%lf",&m->data[i])!=1){mat_free(m);fclose(f);return NULL;}
    fclose(f); return m;
}

static void flush_in(void){int c;while((c=getchar())!='\n'&&c!=EOF){};}

static void mat_input(Matrix *m){
    printf("ввод матрицы %zux%zu:\n",m->rows,m->cols);
    for (size_t i=0;i<m->rows;++i)
        for (size_t j=0;j<m->cols;++j){
            double v;
            printf("A[%zu][%zu] = ",i,j);
            while(scanf("%lf",&v)!=1){flush_in();printf("Повторите: ");}
            mset(m,i,j,v);
        }
}

static size_t ask_size(const char *prompt){
    size_t v;
    printf("%s",prompt);
    while(scanf("%zu",&v)!=1){flush_in();printf("Неверно %s",prompt);}
    return v;
}
static double ask_double(const char *prompt){
    double v;
    printf("%s",prompt);
    while(scanf("%lf",&v)!=1){flush_in();printf("Неверно %s",prompt);}
    return v;
}

static Matrix *ask_create_manual(void){
    size_t r=ask_size("Строки: "), c=ask_size("Столбцы: ");
    Matrix *m=mat_create(r,c); if (!m) return NULL;
    mat_input(m); return m;
}
static Matrix *ask_create_random(void){
    size_t r=ask_size("Строки: "), c=ask_size("Столбцы: ");
    double mn=ask_double("min: "), mx=ask_double("max: ");
    if (mx<mn){double t=mn;mn=mx;mx=t;}
    Matrix *m=mat_create(r,c); if (!m) return NULL;
    gpu_fill_random(m,mn,mx);
    return m;
}
static Matrix *ask_load(void){
    char fn[512]; printf("Файл: "); scanf("%511s",fn);
    Matrix *m=mat_load(fn);
    if (!m) fprintf(stderr,"Не удалось загрузить '%s'\n",fn);
    return m;
}
static void ask_save(const Matrix *m){
    char fn[512]; printf("Файл: "); scanf("%511s",fn);
    if (mat_save(m,fn)) printf("Сохранено в '%s'\n",fn);
    else fprintf(stderr,"Ошибка записи '%s'\n",fn);
}
static Matrix *ask_second(void){
    puts("Вторая матрица: 1)ввод  2)случайная  3)файл");
    printf("Выбор: "); int ch; if(scanf("%d",&ch)!=1){flush_in();return NULL;}
    if (ch==1) return ask_create_manual();
    if (ch==2) return ask_create_random();
    if (ch==3) return ask_load();
    return NULL;
}

static void benchmark(void){
    size_t sz=ask_size("Размер квадратной матрицы для бенчмарка: ");
    Matrix *A=mat_create(sz,sz), *B=mat_create(sz,sz);
    gpu_fill_random(A,-1.0,1.0);
    gpu_fill_random(B,-1.0,1.0);

    { Matrix *t=gpu_multiply(A,B); mat_free(t); }
    cudaDeviceSynchronize();

    struct timespec t0,t1;
    clock_gettime(CLOCK_MONOTONIC,&t0);
    Matrix *Cg=gpu_multiply(A,B);
    cudaDeviceSynchronize();
    clock_gettime(CLOCK_MONOTONIC,&t1);
    double gpu_ms=((t1.tv_sec-t0.tv_sec)*1e3)+(t1.tv_nsec-t0.tv_nsec)*1e-6;

    clock_gettime(CLOCK_MONOTONIC,&t0);
    Matrix *Cc=cpu_multiply(A,B);
    clock_gettime(CLOCK_MONOTONIC,&t1);
    double cpu_ms=((t1.tv_sec-t0.tv_sec)*1e3)+(t1.tv_nsec-t0.tv_nsec)*1e-6;

    printf("Матрица %zux%zu  —  GPU: %.2f ms  |  CPU: %.2f ms  |  speedup: %.2fx\n",
           sz,sz,gpu_ms,cpu_ms,cpu_ms/gpu_ms);

    mat_free(A); mat_free(B); mat_free(Cg); mat_free(Cc);
}

static void print_menu(void){
    puts("1 Ввести матрицу вручную");
    puts("2 Случайная матрица на gpu");
    puts("3 Загрузить из файла");
    puts("4 Показать");
    puts("5 Сохранить");
    puts("6 Сложение на gpu");
    puts("7 Вычитание на gpu");
    puts("8 Умножение на gpu");
    puts("9 Транспонирование на gpu");
    puts("10 Детерминант");
    puts("11 Обратная матрица");
    puts("12 Освободить");
    puts("13 gpu vs cpu бенчмарк умножения");
    puts("0 Выход");
    printf("Выбор: ");
}

int main(void){
    {   // gpu info
        cudaDeviceProp p; cudaGetDeviceProperties(&p,0);
        printf("GPU: %s  (%d SMs, warpSize %d)\n",
               p.name, p.multiProcessorCount, p.warpSize);
    }

    Matrix *M=NULL;
    int run=1;
    while(run){
        print_menu();
        int opt; if(scanf("%d",&opt)!=1){flush_in();continue;}
        switch(opt){
        case 1: mat_free(M); M=ask_create_manual(); break;
        case 2: mat_free(M); M=ask_create_random(); break;
        case 3: mat_free(M); M=ask_load(); break;
        case 4: if(!M)puts("Нет матрицы"); else mat_print(M); break;
        case 5: if(!M)puts("Нет матрицы"); else ask_save(M); break;
        case 6:{
            if(!M){puts("Нет матрицы.");break;}
            Matrix *B=ask_second(); if(!B){puts("Отмена");break;}
            Matrix *C=gpu_add_sub(M,B,0);
            if(!C) puts("Ошибка: несовместимые размеры");
            else { puts("Результат (сложение):"); mat_print(C); mat_free(C); }
            mat_free(B); break;}
        case 7:{
            if(!M){puts("Нет матрицы.");break;}
            Matrix *B=ask_second(); if(!B){puts("Отмена");break;}
            Matrix *C=gpu_add_sub(M,B,1);
            if(!C) puts("Ошибка: несовместимые размеры");
            else { puts("Результат (вычитание):"); mat_print(C); mat_free(C); }
            mat_free(B); break;}
        case 8:{
            if(!M){puts("Нет матрицы.");break;}
            Matrix *B=ask_second(); if(!B){puts("Отмена");break;}
            Matrix *C=gpu_multiply(M,B);
            if(!C) puts("Ошибка: несовместимые размеры");
            else { puts("Результат(умножение, GPU):"); mat_print(C); mat_free(C); }
            mat_free(B); break;}
        case 9:{
            if(!M){puts("Нет матрицы");break;}
            Matrix *T=gpu_transpose(M);
            if(!T){puts("Ошибка памяти");break;}
            mat_free(M); M=T;
            printf("Транспонировано → %zux%zu\n",M->rows,M->cols); break;}
        case 10:
            if(!M){puts("Нет матрицы.");break;}
            if(M->rows!=M->cols){puts("Не квадратная");break;}
            printf("det = %.12g\n",mat_determinant(M)); break;
        case 11:{
            if(!M){puts("Нет матрицы.");break;}
            if(M->rows!=M->cols){puts("Не квадратная");break;}
            Matrix *inv=mat_inverse(M);
            if(!inv) puts("Матрица необратима");
            else { puts("Обратная матрица:"); mat_print(inv); mat_free(inv); }
            break;}
        case 12:
            if(M){mat_free(M);M=NULL;puts("Освобождено");}
            else puts("Нет матрицы."); break;
        case 13: benchmark(); break;
        case 0: run=0; break;
        default: puts("Неизвестный пункт.");
        }
    }
    mat_free(M);
    return 0;
}
