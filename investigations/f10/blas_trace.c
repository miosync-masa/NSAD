/* Diagnostic Linux/NumPy ILP64 OpenBLAS interposer; never linked into product.
   gcc -shared -fPIC blas_trace.c -o /tmp/blas_trace.so -ldl
   Set TRACE_BLAS_LIBRARY to NumPy's libscipy_openblas64_*.so and LD_PRELOAD.
*/
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef int64_t I;
static void *symbol(const char *name) {
    void *h=dlopen(getenv("TRACE_BLAS_LIBRARY"), RTLD_LAZY|RTLD_LOCAL);
    void *p=h?dlsym(h,name):NULL;
    if (!p) {fprintf(stderr,"Cannot resolve %s\n",name);abort();}
    return p;
}
void scipy_cblas_dgemm64_(int order,int ta,int tb,I m,I n,I k,double a,const double*A,I lda,const double*B,I ldb,double b,double*C,I ldc){
    fprintf(stderr,"DGEMM M=%ld N=%ld K=%ld\n",m,n,k);
    typedef void(*F)(int,int,int,I,I,I,double,const double*,I,const double*,I,double,double*,I);
    ((F)symbol("scipy_cblas_dgemm64_"))(order,ta,tb,m,n,k,a,A,lda,B,ldb,b,C,ldc);
}
void scipy_cblas_dgemv64_(int order,int trans,I m,I n,double a,const double*A,I lda,const double*x,I ix,double b,double*y,I iy){
    fprintf(stderr,"DGEMV M=%ld N=%ld trans=%d\n",m,n,trans);
    typedef void(*F)(int,int,I,I,double,const double*,I,const double*,I,double,double*,I);
    ((F)symbol("scipy_cblas_dgemv64_"))(order,trans,m,n,a,A,lda,x,ix,b,y,iy);
}
double scipy_cblas_ddot64_(I n,const double*x,I ix,const double*y,I iy){
    fprintf(stderr,"DDOT N=%ld\n",n);
    typedef double(*F)(I,const double*,I,const double*,I);
    return ((F)symbol("scipy_cblas_ddot64_"))(n,x,ix,y,iy);
}
