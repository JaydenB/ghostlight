#pragma once
struct cufftComplex { float x, y; };
typedef float cufftReal; typedef int cufftHandle;
enum cufftType { CUFFT_C2C, CUFFT_R2C, CUFFT_C2R };
enum { CUFFT_SUCCESS = 0, CUFFT_FORWARD = -1, CUFFT_INVERSE = 1 };
int cufftPlan2d(cufftHandle*, int, int, cufftType); int cufftDestroy(cufftHandle);
int cufftExecC2C(cufftHandle, cufftComplex*, cufftComplex*, int); int cufftExecR2C(cufftHandle, cufftReal*, cufftComplex*);
int cufftExecC2R(cufftHandle, cufftComplex*, cufftReal*);
