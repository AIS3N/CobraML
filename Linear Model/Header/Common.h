#ifndef __COMMON_H_INCLUDED__
#define __COMMON_H_INCLUDED__

#include <random>
#include <iostream>
#include <Eigen/Dense>

#if _WIN32
#define SUPEREXPORT __declspec(dllexport)
#else
#define SUPEREXPORT 
#endif

SUPEREXPORT double RandomFloat(double, double);
SUPEREXPORT double* create_linear_model(int);
SUPEREXPORT double* add_bias_r(double*, int, int);
SUPEREXPORT double** add_bias_c(double** X, int inputcnt, int samplecnt);
SUPEREXPORT double** to_2D(double* X, int inputcnt, int samplecnt);

#endif