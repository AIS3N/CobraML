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

extern "C" {
	double RandomFloat(double, double);
	SUPEREXPORT double* create_linear_model(int);
	double* add_bias(double*, int, int);
	double** to_2D(double* X, int inputcnt, int samplecnt);
}

#endif