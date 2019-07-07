#ifndef __REGRESSION_H_INCLUDED__
#define __REGRESSION_H_INCLUDED__

#include "Common.h"

#if _WIN32
#define SUPEREXPORT __declspec(dllexport)
#else
#define SUPEREXPORT 
#endif

extern "C" {
	SUPEREXPORT double predict_regression(double*, double*, int);
	SUPEREXPORT double* fit_regression(double*, double*, int, int, double*);
}

#endif