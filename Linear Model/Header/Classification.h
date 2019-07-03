#ifndef __CLASSIFICATION_H_INCLUDED__
#define __CLASSIFICATION_H_INCLUDED__

#include "Common.h"


#if _WIN32
#define SUPEREXPORT __declspec(dllexport)
#else
#define SUPEREXPORT 
#endif

extern "C" {
	using namespace Eigen;

	int predict_classification(double*, double*, int);
	int g(double* W, double* X, int inputCountPerSample);
	void fit_classification_rosenblatt_rule(double*, double*, int, int, double*, double, int);
}

#endif