#ifndef __REGRESSION_H_INCLUDED__
#define __REGRESSION_H_INCLUDED__

#include "Common.h"

double predict_regression(double*, double*, int);
void fit_regression(double*, double**, int, int, double*);

#endif