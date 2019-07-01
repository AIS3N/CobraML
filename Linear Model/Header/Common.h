#ifndef __COMMON_H_INCLUDED__
#define __COMMON_H_INCLUDED__

#include <random>
#include <iostream>
#include <Eigen/Dense>

double RandomFloat(double, double);
double* create_linear_model(int);
double* add_bias(double*, int, int);

#endif