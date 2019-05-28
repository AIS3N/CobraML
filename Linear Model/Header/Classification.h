#ifndef __CLASSIFICATION_H_INCLUDED__
#define __CLASSIFICATION_H_INCLUDED__

#include "Common.h"

int predict_classification(double*, double*, int);
int g(double*, double*, int);
void fit_classification_rosenblatt_rule(double*, double**, int, int, double*, double, int);

#endif