#ifndef __CLASSIFICATION_H_INCLUDED__
#define __CLASSIFICATION_H_INCLUDED__

#include "Common.h"


#if _WIN32
#define SUPEREXPORT __declspec(dllexport)
#else
#define SUPEREXPORT 
#endif

SUPEREXPORT int predict_classification(double*, double*, int);
SUPEREXPORT int g(double*, double*, int);
SUPEREXPORT void fit_classification_rosenblatt_rule(double*, double**, int, int, double*, double, int);

#endif