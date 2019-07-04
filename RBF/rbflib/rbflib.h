#pragma once
// rbflib.h - Contains declarations of math functions
#pragma once

#ifdef RBFLIB_EXPORTS
#define RBFLIB_API __declspec(dllexport)
#else
#define RBFLIB_API __declspec(dllimport)
#endif

extern "C" RBFLIB_API double* main_rbf(double* xDouble, double* yDouble, int gamma, int xSize, int ySize, int input, int examples);
extern "C" RBFLIB_API double callClassificationPredict(double* xDouble, double* sample, int gamma, double* wDouble, int xSize, int ySize, int input, int examples);
extern "C" RBFLIB_API double callRegressionPredict(double* xDouble, double* sample, int gamma, double* wDouble, int xSize, int ySize, int input, int examples);