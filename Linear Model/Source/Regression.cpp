#include "../Header/Regression.h"

double predict_regression(
	double* W,
	double* XToPredict,
	int inputCountPerSample
)
{
	double res = W[0];
	for (int i = 0; i < inputCountPerSample; i++)
	{
		res += W[i + 1] * XToPredict[i];
	}
	return res;
}

void fit_regression(
	double* W,
	double* XTrain,
	int SampleCount,
	int inputCountPerSample,
	double* YTrain
)
{
	
}