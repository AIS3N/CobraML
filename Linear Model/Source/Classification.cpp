#include "../Header/Classification.h"

SUPEREXPORT int predict_classification(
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
	return res >= 0 ? 1 : 0;
}

SUPEREXPORT int g(double* W, double* X, int inputCountPerSample)
{
	double res = 0;
	for (int i = 0; i < inputCountPerSample; i++)
		res += W[i] * X[i];
	return res >= 0 ? 1 : -1;
}

SUPEREXPORT void fit_classification_rosenblatt_rule(
	double* W,
	double** XTrainInput,
	int sampleCount,
	int inputCountPerSample,
	double* YTrain,
	double alpha,
	int epochs
)
{
	double** XTrain = add_bias_c(XTrainInput, inputCountPerSample, sampleCount);
	for (int i = 0; i < epochs; i++)
	{
		for (int k = 0; k < sampleCount; k++)
		{
			int out = g(W, XTrainInput[k], inputCountPerSample + 1);
			for (int j = 0; j < inputCountPerSample + 1; j++)
			{
				W[j] = W[j] + alpha * (YTrain[k] - out) * XTrainInput[k][j];
			}
		}
		printf("Iteration numero : %d\n", i + 1);
	}
}