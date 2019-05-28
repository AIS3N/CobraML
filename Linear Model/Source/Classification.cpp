#include "../Header/Classification.h"

int predict_classification(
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
	return res >= 0 ? 1.0 : 0.0;
}

int g(double* W, double* X, int inputCountPerSample)
{
	double res = 0;
	for (int i = 0; i < inputCountPerSample; i++)
		res += W[i] * X[i];
	return res > 0 ? 1 : -1;
}

void fit_classification_rosenblatt_rule(
	double* W,
	double** XTrainInput,
	int sampleCount,
	int inputCountPerSample,
	double* YTrain,
	double alpha,
	int epochs
)
{
	for (int i = 0; i < epochs; i++)
	{
		printf("Iteration numero : %d\n", i + 1);
		for (int k = 0; k < sampleCount; k++)
		{
			double* XTrain = add_bias(XTrainInput[k], inputCountPerSample);
			double out = g(W, XTrain, inputCountPerSample);

			for (int j = 0; j < inputCountPerSample; j++)
			{
				W[j] = W[j] + alpha * (YTrain[k] - out) * XTrain[j];
			}
		}
	}
}