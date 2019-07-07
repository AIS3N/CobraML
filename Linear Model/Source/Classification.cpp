#include "../Header/Classification.h"

extern "C" {

	int predict_classification(
		double* W,
		double* XToPredict,
		int inputCountPerSample
	)
	{
		double res = W[0];
		for (int i = 0; i < inputCountPerSample; i++)
			res += W[i + 1] * XToPredict[i];
		return res >= 0 ? 1 : -1;
	}

	int g(double* W, double* X, int inputCountPerSample)
	{
		double res = 0;
		for (int i = 0; i < inputCountPerSample; i++)
			res += W[i] * X[i];
		return res >= 0 ? 1 : -1;
	}


	double* fit_classification(
		double* W,
		double* XTrainInput,
		int sampleCount,
		int inputCountPerSample,
		double* YTrain,
		double alpha,
		int epochs
	)
	{
		double* Bias = add_bias(XTrainInput, sampleCount, inputCountPerSample);
		double** XTrain = to_2D(Bias, sampleCount, inputCountPerSample + 1);

		for (int i = 0; i < epochs; i++)
		{
			for (int j = 0; j < sampleCount; j++)
			{
				int out = g(W, XTrain[j], inputCountPerSample + 1);
				for (int k = 0; k < inputCountPerSample + 1; k++)
				{
					W[k] = W[k] + alpha * (YTrain[j] - out) * XTrain[j][k];
				}
			}
		}
		return W;
	}
}