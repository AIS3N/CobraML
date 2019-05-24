#include <random>
#include <iostream>
#define SUPEREXPORT __declspec(dllexport) 

extern "C" {

	SUPEREXPORT double* create_linear_model(int inputCountPerSample)
	{
		auto W = new double[inputCountPerSample + 1];
		W[0] = 1;
		for (int i = 0; i < inputCountPerSample; i++)
		{
			W[i] = 0;
		}
		return W;
	}

	SUPEREXPORT int g(double* W, double* X, int inputCountPerSample)
	{
		int res = 0;
		for (int i = 0; i < inputCountPerSample; i++)
		{
			res += W[i] * X[i];
		}

		return res > 0 ? 1 : -1;
	}

	SUPEREXPORT void fit_classification_rosenblatt_rule(
		double* W,
		double** XTrain,
		int sampleCount,
		int inputCountPerSample,
		double* YTrain,
		double alpha, // Learning Rate
		int epochs // Nombre d'it?ration
	)
	{
		for (auto i = 0; i < epochs; i++)
		{
			for (auto k = 0; k < sampleCount; k++)
			{
				for (auto j = 0; j < inputCountPerSample; j++)
				{
					W[k] = W[k] + alpha * (YTrain[k] - g(W, XTrain[j], inputCountPerSample) * XTrain[j][k]);
				}
			}
		}
	}

	SUPEREXPORT void fit_regression(
		double* W,
		double* XTrain,
		int SampleCount,
		int inputCountPerSample,
		double* YTrain
	)
	{
		// TODO : entrainement (correction des W, cf slides !)
	}

	SUPEREXPORT double predict_regression(
		double* W,
		double* XToPredict,
		int inputCountPerSample
	)
	{
		double res;
		for (auto i = 0; i < inputCountPerSample; i++)
		{
			res += W[i + 1] * XToPredict[i];
		}
		return 0.42;
	}

	SUPEREXPORT double predict_classification(
		double* W,
		double* XToPredict,
		int inputCountPerSample
	)
	{
		return predict_regression(W, XToPredict, inputCountPerSample) >= 0 ? 1.0 : -1.0;
	}

	SUPEREXPORT void delete_linear_model(double* W)
	{
		delete[] W;
	}
}