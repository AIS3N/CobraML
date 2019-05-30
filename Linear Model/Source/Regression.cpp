#include "../Header/Regression.h"

double predict_regression(
	double *W,
	double *XToPredict,
	int inputCountPerSample)
{
	double res = W[0];
	for (int i = 0; i < inputCountPerSample; i++)
	{
		res += W[i + 1] * XToPredict[i];
	}
	return res;
}

void fit_regression(
	double *W,
	double **XTrainInput,
	int sampleCount,
	int inputCountPerSample,
	double *YTrain
	)
{
	//Probleme memoire eigen
	//double** XTrain = add_bias(XTrainInput, inputCountPerSample, sampleCount);
	// for (int i = 0; i < sampleCount; i++)
	// {
	// 	for (int j = 0; j < inputCountPerSample; j++)
	// 	{
	// 		m << XTrain[i][j];
	// 	}
	// }
	//std::cout << m << std::endl;

	//Convertir X et Y en matrice
	//Transpose de X = Xt
	//Inverse de (Xt * X) = inv
	//W = inv * Xt * Y
	//Convertir matrice en double*
}