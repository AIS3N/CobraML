#include "../Header/Regression.h"

using namespace Eigen;

SUPEREXPORT double predict_regression(
	double *W,
	double *XToPredict,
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

SUPEREXPORT void fit_regression(
	double *W,
	double *XTrainInput,
	int sampleCount,
	int inputCountPerSample,
	double *YTrain
	)
{
	double* Bias = add_bias_r(XTrainInput, sampleCount, inputCountPerSample);
	MatrixXd XMatrix = Map<Matrix<double, Dynamic, Dynamic, RowMajor>>(Bias, sampleCount, inputCountPerSample);
	MatrixXd YMatrix = Map<Matrix<double, Dynamic, Dynamic>>(YTrain, sampleCount, 1);
	MatrixXd WMatrix = Map<Matrix<double, Dynamic, Dynamic>>(YTrain, inputCountPerSample, 1);

	WMatrix = ((XMatrix.transpose() * XMatrix).inverse() * XMatrix.transpose()) * YMatrix;

	Map<MatrixXd>(W, WMatrix.rows(), WMatrix.cols()) = WMatrix;
}