#include "../Header/Regression.h"

extern "C" {
	using namespace Eigen;

	double predict_regression(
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

	double* fit_regression(
		double *W,
		double *XTrainInput,
		int sampleCount,
		int inputCountPerSample,
		double *YTrain
	)
	{
		double* Bias = add_bias(XTrainInput, sampleCount, inputCountPerSample);
		MatrixXd XMatrix = Map<Matrix<double, Dynamic, Dynamic, RowMajor>>(Bias, sampleCount, inputCountPerSample + 1);
		MatrixXd YMatrix = Map<Matrix<double, Dynamic, Dynamic>>(YTrain, sampleCount, 1);
		MatrixXd WMatrix = Map<Matrix<double, Dynamic, Dynamic>>(W, inputCountPerSample + 1, 1);

		WMatrix = ((XMatrix.transpose() * XMatrix).inverse() * XMatrix.transpose()) * YMatrix;

		Map<MatrixXd>(W, WMatrix.rows(), WMatrix.cols()) = WMatrix;

		return W;
	}
}