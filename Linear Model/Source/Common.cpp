#include "../Header/Common.h"

using Eigen::MatrixXd;

double RandomFloat(double a, double b) {
	std::random_device rd;
	std::default_random_engine e(rd());
	std::uniform_real_distribution<> d(a, b);
	return d(e);
}

double* create_linear_model(int inputCountPerSample)
{
	double* W = new double[inputCountPerSample + 1];
	W[0] = 1.0;
	for (int i = 0; i <= inputCountPerSample; i++)
		W[i + 1] = RandomFloat(-1.0, 1.0);
	printf("Start : \n W0 : %f\n W1 : %f\n W2 : %f\n\n", W[0], W[1], W[2]);
	return W;
}

double* add_bias(double* X, int samplecnt, int inputcnt)
{
	int len = samplecnt * (inputcnt + 1);
	int cnt = 0;
	double* XBias = new double[len];
	for (int i = 0; i < len; i++)
	{
		if (i % (inputcnt + 1) == 0) {
			XBias[i] = 1;
			cnt++;
		}
		else {
			XBias[i] = X[i - cnt];
		}
	}
	return XBias;
}

MatrixXd to_matrix(double* X, int samplecnt, int inputcnt) {
	int len = samplecnt * (inputcnt + 1);
	for (int i = 0; i < len; i++)
	{

	}
	Eigen::MatrixXd m(2, 2);
	return m;
}