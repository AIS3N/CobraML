#include "../Header/Common.h"

using Eigen::MatrixXd;

extern "C" {
	SUPEREXPORT double RandomFloat(double a, double b) {
		std::random_device rd;
		std::default_random_engine e(rd());
		std::uniform_real_distribution<> d(a, b);
		return d(e);
	}

	SUPEREXPORT double* create_linear_model(int inputCountPerSample)
	{
		double* W = new double[inputCountPerSample + 1];
		W[0] = 1.0;
		for (int i = 0; i <= inputCountPerSample; i++)
			W[i + 1] = RandomFloat(-1.0, 1.0);
		printf("Start : \n W0 : %f\n W1 : %f\n W2 : %f\n\n", W[0], W[1], W[2]);
		return W;
	}

	SUPEREXPORT double* add_bias_r(double* X, int samplecnt, int inputcnt)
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

	SUPEREXPORT double** add_bias_c(double** X, int inputcnt, int samplecnt)
	{
		double** XBias = new double*[samplecnt + 1];
		for (int i = 0; i < samplecnt; i++)
			XBias[i] = new double[inputcnt + 1]{ 1, X[i][0], X[i][1] };
		return XBias;
	}

	SUPEREXPORT double** to_2D(double* X, int inputcnt, int samplecnt) {
		double** Xres = new double*[samplecnt];
		for (int i = 0; i < samplecnt; i++)
			Xres[i] = new double[inputcnt];

		for (int i = 0; i < samplecnt; i++)
		{
			for (int j = 0; j < inputcnt; j++)
			{
				Xres[i][j] = X[i + j];
			}
		}
		return Xres;
	}
}
