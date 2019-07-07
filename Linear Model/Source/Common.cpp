#include "../Header/Common.h"

extern "C" {

	double RandomFloat(double a, double b) {
		std::random_device rd;
		std::default_random_engine e(rd());
		std::uniform_real_distribution<> d(a, b);
		return d(e);
	}

	double* create_linear_model(int inputCountPerSample)
	{
		int len = inputCountPerSample + 1;
		double* W = new double[len];
		for (int i = 0; i < len; i++)
			W[i] = RandomFloat(-1, 1);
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

	double** to_2D(double* X, int samplecnt, int inputcnt) {

		double** Xres = new double* [samplecnt];
		for (int i = 0; i < samplecnt; ++i)
			Xres[i] = new double[inputcnt];

		int cnt = 0;
		for (int i = 0; i < samplecnt; i++)
		{
			for (int j = 0; j < inputcnt; j++)
			{
				Xres[i][j] = X[cnt];
				cnt++;
			}
		}
		return Xres;
	}
}