#include "../Header/Common.h"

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

double** add_bias(double** X, int inputcnt, int samplecnt)
{
	double** XBias = new double*[samplecnt + 1];
	for (int i = 0; i < samplecnt; i++)
		XBias[i] = new double[inputcnt + 1]{1, X[i][0], X[i][1]};
	return XBias;
}

void free_bias(double** X, int samplecnt){
	for (int i = 0; i < samplecnt; i++)
		delete [] X[i];
	delete [] X;
}