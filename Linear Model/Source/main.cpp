#include "../Header/main.h"

int main()
{
	int nb_x = 3;
	double* W = create_linear_model(2);
	double** X = new double*[nb_x];
	for (int i = 0; i < nb_x; i++)
		X[i] = new double[2];

	X[0][0] = 1.0;
	X[0][1] = 1.0;

	X[1][0] = 2.0;
	X[1][1] = 3.0;

	X[2][0] = 3.0;
	X[2][1] = 3.0;

	double Y[3] = { 1.0, -1.0, -1.0 };

	fit_classification_rosenblatt_rule(W, X, nb_x, 2, Y, 0.01, 1000);

	for (double i = 3; i >= 1; i -= 0.25) {
		for (double j = 1; j <= 3; j += 0.25) {
			double *input = new double[2]{ j, i };
			double resp = predict_classification(W, input, 2);
			std::cout << resp << " ";
			//std::cout << j << "|";
			//std::cout << i << " ";
		}
		std::cout << "\n";
	}
	for (int i = 0; i < nb_x; i++)
		delete[] X[i];
	delete[] X;
	delete[] W;

	return 0;
}