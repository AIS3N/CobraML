#include "../Header/main.h"

void c_linear_simple()
{
	double* W = create_linear_model(2);

	double X[] = { 1, 1, 2, 3, 3, 3 };
	double Y[] = { 1, -1, -1 };


	fit_classification_rosenblatt_rule(W, to_2D(X, 2, 3), 3, 2, Y, 0.003, 1000);

	for (double i = 1; i >= -1; i -= 0.1) {
		for (double j = -1; j <= 1; j += 0.1) {
			double *input = new double[2]{ j, i };
			double resp = predict_classification(W, input, 2);
			std::cout << resp << " ";
		}
		std::cout << "\n";

	}
}

void c_linear_multiple()
{
	double* W = create_linear_model(2);


	//exempes avec nb_x = nb exemples
	int nb_x = 50;

	//Initialisation de Y rempli ensuite dans la boucle
	double* Y = new double[nb_x];

	//Valeur des exemples correspondant au schéma du modeles linéaire multiple
	double** X = new double*[nb_x];
	for (int i = 0; i < nb_x/2; i++){
		double rdm1 = RandomFloat(-1, 0);
		double rdm2 = RandomFloat(-1, 0);
		X[i] = new double[2]{rdm1, rdm2};
		Y[i] = 1;
	}
	for (int i = nb_x/2; i < nb_x; i++){
		double rdm1 = RandomFloat(0, 1);
		double rdm2 = RandomFloat(0, 1);
		X[i] = new double[2]{rdm1, rdm2};
		Y[i] = -1;
	}

	fit_classification_rosenblatt_rule(W, X, nb_x, 2, Y, 0.01, 10000);

	for (double i = 1; i >= -1; i -= 0.1) {
		for (double j = -1; j <= 1; j += 0.1) {
			double *input = new double[2]{ j, i };
			double resp = predict_classification(W, input, 2);
			std::cout << resp << " ";
		}
		std::cout << "\n";
	}

	for (int i = 0; i < nb_x; i++)
		delete [] X[i];
	delete [] X;
	delete [] W;
}

void r_linear_simple()
{
	double* W = create_linear_model(2);
	const int samplecnt = 3;
	const int inputcnt = 2;
	double X[] = { 1, 1, 2, 3, 3, 3};
	double Y[] = { 1, -1, -1 };

	fit_regression(W, X, samplecnt, inputcnt, Y);

	double* inp = new double[1]{ 1 };
	double resp = predict_regression(W, inp, 1);
	std::cout << resp << " ";
}

int main()
{
	//Decommenter les fonction de test pour les utiliser.

	//c_linear_multiple();
	c_linear_simple();
	//r_linear_simple [NOT WORKING EIGEN ISSUE]

	//r_linear_simple();

	std::cin.get();
	return 1;
}