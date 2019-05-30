#include "../Header/main.h"

void c_linear_simple()
{
	double* W = create_linear_model(2);

	//exempes avec nb_x = nb exemples
	int nb_x = 3;
	double** X = new double*[nb_x];
	for (int i = 0; i < nb_x; i++)
		X[i] = new double[2];

	//Valeur des exemples
	X[0][0] = 0.5;
	X[0][1] = 0.8;

	X[1][0] = 0;
	X[1][1] = 1.0;

	X[2][0] = 1.0;
	X[2][1] = 1.0;

	//Resultat attendu pour chaque exemple
	double Y[3] = { 1.0, -1.0, -1.0 };


	fit_classification_rosenblatt_rule(W, X, nb_x, 2, Y, 0.003, 1000);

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
	int nb_x = 3;
	double** X = new double*[nb_x];
	double Y[3] = { -1.0, -1.0, 1.0 };
	for (int i = 0; i < nb_x; i++)
		X[i] = new double[2];

	X[0][0] = 1.0;
	X[0][1] = 1.0;

	X[1][0] = 0;
	X[1][1] = 1.0;

	X[2][0] = -1.0;
	X[2][1] = -1.0;

	fit_regression(W, X, nb_x, 2, Y);

	for (double i = 1; i >= -1; i -= 0.1) {
		for (double j = -1; j <= 1; j += 0.1) {
			double *input = new double[2]{ j, i };
			double resp = predict_regression(W, input, 2);
			std::cout << resp << " ";
		}
		std::cout << "\n";

	}

	for (int i = 0; i < nb_x; i++)
		delete [] X[i];
	delete [] X;
	delete [] W;
}

int main()
{
	//Decommenter les fonction de test pour les utiliser.

	//c_linear_multiple();
	c_linear_simple();
	
	//r_linear_simple [NOT WORKING EIGEN ISSUE]

	return 1;
}