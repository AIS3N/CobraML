// rbflib.cpp : Defines the exported functions for the DLL.
#include "stdafx.h" // use pch.h in Visual Studio 2019
#include <utility>
#include <limits.h>
#include "rbflib.h"
#include "Header.h"

using namespace Eigen;

double vectorNorm(double x, double y) {
	std::complex<double> mycomplex(x, y);
	return (sqrt(std::norm(mycomplex)));
}

std::vector<double> dotProduct(std::vector<std::vector<double>> a, std::vector<double> b) {
	std::vector<double> res;
	std::cout << "Phi inv size : " << a.size() << std::endl;
	for (int i = 0; i < a.size(); i++) {
		std::cout << "Product pushed : " << std::inner_product(std::begin(a[i]), std::end(a[i]), std::begin(b), 0.0) << std::endl;
		res.push_back(std::inner_product(std::begin(a[i]), std::end(a[i]), std::begin(b), 0.0));
	}
	return res;
}

std::vector<double> rbfTrain(std::vector<double> X, std::vector<double> Y, int gamma, bool bias, int input, int examples) {
	std::vector<std::vector<double>> pre_phi;
	std::vector<std::vector<double>> phi;
	std::vector<std::vector<double>> phi_inv;
	std::vector<double> W;

	/*int tmp = 0;
	for (int i = 0; i < examples; i++) {
		phi[i].resize(X.size());
		for (int j = 0; j < X.size(); j += input) {
			//std::cout << "Norm X, Y: " << exp(-gamma * pow(vectorNorm(X[i], X[j]), 2)) << std::endl;
			phi[i][j] = exp(-gamma * pow(vectorNorm(X[i], X[j]), 2));
		}
	}*/
	int index = 0;
	int val;
	int val2;
	std::cout << "New loop, soustraction: \n";
	for (int i = 0; i < input * examples; i += input) {
		//std::cout << "Size of phi[ " << index << "] : " << phi[i].size() << std::endl;
		val = i;
		val2 = i + 1;
		std::vector<double> tmp;
		for (int j = 0; j < input * examples; j+= input) {
			tmp.push_back(X[val] - X[j]);
			tmp.push_back(X[val2] - X[j + 1]);
		}
		pre_phi.push_back(tmp);
		index++;
	}
	std::cout << "Soustraction phi:\n";
	for (int i = 0; i < pre_phi.size(); i++) {
		for (int j = 0; j < pre_phi[i].size(); j++) {
			std::cout << pre_phi[i][j] << std::endl;
		}
	}
	std::cout << "Apres Soustraction, norm au carre\n";
	for (int i = 0; i < examples; i++) {
		std::vector<double> tmp_phi;
		for (int j = 0; j < examples * input; j+=2) {
			std::cout << "To Tmp phi :" << exp(-gamma * pow(vectorNorm(pre_phi[i][j], pre_phi[i][j + 1]), 2)) << std::endl;
			tmp_phi.push_back(exp(-gamma * pow(vectorNorm(pre_phi[i][j], pre_phi[i][j+1]), 2)));
		}
		phi.push_back(tmp_phi);
	}
	std::cout << "end loop \n";
	// Inverse of phi
	int size = phi.size();
	MatrixXd M(size, size);
	// Create matrix from vector phi
	std::cout << "Phi :" << phi.size() << std::endl;
	for (int i = 0; i < phi.size(); i++) {
		//std::cout << "Size of phi[ " << i << "] : " << phi[i].size() << std::endl;
		for (int j = 0; j < phi[i].size(); j++) {
			std::cout << "[" << i << "][" << j << "] res: " << phi[i][j] << std::endl;
			M(i, j) = phi[i][j];
		}
	}
	M = M.inverse();
	std::cout << "Phi inv\n";
	// Fill vector from inverse of phi
	phi_inv.resize(size);
	for (int i = 0; i < examples; i++) {
		phi_inv[i].resize(size);
		for (int j = 0; j < size; j++) {
			phi_inv[i][j] = M(i, j);
			std::cout << "[" << i << "][" << j << "] res: " << phi_inv[i][j] << std::endl;
		}
	}
	std::cout << "Produit Phi et Y:\n";
	W = dotProduct(phi_inv, Y);
	return W;
}

double rbfPredict(std::vector<double> X, double* sample, int gamma, std::vector<double> W, int input, int examples) {
	std::vector<double> output;
	std::vector<std::vector<double>> soustraction;
	std::vector<std::vector<double>> gauss_output;
	double res = 0;
	output.resize(X.size());
	
	for (int i = 0; i < examples * input; i+= input) {
		std::vector<double> tmp;
		int val = i;
		int val2 = i + 1;
		tmp.push_back(X[val] - sample[0]);
		tmp.push_back(X[val2] - sample[1]);
		soustraction.push_back(tmp);
	}
	std::cout << "Soustraction :\n";
	for (int i = 0; i < soustraction.size(); i++) {
		for (int j = 0; j < soustraction[i].size(); j++) {
			std::cout << "[" << i << "][" << j << "] = " << soustraction[i][j] << std::endl;
		}
	}
	std::cout << "Apres Soustraction, norm au carre\n";
	for (int i = 0; i < examples; i++) {
		std::vector<double> tmp_output;
		for (int j = 0; j < input; j += 2) {
			std::cout << "[" << i << "][" << j << "] = " << exp(-gamma * pow(vectorNorm(soustraction[i][j], soustraction[i][j + 1]), 2)) << std::endl;
			tmp_output.push_back(exp(-gamma * pow(vectorNorm(soustraction[i][j], soustraction[i][j + 1]), 2)));
		}
		gauss_output.push_back(tmp_output);
	}

	// Sum + Multiply
	for (int i = 0; i < gauss_output.size(); i++) {
		res += gauss_output[i][0] * W[i];
	}
	return res;
}

double callRegressionPredict(double* xDouble, double* sample, int gamma, double* wDouble, int wSize, int xSize, int input, int examples)
{
	double res;
	int sizeX = sizeof(xDouble) / sizeof(xDouble[0]);
	int sizeW = sizeof(wDouble) / sizeof(wDouble[0]);

	std::vector<double> W(wDouble, wDouble + wSize);
	std::vector<double> X(xDouble, xDouble + xSize);
	return rbfPredict(X, sample, gamma, W, input, examples);
}

double callClassificationPredict(double* xDouble, double* sample, int gamma, double* wDouble, int wSize, int xSize, int input, int examples)
{
	double res;
	int sizeX = sizeof(xDouble) / sizeof(xDouble[0]);
	int sizeW = sizeof(wDouble) / sizeof(wDouble[0]);

	std::vector<double> W(wDouble, wDouble + wSize);
	std::vector<double> X(xDouble, xDouble + xSize);
	return tanh(rbfPredict(X, sample, gamma, W, input, examples));
}

double* main_rbf(double* xDouble, double* yDouble, int gamma, int xSize, int ySize, int input, int examples) {
	//int sizeX = sizeof(xDouble) / sizeof(&xDouble[0]);
	//int sizeY = sizeof(yDouble) / sizeof(&yDouble[0]);

	std::vector<double> X(xDouble, xDouble + xSize);
	std::vector<double> Y(yDouble, yDouble + ySize);
	std::vector<double>	W;

	/*std::cout << "Y: \n";
	for (int i = 0; i < xSize; i++) {
		std::cout << X[i] << std::endl;
	}*/
	std::cout << "main rbf\n";
	W = rbfTrain(X, Y, gamma, false,input, examples);
	int sizeW = W.size();
	std::cout << "Size of W: " << sizeW << std::endl;
	double *wArray = new double[sizeW];
	for (int i = 0; i < sizeW; ++i) {
		wArray[i] = W[i];
		std::cout << wArray[i] << std::endl;
	}
	return wArray;
	/*
	std::cout << "W: \n";
	for (int i = 0; i < W.size(); i++) {
		std::cout << W[i] << std::endl;
	}
	std::cout << "---------------" << std::endl;
	std::cout << "Res: " << rbfPredict(X, 0.02943446, gamma, W) << std::endl;
	 */
}