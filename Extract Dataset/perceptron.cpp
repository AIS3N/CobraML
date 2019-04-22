#include "perceptron.h"

perceptron::perceptron(float pas, int epochs)
{
	_epochs = epochs;
	_pas = pas;
}

void perceptron::fit(std::vector< std::vector<float> > X, std::vector<float> y)
{
	for (int i = 0; i < X[0].size() + 1; i++)
	{
		_W.push_back(0);
	}
	for (int i = 0; i < _epochs; i++)
	{
		for (int j = 0; j < X.size(); j++)
		{
			float update = _pas * (y[j] - predict(X[j]));
			for (int w = 1; w < _W.size(); w++) {
				_W[w] += update * X[j][w - 1];
			}
			_W[0] = update;
		}
	}
}

float perceptron::netInput(std::vector<float> X)
{
	float probabilities = _W[0];
	for (int i = 0; i < X.size(); i++)
	{
		probabilities += X[i] * _W[i + 1];
	}
	return probabilities;
}

int perceptron::predict(std::vector<float> X)
{
	return netInput(X) > 0 ? 1 : -1;
}