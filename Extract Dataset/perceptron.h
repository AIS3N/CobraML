#include "dataset.h"

class perceptron
{
public:
	perceptron(float pas, int epochs);
	float netInput(std::vector<float> X);
	int predict(std::vector<float> X);
	void fit(std::vector< std::vector<float> > X, std::vector<float> y);
private:
	float _pas;
	int _epochs;
	std::vector < float > _W;
};