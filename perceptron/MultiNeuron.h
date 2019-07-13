#ifndef __MULTINEURON_H_INCLUDED__
#define __MULTINEURON_H_INCLUDED__

#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <iostream>
#include <fstream>

extern "C" {
    typedef struct {
        double x;
        double* w;
        //Eigen::MatrixXd wM;
        double d;
        double error;
        int wNbr;
        unsigned long layer;
        unsigned long pos;
    } neuron_s;

    typedef struct {
        unsigned long inputs;
        unsigned long hiddens;
        unsigned long hiddensLayers;
        unsigned long outputs;
        bool regression;
        std::vector<neuron_s*> inputs_h;
        std::vector<neuron_s*> hiddens_h;
        std::vector<neuron_s*> outputs_h;
        //std::vector<Eigen::MatrixXd> neuronX;
        //std::vector<Eigen::MatrixXd> neuronD;
    } data_s;

    void initNetwork(data_s*);
    void initInput(data_s*, const double*);
    void forwardProp(data_s*);
    void backProp(data_s*, const double*);
    double* ClassificationMC(const double*, const double*, const double*, const double*, int, double, double*);
    double* runExempleMC(const double* weights, const double* inputs, const double* dataS);
    void updateWeights(data_s* data, double* weights);
    double* prepareDataToReturn(data_s* data, int iterations, double errorRate);
    void prepareNetwork(data_s* data, const double* weights);
}

#endif