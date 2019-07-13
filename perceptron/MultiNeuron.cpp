#define SUPEREXPORT __declspec(dllexport)
#include "MultiNeuron.h"
#include "main.h"

extern "C" {

    double RandomFloatMC(double a, double b) {
        std::random_device rd;
        std::default_random_engine e(rd());
        std::uniform_real_distribution<> d(a, b);
        return d(e);
    }

    neuron_s* createNeuron(unsigned long layer, unsigned long pos, data_s* data, int layerType, long wLength, const double* weights)
    {
        auto newNeuron = new neuron_s;
        newNeuron->x = (layerType == 0 ? (pos == data->inputs - 1 ? 1 : 0) : (layerType == 1 ? (pos == data->hiddens - 1 ? 1 : 0) : 0));
        newNeuron->d = 0;
        newNeuron->layer = layer;
        newNeuron->pos = pos;
        newNeuron->wNbr = 0;
        // Si on est sur les outputs on retourne sans initialiser les poids
        if (layerType == 2)
            return newNeuron;
        else {
            // Si un poids n'est pas donné en paramètre à la fonction
            if (wLength == 0) {
                newNeuron->w = new double[(layer == data->hiddensLayers ? data->outputs : data->hiddens)];
                //Eigen::MatrixXd wM((layer == data->hiddensLayers ? data->outputs : data->hiddens), 1);
                //newNeuron->wM = wM;
                for (int i = 0; i < (layer == data->hiddensLayers ? data->outputs : data->hiddens - 1); i++) {
                    newNeuron->w[i] = RandomFloatMC(-1, 1);
                    //newNeuron->wM(i, 0) = RandomFloatMC(-1, 1);
                    newNeuron->wNbr++;
                }
            }
            else {
                newNeuron->w = new double[wLength];
                //Eigen::MatrixXd wM(wLength, 1);
                //newNeuron->wM = wM;
                for (int i = 0; i < wLength; i++) {
                    newNeuron->w[i] = weights[i];
                    //newNeuron->wM(i, 0) = weights[i];
                    newNeuron->wNbr++;
                }
            }
        }
        return newNeuron;
    }

    void initInput(data_s* data, const double* dataArr) {
        // Initialisation des valeurs des inputs
        for (int i = 0; i < data->inputs - 1; i++) {
            data->inputs_h[i]->x = dataArr[i];
            //std::cout << "data->inputs_h[" << i << "]->x = " << dataArr[i] << "\n";
            //data->neuronX[0](i, 0) = dataArr[i];
        }
    }


    void forwardProp(data_s* data)
    {
        // Propagation des inputs vers la première couche cachée des neurones
        //std::cout << ">>>>>>>>>>>>ForwardProp<<<<<<<<<<<<<<\n";
        for (int i = 0; i < data->hiddens - 1; i++)
        {
            double total = 0;
            //std::cout << "data->hiddens_h[" << i << "]->x = " << "tanh(";
            for (int j = 0; j < data->inputs; j++) {
                //std::cout << data->inputs_h[j]->x << " * " << data->inputs_h[j]->w[i] << (j + 1 == data->inputs ? "" : " + ");
            total += data->inputs_h[j]->x * data->inputs_h[j]->w[i];
            }
            //std::cout << ") = " << tanh(total) << "\n";
            data->hiddens_h[i]->x = tanh(total);
            //data->neuronX[1](i, 0) = tanh(total);
        }

        // Propagation des données depuis la première couche caché vers la dernière couche caché
        for (int i = 1; i < data->hiddensLayers; i++)
        {
            for (int j = 0; j < data->hiddens - 1; j++) {
                auto neuronNbr = (int) (j + i * data->hiddens);
                double total = 0;
                //std::cout << "data->hiddens_h[" << neuronNbr << "]->x = " << "tanh(";
                for (int k = 0; k < data->hiddens_h[neuronNbr - data->hiddens]->wNbr + 1; k++) {
                    //std::cout << data->hiddens_h[k + (i - 1) * data->hiddens]->x << " * " << data->hiddens_h[k + (i - 1) * data->hiddens]->w[j] << (k + 1 == data->hiddens_h[neuronNbr - data->hiddens]->wNbr + 1 ? "" : " + ");
                    total += data->hiddens_h[k + (i - 1) * data->hiddens]->x * data->hiddens_h[k + (i - 1) * data->hiddens]->w[j];
                }
                //std::cout << ") = " << tanh(total) << "\n";
                data->hiddens_h[neuronNbr]->x = tanh(total);
                //data->neuronX[1 + i](j, 0) = tanh(total);
            }
            //if (i + 1 != data->hiddensLayers)
                //std::cout << "- - - - - - - - - - - - -HIDDEN- - - - - - - - - - - - - -\n";
        }

        //std::cout << "----------------Outputs----------------\n";


        // Propagation des données depuis la dernière couche caché vers les outputs
        for (int i = 0; i < data->outputs; i++)
        {
            double total = 0;
            //std::cout << "data->outputs_h[" << i << "]->x = " << "tanh(";
            for (auto j = (int)(data->hiddens * data->hiddensLayers - data->hiddens); j < (data->hiddens * data->hiddensLayers); j++) {
                //std::cout << data->hiddens_h[j]->x << " * " << data->hiddens_h[j]->w[i] << ((j + 1) % data->hiddens == 0 ? "" : " + ");
                total += data->hiddens_h[j]->x * data->hiddens_h[j]->w[i];
        }
            //std::cout << ") = " << tanh(total) << "\n";
            data->outputs_h[i]->x = tanh(total);
            //data->neuronX[1 + data->hiddensLayers](i, 0) = tanh(total);
        }
        //std::cout << "\n\n";
    }

    void backProp(data_s* data, const double* resp)
    {
        // calcul du delta entre le résultat attendu et celui obtenu des outputs
        //std::cout << "\n>>>>>>>>>>>>BackProp<<<<<<<<<<<<<<\n";
		int arg_max = -1;
		float max = -3300;
        for (int i = 0; i < data->outputs; i++) {
            //std::cout << "data->outputs_h["<< i << "]->d = (1 - pow(" << data->outputs_h[i]->x << ", 2)) * (" << data->outputs_h[i]->x << " - " << resp[i] << ") = " << (1 - pow(data->outputs_h[i]->x, 2)) * (data->outputs_h[i]->x - resp[i]) << "\n";
		
            data->outputs_h[i]->d = data->regression ? data->outputs_h[i]->x - resp[i] : (1 - pow(data->outputs_h[i]->x, 2)) * (data->outputs_h[i]->x - resp[i]);
            //data->neuronD[1 + data->hiddensLayers](i, 0) = (1 - pow(data->outputs_h[i]->x, 2)) * (data->outputs_h[i]->x - resp[i]);
            data->outputs_h[i]->error = abs(data->outputs_h[i]->x - resp[i]);
			data->outputs_h[i]->error = 0;
			if (data->outputs_h[i]->x > max || arg_max == -1) {
				arg_max = i;
				max = data->outputs_h[i]->x;
			}

        }
		data->outputs_h[arg_max]->error = resp[arg_max] == 1 ? 1 : 0;
        // calcul du delta entre le résultat attendu et celui obtenu des neurones cachés liés aux outputs
        for (auto i = (int)((data->hiddensLayers - 1) * data->hiddens); i < (int)(data->hiddensLayers * data->hiddens); i++) {
            double deltaSum = 0;
            //std::cout << "data->hiddens_h[" << i << "]->d = (1 - pow(data->hiddens_h[" << i << "]->x, 2)) * (";
            for (int j = 0; j < data->outputs; j++) {
                //std::cout << "data->hiddens_h[" << i << "]->w[" << j << "] * data->outputs_h[" << j << "]->d" << (j + 1 == data->outputs ? ")\n" : " + ");// = " << data->hiddens_h[i]->w[j] << " * " << data->outputs_h[j]->d << "\n";
                deltaSum += data->hiddens_h[i]->w[j] * data->outputs_h[j]->d;
            }
            //std::cout << "data->hiddens_h[" << i << "]->d = " << (1 - pow(data->hiddens_h[i]->x, 2)) * deltaSum << "\n";
            data->hiddens_h[i]->d = (1 - pow(data->hiddens_h[i]->x, 2)) * deltaSum;
            //data->neuronD[1 + (i / data->hiddens)](i % data->hiddens, 0) = (1 - pow(data->hiddens_h[i]->x, 2)) * deltaSum;
        }

        // calcul du delta entre le résultat attendu et celui obtenu des neurones cachés non liés aux outputs SI couches cachés > 1
        if (data->hiddensLayers > 1) {
            for (auto i = (int) (data->hiddensLayers - 2); i >= 0; i--) {
                for (int j = 0; j < data->hiddens; j++) {
                    //std::cout << " ---------------- couche : " << i << " - neurone : " << j << " ---------------- \n";
                    double deltaSum = 0;
                    //std::cout << "data->hiddens_h[" << j + i * data->hiddens << "]->d = (1 - pow(data->hiddens_h[" << j + i * data->hiddens << "]->x, 2)) * (";
                    for (int k = 0; k < data->hiddens; k++) {
                        //std::cout << "data->hiddens_h[" << j + i * data->hiddens << "]->w[" << k << "] * data->hiddens_h[" << k + (i + 1) * data->hiddens << "]->d" << (k + 1 == data->hiddens ? ")\n" : " + ");// = " << data->hiddens_h[j + i * data->hiddens]->w[k] << " * " << data->hiddens_h[j + (i + 1) * data->hiddens]->d << "\n";
                        deltaSum += data->hiddens_h[j + i * data->hiddens]->w[k] * data->hiddens_h[k + (i + 1) * data->hiddens]->d;
                }
                    //std::cout << "data->hiddens_h[" << j + i * data->hiddens << "]->d = " << (1 - pow(data->hiddens_h[j + i * data->hiddens]->x, 2)) * deltaSum << "\n";
                    data->hiddens_h[j + i * data->hiddens]->d = (1 - pow(data->hiddens_h[j + i * data->hiddens]->x, 2)) * deltaSum;
                    //data->neuronD[1](j, 0) = (1 - pow(data->hiddens_h[j + i * data->hiddens]->x, 2)) * deltaSum;
                }
            }
        }
    }

    void refreshWeight(data_s* data, double b)
    {
        // mise a jour des poids des inputs
        //std::cout << "------------------ Actualisation des poids ! ------------------\n";
        for (int i = 0; i < data->inputs; i++)
            for (int j = 0; j < data->hiddens - 1; j++) {
                //std::cout << "data->inputs_h[" << i << "]->w[" << j << "] = data->inputs_h[" << i << "]->w[" << j << "] - " << b << " * data->inputs_h[" << i << "]->x * data->hiddens_h[" << j << "]->d = " << data->inputs_h[i]->w[j] - b * data->inputs_h[i]->x * data->hiddens_h[j]->d << "\n";
                //std::cout << "data->inputs_h[" << i << "]->w[" << j << "] = " << data->inputs_h[i]->w[j] << " - " << b << " * " << data->inputs_h[i]->x << " * " << data->hiddens_h[j]->d << " = " << data->inputs_h[i]->w[j] - b * data->inputs_h[i]->x * data->hiddens_h[j]->d << "\n";
                //std::cout << "------------------------------\n";
                data->inputs_h[i]->w[j] = data->inputs_h[i]->w[j] - b * data->inputs_h[i]->x * data->hiddens_h[j]->d;
            }

        // mise a jour des poids des neurones cachés non liés aux outputs
        for (int i = 0; i < data->hiddensLayers - 1; i++)
            for (int j = 0; j < data->hiddens; j++)
                for (int k = 0; k < data->hiddens - 1; k++) {
                    //std::cout << "data->hiddens_h[" << j + i * data->hiddens << "]->w[" << k << "] = " << data->hiddens_h[j + i * data->hiddens]->w[k] << " - " << b << " * " << data->hiddens_h[j + (i + 1) * data->hiddens]->x << " * " << data->hiddens_h[k + (i + 1) * data->hiddens]->d << " = " << data->hiddens_h[j + i * data->hiddens]->w[k] - b * data->hiddens_h[j + (i + 1) * data->hiddens]->x * data->hiddens_h[k + (i + 1) * data->hiddens]->d << "\n";
                    data->hiddens_h[j + i * data->hiddens]->w[k] = data->hiddens_h[j + i * data->hiddens]->w[k] -
                                                                   b * data->hiddens_h[j + (i + 1) * data->hiddens]->x *
                                                                   data->hiddens_h[k + (i + 1) * data->hiddens]->d;
        }

        // mise a jour des poids des neurones cachés liés aux outputs
        for (auto i = (int)((data->hiddensLayers - 1) * data->hiddens); i < (data->hiddensLayers) * data->hiddens; i++)
            for (int j = 0; j < data->outputs; j++) {
                //std::cout << "o-data->hiddens_h[" << i << "]->w[" << j << "] = " << data->hiddens_h[i]->w[j] << " - " << b << " * " << data->hiddens_h[i]->x << " * " << data->outputs_h[j]->d << " = " << data->hiddens_h[i]->w[j] - b * data->hiddens_h[i]->x * data->outputs_h[j]->d << "\n";
                data->hiddens_h[i]->w[j] = data->hiddens_h[i]->w[j] - b * data->hiddens_h[i]->x * data->outputs_h[j]->d;
            }
    }

    double* runExempleMC(const double* weights, const double* inputs, const double* dataS)
    {
        auto data = new data_s();
        int cursor = 0;

        // initialisation de la structure
        data->inputs = (unsigned long)dataS[0] + 1;
        data->hiddens = (unsigned long)dataS[1] + 1;
        data->hiddensLayers = (unsigned long)dataS[2];
        data->outputs = (unsigned long)dataS[3];

        // Ajout de tous les poids (weight) des inputs a leur emplacement respectif
        for (unsigned long i = 0; i < data->inputs; i++) {
            auto weightTmp = new double[data->hiddens];
            for (int j = 0; j < data->hiddens - 1; j++)
                weightTmp[j] = weights[cursor++];
            data->inputs_h.push_back(createNeuron(0, i, data, 0, data->hiddens - 1, weightTmp));
        }

        // Ajout de tous les poids (weight) des neurones des couches cachés a leur emplacement respectif
        for (unsigned long i = 0; i < (data->hiddens * data->hiddensLayers); i++) {
            auto weightTmp = new double[data->hiddens];
            for (int j = 0; j < (i >= data->hiddens * (data->hiddensLayers - 1) && i < data->hiddens * data->hiddensLayers ? data->outputs : data->hiddens - 1); j++)
                weightTmp[j] = weights[cursor++];
            data->hiddens_h.push_back(createNeuron(1 + i / data->hiddens, i % data->hiddens, data, 1, (i >= data->hiddens * (data->hiddensLayers - 1) && i < data->hiddens * data->hiddensLayers ? data->outputs : data->hiddens - 1), weightTmp));
        }

        // Ajout de tous les poids (weight) des outputs a leur emplacement respectif
        for (unsigned long i = 0; i < data->outputs; i++)
            data->outputs_h.push_back(createNeuron(1 + data->hiddensLayers, i, data, 2,  0, nullptr));

        // On fait jouer le reseau pour récupérer les valeurs calculées
        initInput(data, inputs);
        forwardProp(data);

        // On prépare le tableau à retourner contenant les données calculérs
        auto dataToReturn = new double[data->outputs];
        for (int i = 0; i < data->outputs; i++){
            dataToReturn[i] = data->outputs_h[i]->x;
        }
        return dataToReturn;
    }

    void prepareNetwork(data_s* data, const double* weights)
    {
        int cursor = 0;

        // Ajout de tous les poids (weight) des inputs a leur emplacement respectif
        for (unsigned long i = 0; i < data->inputs; i++) {
            auto weightTmp = new double[data->hiddens];
            for (int j = 0; j < data->hiddens - 1; j++) {
                //std::cout << "weights[" << cursor << "] = " << weights[cursor] << "\n";
                weightTmp[j] = weights[cursor++];
            }
            data->inputs_h.push_back(createNeuron(0, i, data, 0, data->hiddens - 1, weightTmp));
        }
        //std::cout << "===============\n";
        /*Eigen::MatrixXd inputM(data->inputs, 1);
        Eigen::MatrixXd inputD(data->inputs, 1);
        data->neuronX.push_back(inputM);
        data->neuronD.push_back(inputD);*/

        // Ajout de tous les poids (weight) des neurones des couches cachés a leur emplacement respectif
        for (unsigned long i = 0; i < (data->hiddens * data->hiddensLayers); i++) {
            /*if (i % data->hiddens == 0) {
                Eigen::MatrixXd hiddenLayerM(data->hiddens, 1);
                Eigen::MatrixXd hiddenLayerD(data->hiddens, 1);
                data->neuronX.push_back(hiddenLayerM);
                data->neuronD.push_back(hiddenLayerD);
            }*/
            auto weightTmp = new double[data->hiddens];
            for (int j = 0; j < (i >= data->hiddens * (data->hiddensLayers - 1) && i < data->hiddens * data->hiddensLayers ? data->outputs : data->hiddens - 1); j++) {
                    //std::cout << "weights[" << cursor << "] = " << weights[cursor] << "\n";
                    weightTmp[j] = weights[cursor++];
                }
            data->hiddens_h.push_back(createNeuron(1 + i / data->hiddens, i % data->hiddens, data, 1, (i >= data->hiddens * (data->hiddensLayers - 1) && i < data->hiddens * data->hiddensLayers ? data->outputs : data->hiddens - 1), weightTmp));
        }

        // Ajout de tous les poids (weight) des outputs a leur emplacement respectif
        for (unsigned long i = 0; i < data->outputs; i++)
            data->outputs_h.push_back(createNeuron(1 + data->hiddensLayers, i, data, 2,  0, nullptr));
        /*Eigen::MatrixXd outputM(data->outputs, 1);
        Eigen::MatrixXd outputD(data->outputs, 1);
        data->neuronX.push_back(outputM);
        data->neuronD.push_back(outputD);*/
    }

    double* prepareDataToReturn(data_s* data, int iterations, double errorRate)
    {
        auto totalWeightUnit = (int)(data->inputs * (data->hiddens - 1) + (data->hiddens * (data->hiddens - 1) * (data->hiddensLayers - 1)) + data->hiddens * data->outputs);
        auto dataToReturn = new double[totalWeightUnit + 2];

        int count = 0;
        for (int i = 0; i < data->inputs; i++)
            for (int j = 0; j < data->hiddens - 1; j++)
                dataToReturn[count++] = data->inputs_h[i]->w[j];

        for (int i = 0; i < data->hiddensLayers; i++)
            for (int j = 0; j < data->hiddens; j++)
                for (int k = 0; k < data->hiddens_h[j + i * data->hiddens]->wNbr; k++)
                    dataToReturn[count++] = data->hiddens_h[j + i * data->hiddens]->w[k];

        dataToReturn[totalWeightUnit] = iterations;
        dataToReturn[totalWeightUnit + 1] = errorRate;

        return dataToReturn;
    }

    void showDebug(data_s* data)
    {
        std::cout << "--------------------------INPUT--------------------------\n";
        for (int i = 0; i < data->inputs; i++)
        {
            std::cout << "Neurone " << (i == data->inputs - 1 ? "B" : std::to_string(i)) << " [" << i << "]->x = " << data->inputs_h[i]->x << " \t<> ";
            for (int j = 0; j < data->hiddens - 1; j++)
                std::cout << data->inputs_h[i]->w[j] << (j + 1 == data->hiddens - 1 ? "\n" : " \t| ");
        }
        std::cout << "-------------------------HIDDEN--------------------------\n";
        for (int i = 0; i < data->hiddensLayers; i++) {
            for (int j = 0; j < data->hiddens; j++)
            {
                std::cout << "Neurone " << (j == data->hiddens - 1 ? "B" : std::to_string(j % data->hiddens)) << " [" << j + i * data->hiddens << "]->x = " << data->hiddens_h[j + i * data->hiddens]->x << " \tcouche " << i << " \t<> ";
                for (int k = 0; k < data->hiddens_h[j + i * data->hiddens]->wNbr; k++)
                    std::cout << data->hiddens_h[j + i * data->hiddens]->w[k] << (k + 1 == data->hiddens_h[j + i * data->hiddens]->wNbr ? "\n" : " \t| ");
            }
            if (i + 1 != data->hiddensLayers)
                std::cout << "- - - - - - - - - - - - -HIDDEN- - - - - - - - - - - - - -\n";
        }
        std::cout << "-------------------------OUTPUT--------------------------\n";
        for (int i = 0; i < data->outputs; i++)
        {
            std::cout << "Neurone " << i << " <> [" << i << "]-> = " << data->outputs_h[i]->x << "\n";
        }
    }

    double* ClassificationMC(const double* arrData, const double* arrDataResp, const double* dataArr, const double* dataS, int iterationsMax, double alpha, double* weights) {
        std::cout << "Datalength : " << sizeof(arrData) << "\n";
        std::cout << "DataResplength : " << sizeof(arrDataResp) << "\n";
        std::cout << "WeightLength : " << sizeof(weights) << "\n";

        std::ofstream errorLog;
        errorLog.open("errorLog.csv", std::ofstream::out | std::ofstream::trunc);
        errorLog.close();

        //std::cout << "\n";
        //std::cout << "DataARR : " << dataArr[0] / 2 << "\n";
        /*
         * double[][] dataInputs:       contient les valeurs des inputs
         * double[][] dataRespInputs:   contient les résultats attendu des inputs
         * double alpha:                taux d'apprentissage
         * double error:                taux d'erreur a chaque passage sur l'ensemble des inputs
         * int iterations:              nombre d'itérations
         */
		double** dataInputs;
		double** dataRespInputs;
        dataInputs = new double*[(int)dataArr[0] / (int)dataS[0]];
        dataRespInputs = new double*[(int)dataArr[1] / (int)dataS[3]];
        for (int i = 0; i < (int)(dataArr[0] / dataS[0]); i++)
            dataInputs[i] = new double[(int)dataS[0]];
        for (int i = 0; i < (int)(dataArr[1] / dataS[3]); i++)
            dataRespInputs[i] = new double[(int)dataS[3]];

        int iterations = 0;

        // Initialisation du tableau double[][] en depuis arrData
        for (int i = 0; i < dataArr[0]; i += dataS[0])
            for (int j = 0; j < dataS[0]; j++)
                dataInputs[i / (int) dataS[0]][j] = arrData[i + j];

        // Initialisation du tableau double[] en depuis arrDataResp
        for (int i = 0; i < dataArr[1]; i += dataS[3])
            for (int j = 0; j < dataS[3]; j++) {
                dataRespInputs[i == 0 ? 0 : i / (int)dataS[3]][j] = arrDataResp[i + j];
                //std::cout << "dataRespInputs[" << (i == 0 ? 0 : i / (int)dataS[3]) << "][" << j << "] = " << dataRespInputs[i == 0 ? 0 : i / (int)dataS[3]][j] << "\n";
            }

        auto data = new data_s();
        data->inputs = (unsigned long)dataS[0] + 1;
        data->hiddens = (unsigned long)dataS[1] + 1;
        data->hiddensLayers = (unsigned long)dataS[2];
        data->outputs = (unsigned long)dataS[3];
        data->regression = dataS[4] == 0 ? false : true;

        std::vector<int> indexArray((unsigned int)(dataArr[0] / dataS[0]));
        for (int i = 0; i < (dataArr[0] / dataS[0]); i++)
            indexArray[i] = i;

        //initNetwork(data);
        prepareNetwork(data, weights);

        double errorRate = 0;
        errorLog.open ("errorLog.csv");
        for (int i = 0; i < iterationsMax; i++) {
            errorRate = 0;
            std::random_device rd;
            std::mt19937 g(rd());
            std::shuffle(indexArray.begin(), indexArray.end(), g); //Melange de l'ordre des inputs pour
            for (int k = 0; k < dataArr[0] / dataS[0]; k++) {
                auto inputsTest = new double[(int)dataS[0]];
                //std::cout << "Exemple : ";
                for (int j = 0; j < dataS[0]; j++) {
                    //inputsTest[j] = dataInputs[k % (int) (dataArr[0] / dataS[0])][j];
                    inputsTest[j] = dataInputs[indexArray[k]][j];
                    //std::cout << inputsTest[j] << (j + 1 == dataS[0] ? "\n" : " | ");
                }

                initInput(data, inputsTest);
                //std::cout << "ItérationsMax : " << iterationsMax << " - Itérations : " << iterations << "\n";
                //std::cout << "\n";
                forwardProp(data);
                //std::cout << "===========================================================================================\n";
                //showDebug(data);
                //std::cout << "dataRespInputs[indexArray[" << k << "]] = dataRespInputs[" << indexArray[k] << "] = " << dataRespInputs[indexArray[k]] << "\n";
                backProp(data, dataRespInputs[indexArray[k]]);
                //showDebug(data);
                //std::cout << "===========================================================================================\n";
                refreshWeight(data, alpha);
                //showDebug(data);
                //std::cout << "===========================================================================================\n";


                //std::cout << "Résultat attendu: ";
                //for (int j = 0; j < dataS[3]; j++)
                    //std::cout << dataRespInputs[indexArray[k]][j] << (j + 1 == dataS[3] ? "\n" : " | ");
                    //std::cout << dataRespInputs[k % (int) (dataArr[0] / dataS[0])][j] << (j + 1 == dataS[3] ? "\n" : " | ");

                for (int l = 0; l < data->outputs; l++)
                    errorRate += data->outputs_h[l]->error;
            }
			errorRate /= dataArr[0] / dataS[0];
            errorLog << errorRate <<  ";";
            iterations++;
            std::cout << "Itérations : " << iterations << " - Taux d'erreur : " << errorRate << " - Taux d'apprentissage : " << alpha << "\n";
        }
        errorLog << "0";
        errorLog.close();

        // Generation du tableau qui retournera chaque poids
        return prepareDataToReturn(data, iterations, errorRate);
    }
}