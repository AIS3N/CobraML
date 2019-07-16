from ctypes import *
import numpy as np
import sys
import csv
import os
import random

def trainMLP(inputs ,layers, neurons, iterations, taux_app):
    myDll = CDLL("./web/dll/mlplib.dll")
    print(iterations)
    print(taux_app)
    #inputs = 8 #Inputs a modifier si changement du nombre de stats
    hiddenNeuron = neurons
    hiddenLayers = layers
    outputs = 5 #Actuellement 5 classes
    Data = []
    DataResp = []
    with open('./web/data/train.csv') as datasetContent:
        csv_result = csv.reader(datasetContent, delimiter=';')
        line = 0
        for rows in csv_result:
            Data.append(int(rows[6]))
            Data.append(int(rows[52]) / int(rows[6]))
            Data.append(int(rows[47]) / int(rows[6]))
            Data.append(int(rows[46]) / int(rows[6]))
            Data.append(int(rows[48]) / int(rows[6]))
            Data.append(int(rows[49]) / int(rows[6]))
            Data.append(int(rows[50]) / int(rows[6]))
            if rows[33] == "":
                Data.append(0)
            else:
                Data.append(float(rows[33]))

            rounded = int(int(rows[53]) / 4)
            for i in range(0, outputs):
                if i == rounded - 1:
                    DataResp.append(1)
                else:
                    DataResp.append(-1)

    DataCtypes = c_double * len(Data)
    DataRespCtypes = c_double * len(DataResp)
    examples = len(DataResp) / outputs
    print(examples)
    print(len(Data) / inputs)
    print(len(DataResp) / outputs)
    DataStats = [examples * inputs, examples * outputs]
    DataStatsCtypes = c_double * len(DataStats)
    ModelCarac = [inputs, hiddenNeuron, hiddenLayers, outputs]
    ModelCaracCtypes = c_double * len(ModelCarac)
    WeightNum = ((inputs + 1) * ((hiddenNeuron + 1) - 1) + (
                (hiddenNeuron + 1) * ((hiddenNeuron + 1) - 1) * (hiddenLayers - 1)) + (hiddenNeuron + 1) * outputs)
    RandWeight = []
    for i in range(0, WeightNum):
        RandWeight.append(random.uniform(-1, 1))

    RandWeightCtypes = c_double * len(RandWeight)

    myDll.ClassificationMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double),
                                       c_int, c_double, POINTER(c_double)]
    myDll.ClassificationMC.restype = POINTER(c_double)
    WeightRes = myDll.ClassificationMC(DataCtypes(*Data), DataRespCtypes(*DataResp), DataStatsCtypes(*DataStats), ModelCaracCtypes(*ModelCarac), iterations, taux_app, RandWeightCtypes(*RandWeight))
    list_w = [WeightRes[i] for i in range(len(RandWeight))]

    PlayerData = []
    divergence = 0
    with open('./web/data/test.csv') as datasetContent:

        csv_result = csv.reader(datasetContent, delimiter=';')
        line = 0
        for rows in csv_result:
            PlayerData.append(int(rows[6]))
            PlayerData.append(int(rows[52]) / int(rows[6]))
            PlayerData.append(int(rows[47]) / int(rows[6]))
            PlayerData.append(int(rows[46]) / int(rows[6]))
            PlayerData.append(int(rows[48]) / int(rows[6]))
            PlayerData.append(int(rows[49]) / int(rows[6]))
            PlayerData.append(int(rows[50]) / int(rows[6]))
            if rows[33] == "":
                PlayerData.append(0)
            else:
                PlayerData.append(float(rows[33]))
            note = int(int(rows[53]) / 4)
            PlayerDataCType = (c_double * len(PlayerData))(*PlayerData)
            predict_res = predictMLP(list_w, PlayerDataCType, ModelCarac)
            class_predict = predict_res.index(max(predict_res)) + 1
            print("TEST")
            print(class_predict)
            print(note)
            if class_predict != note:
                divergence += 1
            print(divergence)
            print("ENDTEST")
    return (list_w, divergence)


def predictMLP(w_list, PlayerData, ModelCarac):
    myDll = CDLL("./web/dll/mlplib.dll")
    myDll.runExempleMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double)]
    myDll.runExempleMC.restype = POINTER(c_double)
    ModelCaracCtypes = c_double * len(ModelCarac)

    count = 0
    #TestData = [68, 5.97, 0.5634, 1.23, 0.5634, 0.11, 0.34, 0.35] #Ici le joueur a tester
    PlayerData = (c_double * len(PlayerData))(*PlayerData)

    W = (c_double * len(w_list))(*w_list)
    res = myDll.runExempleMC(W, PlayerData, ModelCaracCtypes(*ModelCarac)) #Resultat pour chaque classe
    list_res = [res[i] for i in range(5)]
    return list_res

def trainRegressionMLP(inputs ,layers, neurons, iterations, taux_app):
    myDll = CDLL("./web/dll/mlplibreg.dll")

    hiddenNeuron = neurons
    hiddenLayers = layers
    outputs = 7
    Data = []
    DataResp = []
    with open('./web/data/draftedncaa2017.csv') as datasetContent:
        csv_result = csv.reader(datasetContent, delimiter=';')
        line = 0
        for rows in csv_result:
            Data.append(float(rows[6]))
            Data.append(float(rows[15]))
            Data.append(float(rows[16]))
            Data.append(float(rows[17]))
            Data.append(float(rows[18]))
            Data.append(float(rows[20]))
            Data.append(float(rows[21]))

    with open('./web/data/nbadrafted2017.csv') as datasetContent:
        csv_result = csv.reader(datasetContent, delimiter=';')
        line = 0
        for rows in csv_result:
            DataResp.append(float(rows[6]))
            DataResp.append(float(rows[15]))
            DataResp.append(float(rows[16]))
            DataResp.append(float(rows[17]))
            DataResp.append(float(rows[18]))
            DataResp.append(float(rows[20]))
            DataResp.append(float(rows[21]))

    DataCtypes = c_double * len(Data)
    DataRespCtypes = c_double * len(DataResp)
    examples = len(DataResp) / outputs
    DataStats = [examples * inputs, examples * outputs]
    DataStatsCtypes = c_double * len(DataStats)
    ModelCarac = [inputs, hiddenNeuron, hiddenLayers, outputs]
    ModelCaracCtypes = c_double * len(ModelCarac)
    WeightNum = ((inputs + 1) * ((hiddenNeuron + 1) - 1) + (
            (hiddenNeuron + 1) * ((hiddenNeuron + 1) - 1) * (hiddenLayers - 1)) + (hiddenNeuron + 1) * outputs)
    RandWeight = []
    for i in range(0, WeightNum):
        RandWeight.append(random.uniform(-1, 1))

    RandWeightCtypes = c_double * len(RandWeight)

    myDll.ClassificationMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double),
                                       c_int, c_double, POINTER(c_double)]
    myDll.ClassificationMC.restype = POINTER(c_double)
    WeightRes = myDll.ClassificationMC(DataCtypes(*Data), DataRespCtypes(*DataResp), DataStatsCtypes(*DataStats), ModelCaracCtypes(*ModelCarac), iterations, taux_app, RandWeightCtypes(*RandWeight))
    list_w = [WeightRes[i] for i in range(len(RandWeight))]
    return list_w

def predictRegressionMLP(w_list, PlayerData, ModelCarac):
       myDll = CDLL("./web/dll/mlplibreg.dll")
       myDll.runExempleMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double)]
       myDll.runExempleMC.restype = POINTER(c_double)
       ModelCaracCtypes = c_double * len(ModelCarac)

       count = 0
       TestData = [0.451, 7.34, 2.14, 1.34, 1.14, 2.62, 16.83]  # Ici le joueur ncaa a predire
       TestData = (c_double * len(TestData))(*TestData)
       PlayerData = (c_double * len(PlayerData))(*PlayerData)
       W = (c_double * len(w_list))(*w_list)
       res = myDll.runExempleMC(W, PlayerData, ModelCaracCtypes(*ModelCarac))  # Resultat pour chaque classe
       # k = 0
       # for i in res:
       #     if k > 6:
       #         exit()
       #     print(i)
       #     k += 1

       list_res = [res[i] for i in range(7)]
       return list_res
