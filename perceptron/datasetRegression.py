import random
from ctypes import *
import numpy as np
import sys
import csv

if __name__ == "__main__":
    myDll = CDLL("/home/yassine/pmc_project/perceptron/MultiNeuronNoTanh.dll")

    inputs = 7  # Inputs a modifier si changement du nombre de stats
    hiddenNeuron = 16
    hiddenLayers = 4
    outputs = 7 # Idem
    Data = []
    DataResp = []
    with open('draftedncaa2017.csv') as datasetContent:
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

    with open('nbadrafted2017.csv') as datasetContent:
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
    WeightRes = myDll.ClassificationMC(DataCtypes(*Data), DataRespCtypes(*DataResp),
                                       DataStatsCtypes(*DataStats), ModelCaracCtypes(*ModelCarac),
                                       1000, 0.0001, RandWeightCtypes(*RandWeight))

    myDll.runExempleMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double)]
    myDll.runExempleMC.restype = POINTER(c_double)
    count = 0
    TestData = [0.451, 7.34, 2.14, 1.34, 1.14, 2.62, 16.83]  # Ici le joueur ncaa a predire
    TestData = (c_double * len(TestData))(*TestData)
    res = myDll.runExempleMC(WeightRes, TestData, ModelCaracCtypes(*ModelCarac))  # Resultat pour chaque classe
    k = 0
    for i in res:
        if k > 6:
            exit()
        print(i)
        k += 1