import random
from ctypes import *
import numpy as np
import sys
import csv

if __name__ == "__main__":
    myDll = CDLL("/Users/jyassine/mlProject/perceptron/MultiNeuron.dll")

    inputs = 8 #Inputs a modifier si changement du nombre de stats
    hiddenNeuron = 32
    hiddenLayers = 4
    outputs = 5 #Actuellement 5 classes
    Data = []
    DataResp = []
    with open('players_data2017.csv') as datasetContent: 
        csv_result = csv.reader(datasetContent, delimiter=',')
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
    WeightRes = myDll.ClassificationMC(DataCtypes(*Data), DataRespCtypes(*DataResp),
                                       DataStatsCtypes(*DataStats), ModelCaracCtypes(*ModelCarac),
                                       5000, 0.001, RandWeightCtypes(*RandWeight))
    
    myDll.runExempleMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double)]
    myDll.runExempleMC.restype = POINTER(c_double)
    count = 0
    TestData = [68, 5.97, 0.5634, 1.23, 0.5634, 0.11, 0.34, 0.35] #Ici le joueur a tester
    TestData = (c_double * len(TestData))(*TestData)
    res = myDll.runExempleMC(WeightRes, TestData, ModelCaracCtypes(*ModelCarac)) #Resultat pour chaque classe
