from ctypes import *
import numpy as np
import sys
import csv

def trainMLP():
    myDll = CDLL("./dll/mlp.dll")

    inputs = 2
    hiddenNeuron = 3
    hiddenLayers = 2
    outputs = 2
    inputs = 8 #Inputs a modifier si changement du nombre de stats
    hiddenNeuron = 32
    hiddenLayers = 4
    outputs = 5 #Actuellement 5 classes
    Data = []
    DataResp = []
    with open('../data/players2017.csv') as datasetContent:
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

    Data = [0, 0, 1, 1, 0, 1, 1, 0]
    DataCtypes = c_double * len(Data)
    DataResp = [-1, 1, -1, 1, 1, -1, 1, -1]
    DataRespCtypes = c_double * len(DataResp)
    examples = len(DataResp) / outputs
    print(examples)
    print(len(Data) / inputs)
    print(len(DataResp) / outputs)
    DataStats = [examples * inputs, examples * outputs]
    DataStatsCtypes = c_double * len(DataStats)
    ModelCarac = [inputs, hiddenNeuron, hiddenLayers, outputs]
    myDll.ClassificationMC.restype = POINTER(c_double)
    WeightRes = myDll.ClassificationMC(DataCtypes(*Data), DataRespCtypes(*DataResp),
                                       DataStatsCtypes(*DataStats), ModelCaracCtypes(*ModelCarac),
                                       5000, 0.001, RandWeightCtypes(*RandWeight))
    return WeightRes


def predictMLP():
    myDll.runExempleMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double)]
    myDll.runExempleMC.restype = POINTER(c_double)


    for x in np.arange(0, 1, 0.1):
        lignAffi = []
        for y in np.arange(1, 0, -0.1):
            TestData = [x, y]
            TestData = (c_double * len(TestData))(*TestData)
            res = myDll.runExempleMC(WeightRes, TestData, ModelCaracCtypes(*ModelCarac))
            res = [res[i] for i in range(outputs)]
            lignAffi.append(res.index(max(res)))
        for w in range(len(lignAffi)):
            print(lignAffi[w]),
        print("\n")

    list = [WeightRes[i] for i in range(len(RandWeight))]
    print(list)
    count = 0
    TestData = [68, 5.97, 0.5634, 1.23, 0.5634, 0.11, 0.34, 0.35] #Ici le joueur a tester
    TestData = (c_double * len(TestData))(*TestData)
    res = myDll.runExempleMC(WeightRes, TestData, ModelCaracCtypes(*ModelCarac)) #Resultat pour chaque classe
    return res
