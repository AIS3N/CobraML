import random
from ctypes import *
import numpy as np
import sys

if __name__ == "__main__":
    myDll = CDLL("/home/yassine/pmc_project/perceptron/MultiNeuron.dll")

    inputs = 2
    hiddenNeuron = 3
    hiddenLayers = 2
    outputs = 2

    Data = [0, 0, 1, 1, 0, 1, 1, 0]
    DataCtypes = c_double * len(Data)
    DataResp = [-1, 1, -1, 1, 1, -1, 1, -1]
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
                                       5000, 0.01, RandWeightCtypes(*RandWeight))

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
