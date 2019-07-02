import random
from ctypes import *
import numpy as np
import matplotlib.pyplot as plt
import sys

if __name__ == "__main__":
    myDll = CDLL("/home/yassine/pmc_project/perceptron/MultiNeuron.dll")

    inputs = 2
    hiddenNeuron = 2
    hiddenLayers = 1
    outputs = 2

    Data = np.concatenate([np.random.random((50,2)) * 0.9 + np.array([1, 1]), np.random.random((50,2)) * 0.9 + np.array([2, 2])])
    DataResp = np.concatenate([np.ones((50, 2)), np.ones((50, 2)) * -1.0])
    Data = Data.ravel()
    DataCtypes = c_double * len(Data)
    DataResp = DataResp.ravel()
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


    for x in np.arange(-1, 1, 0.04):
        lignAffi = []
        for y in np.arange(1, -1, -0.04):
            TestData = [x, y]
            TestData = (c_double * len(TestData))(*TestData)
            res = myDll.runExempleMC(WeightRes, TestData, ModelCaracCtypes(*ModelCarac))
            if res[0] > res[1]:
                plt.scatter(x, y, color='red')
            else:
                plt.scatter(x, y, color='blue')

    plt.show()
    plt.clf()