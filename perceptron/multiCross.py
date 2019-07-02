import random
from ctypes import *
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    myDll = CDLL("/home/yassine/pmc_project/perceptron/MultiNeuron.dll")

    inputs = 2
    hiddenNeuron = 30
    hiddenLayers = 3
    outputs = 3

    Data = np.random.random((1000, 2)) * 2.0 - 1.0
    DataResp = np.array([[1, -1, -1] if abs(p[0] % 0.5) <= 0.25 and abs(p[1] % 0.5) > 0.25 else [-1, 1, -1] if abs(p[0] % 0.5) > 0.25 and abs(p[1] % 0.5) <= 0.25 else [-1, -1, 1] for p in Data])

    Data = Data.ravel()
    DataResp = DataResp.ravel()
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
                                       1200, 0.0004, RandWeightCtypes(*RandWeight))

    myDll.runExempleMC.argtypes = [POINTER(c_double), POINTER(c_double), POINTER(c_double)]
    myDll.runExempleMC.restype = POINTER(c_double)


    for x in np.arange(-1, 1, 0.04):
        lignAffi = []
        for y in np.arange(1, -1, -0.04):
            TestData = [x, y]
            TestData = (c_double * len(TestData))(*TestData)
            res = myDll.runExempleMC(WeightRes, TestData, ModelCaracCtypes(*ModelCarac))
            if res[0] > res[1] and res[0] > res[2]:
                plt.scatter(x, y, color='red')
            elif res[1] > res[2]:
                plt.scatter(x, y, color='blue')
            else:
                plt.scatter(x, y, color='yellow')

    plt.show()
    plt.clf()
