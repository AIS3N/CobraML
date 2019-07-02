import random
from ctypes import *
import numpy as np
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

if __name__ == "__main__":
    myDll = CDLL("/home/yassine/pmc_project/perceptron/MultiNeuron.dll")

    inputs = 2
    hiddenNeuron = 3
    hiddenLayers = 1
    outputs = 1

    Data = [0.5, 0, 0, 0.5, 0.5, 0.5, 0, 0]
    DataCtypes = c_double * len(Data)
    DataResp = [1, 0.5, -1, -0.5]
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
    fig = plt.figure()
    ax = Axes3D(fig)
    for x in np.arange(-1, 1, 0.05):
        for y in np.arange(-1, 1, 0.05):
            TestData = [x, y]
            TestData = (c_double * len(TestData))(*TestData)
            res = myDll.runExempleMC(WeightRes, TestData, ModelCaracCtypes(*ModelCarac))
            ax.scatter(x, y, res[0])

    plt.show()
    plt.clf()
