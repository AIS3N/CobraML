import random
from ctypes import *
import numpy as np
import sys


X = np.random.random((500, 2)) * 2.0 - 1.0
Y = np.array([1 if abs(p[0]) <= 0.3 or abs(p[1]) <= 0.3 else -1 for p in X])

print (len(X)),
print ("<<<<<<<<")
print(X[499]),
print("<>>>><>>>>>>>><><")
print (len(Y))
if __name__ == "__main__":
    myDll = CDLL("/home/yassine/pmc_project/perceptron/MultiNeuron.dll")


    inputs = 2;
    hiddenNeuron = 3;
    hiddenLayers = 2;
    outputs = 2;


    Data = [0, 0, 1, 1, 0, 1, 1, 0]
    Data =(c_double * len(Data))(*Data)
    print(len(Data));
    DataResp = [-1, 1, -1, 1, 1, -1, 1, -1]
    examples = len(DataResp);
    DataResp =(c_double * len(DataResp))(*DataResp)
    DataStats = [examples * inputs, examples * outputs]
    DataStats =(c_double * len(DataStats))(*DataStats)
    ModelCarac = [inputs, hiddenNeuron, hiddenLayers, outputs]
    ModelCarac = (c_double * len(ModelCarac))(*ModelCarac)
    WeightNum = ((inputs + 1) * ((hiddenNeuron + 1) - 1) + ((hiddenNeuron + 1) * ((hiddenNeuron + 1) - 1) * (hiddenLayers - 1)) + (hiddenNeuron + 1) * outputs)
    RandWeight = []
    for i in range(0, WeightNum):
        RandWeight.append(random.uniform(-1, 1))
    RandWeight =(c_double * len(RandWeight))(*RandWeight)

    print(len(RandWeight))
    myDll.ClassificationMC.argtypes = [POINTER(c_double), ARRAY(c_double, len(DataResp)), ARRAY(c_double, len(DataStats)), ARRAY(c_double, len(ModelCarac)), c_int, c_double, ARRAY(c_double, len(RandWeight))]
    myDll.ClassificationMC.restype = POINTER(c_double)
    WeightRes = myDll.ClassificationMC(Data, DataResp, DataStats, ModelCarac, 5, 0.01, RandWeight)


    myDll.runExempleMC.argtypes = [POINTER(c_double), ARRAY(c_double, 2), ARRAY(c_double, len(ModelCarac))]
    myDll.runExempleMC.restype = POINTER(c_double)
    for x in np.arange(0, 1, 0.1):
        lignAffi = []
        for y in np.arange(1, 0, -0.1):
            TestData = [x, y]
            TestData = (c_double * len(TestData))(*TestData)
            res = myDll.runExempleMC(WeightRes, TestData, ModelCarac)
            res = [res[i] for i in range(outputs)]
            lignAffi.append(res.index(max(res)))
        for w in range(len(lignAffi)):
            print(lignAffi[w]),
        print("\n")

    list = [WeightRes[i] for i in range(len(RandWeight))]
    print(list)
    #print(res)
    #myDll.create_linear_model.argtypes = [c_int32]
    #myDll.create_linear_model.restype = c_void_p
    #toto = myDll.create_linear_model(2)
    #myDll.predict_regression.argtypes = [c_void_p, POINTER(ARRAY(c_double, 2)), c_int32]
    #myDll.predict_regression.restype = c_double
    #native_input = (c_double * 2)(*[0.0, 0.0])
    #rslt = myDll.predict_regression(toto, native_input, 2)
    #print(toto)
    #print(rslt)