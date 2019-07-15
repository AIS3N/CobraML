import random
from ctypes import *
import numpy as np
import sys
import csv
import matplotlib.pyplot as plt

def MLPAccuracy(model_name):
    with open('./errorLog.csv') as datasetContent:
        csv_result = csv.reader(datasetContent, delimiter=';')
        res = list(csv_result)
        res = [i for i in res[0]]
        y = np.arange(0, len(res))
        #print(y)
        print(res[-1])

        plt.scatter(y, res, color="blue")

        plt.savefig("./web/templates/images/"+model_name+".png")
        return res[-1]
