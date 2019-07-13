import random
from ctypes import *
import numpy as np
import sys
import csv
import matplotlib.pyplot as plt

with open('errorLog.csv') as datasetContent:
    csv_result = csv.reader(datasetContent, delimiter=';')
    print(float("0.418216"))
    res = list(csv_result)
    res = [i for i in res[0]]
    y = np.arange(0, len(res))
    #print(y)
    print(res)

    plt.scatter(y, res, color="blue")

    plt.savefig("nomModel.png") #A CHANGER SUIVANT LE NOM DONNE AU MODEL
    plt.show() #A enlever
    plt.clf() #A enlever