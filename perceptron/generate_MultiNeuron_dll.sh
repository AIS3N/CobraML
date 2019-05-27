#!/bin/bash                                                                                                                                                                                                 
echo "Création du MUltiNeuron.dll..."
g++ -Wall -pedantic -fPIC -std=c++1y -c -I MultiNeuron.cpp
g++ -shared -o MultiNeuron.dll MultiNeuron.o
echo "Fichier MUltiNeuron.dll créé"
rm MultiNeuron.o
