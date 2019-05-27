#!/bin/bash                                                                                                                                                                                                 
echo "Création du MUltiNeuron.dll..."
g++ -Wall -pedantic -fPIC -std=c++1y -c -I Eigen/ MultiNeuron.cpp
g++ -shared -o MultiNeuron.dll MultiNeuron.o
echo "Fichier MUltiNeuron.dll créé"
echo "Fichier MultiNeuron.dll copié dans Assets/Plugins"
rm MultiNeuron.o
