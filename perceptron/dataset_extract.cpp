// Demirel Smajovic
// 3IBD
// Extraction du dataset

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <filesystem>

struct playerData
{
	int ID;
	std::string name;
	std::string	pos;
	int			g;
	double		pts;
	double		ast;
	double		reb;
	double		stl;
	double		blk;
	double		tov;
	double		fgp;
	double		player_value;
};

struct dataParam
{
	int params;
	int examples;
};

void printVector(std::vector<std::vector<std::string> > vectorData) {
	for (int i = 0; i < vectorData.size(); i++)
	{
		for (int j = 0; j < vectorData[i].size(); j++)
		{
			std::cout << vectorData[i][j] << " ";
		}
		std::cout << "\n";
	}
}

void printPlayerVector(std::vector<playerData> playerData) {
	for (int i = 0; i < playerData.size(); i++)
	{
		std::cout << playerData[i].name << " ";
		std::cout << playerData[i].pos << " ";
		std::cout << playerData[i].g << " ";
		std::cout << playerData[i].pts << " ";
		std::cout << playerData[i].ast << " ";
		std::cout << playerData[i].reb << " ";
		std::cout << playerData[i].stl << " ";
		std::cout << playerData[i].blk << " ";
		std::cout << playerData[i].tov << " ";
		std::cout << playerData[i].fgp << " ";
		std::cout << playerData[i].player_value << " ";
		std::cout << "\n";
	}
}

float getPtsPerGame(int g, int pts) {
	float res = pts / g;
	return res;
}

std::vector<playerData> extractData(std::vector<std::vector<std::string> > vectorData) {
	std::vector<playerData> vectorPlayer;
	playerData player;
	int games = 0;

	for (int i = 0; i < vectorData.size(); i++)
	{
		games = stoi(vectorData[i][6]);
		if (games != 0) {
			player.name = vectorData[i][2];
			player.pos = vectorData[i][3];
			player.g = std::stoi(vectorData[i][6]);
			player.pts = (double)(stod(vectorData[i][52]) / games);
			player.ast = (double)(stod(vectorData[i][47]) / games);
			player.reb = (double)(stod(vectorData[i][46]) / games);
			player.stl = (double)(stod(vectorData[i][48]) / games);
			player.blk = (double)(stod(vectorData[i][49]) / games);
			player.tov = (double)(stod(vectorData[i][50]) / games);
			player.player_value = floor((double)(stod(vectorData[i][53]) / 4));
			if (vectorData[i][33] != "")
				player.fgp = (double)(stod(vectorData[i][33]));
			else
				player.fgp = 0;
			vectorPlayer.push_back(player);
		}
	}
	return vectorPlayer;
}

std::vector<std::vector<std::string> > readCSV(std::string file) {
	std::string line;
	std::ifstream sFile;
	std::vector<std::vector<std::string> > vectorData;
	sFile.open("./players_data2017.csv");
	if (sFile.is_open()) {
		//std::cout << "File opened" << std::endl;
		while (std::getline(sFile, line)) {
			std::string line_value;
			std::vector<std::string> line_values;
			std::stringstream ss(line);

			while (std::getline(ss, line_value, ',')) {
				line_values.push_back(line_value);
			}
			vectorData.emplace_back(line_values);
		}
	}
	return vectorData;
}

double *inputReturn(std::vector<playerData> data, dataParam dataparams) {
	static const int inputs_size = 8 * 135; // à modif avec dataparams
	double *inputs = new double[inputs_size];
	int count = 0;
	//std::cout <<  "Data Size:" << data.size() << std::endl;
	for (int i = 0; i < data.size(); i++) {
		   inputs[count++] = data[i].g;
		   inputs[count++] = data[i].pts;
		   inputs[count++] = data[i].ast;
		   inputs[count++] = data[i].reb;
		   inputs[count++] = data[i].stl;
		   inputs[count++] = data[i].blk;
		   inputs[count++] = data[i].tov;
		   inputs[count++] = data[i].fgp;
	}
	std::cout << "Input ToMLP:" << std::endl;
	for (int i = 0; i < inputs_size; i++) {
		std::cout << inputs[i] << std::endl;
	}
	return inputs;
}

double *outputReturn(std::vector<playerData> data, dataParam dataparams) {
	static const int outputs_size = 5 * 135;
	static double outputs[outputs_size];
	int count = 0;
	for (int i = 0; i < data.size(); i++) {
		for (int n = 1; n < 6; n++) {
			if (n == data[i].player_value)
				outputs[count++] = 1;
			else 
				outputs[count++] = -1;
		}
	}
	//std::cout << "Ouput :" << std::endl;
	//for (int i = 0; i < outputs_size; i++) {
	//	std::cout << outputs[i] << std::endl;
	//}
	return outputs;
}

void printDoubleArr(double *arr, int size) {
	for (int i = 0; i < size; i++) {
		std::cout << arr[i] << ",";
	}
}

double* ToMLP(int mode)
{
	double *outputs;
	dataParam dataparam;
	dataparam.examples = 116;
	dataparam.params = 8;
	std::vector<playerData> vectorPlayer;
	std::vector<std::vector<std::string> > vectorData;
	vectorData = readCSV("players_data2017.csv");
	vectorPlayer = extractData(vectorData);
	int size = dataparam.params * vectorPlayer.size();
	if (mode == 1)
		return inputReturn(vectorPlayer, dataparam);
	else if (mode == 2)
		return outputReturn(vectorPlayer, dataparam);
	return outputs;
}
