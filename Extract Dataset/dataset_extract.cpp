// Demirel Smajovic
// 3IBD
// Extraction du dataset

#include "pch.h"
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

void printVector(std::vector<std::vector<std::string> > vectorData) {
	for (int i = 0; i < vectorData.size(); i++)
	{
		for (int j = 0; j < vectorData[i].size(); j++)
		{
			std::cout << vectorData[i][j] << " / ";
		}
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
			player.player_value = (double)(stod(vectorData[i][53]) / games);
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

int main()
{
	std::vector<playerData> vectorPlayer;
	std::vector<std::vector<std::string> > vectorData;
	vectorData = readCSV("players_data2017.csv");
	vectorPlayer = extractData(vectorData);
	//printVector(vectorData);
	return 0;
}
