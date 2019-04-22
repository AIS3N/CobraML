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

double PG(playerData player) {
	double value;
	value = (0.5 * player.pts + 0.4 * player.ast + 0.1 * player.reb + 0.3 * player.stl + 0.2 * player.blk - 0.3 * player.tov - 0.2 * player.fgp);
	return value;
}

double SG(playerData player) {
	double value;
	value = (0.6 * player.pts + 0.3 * player.ast + 0.1 * player.reb + 0.3 * player.stl + 0.2 * player.blk - 0.2 * player.tov - 0.3 * player.fgp);
	return value;
}

double C(playerData player) {
	double value;
	value = (0.5 * player.pts + 0.2 * player.ast + 0.3 * player.reb + 0.2 * player.stl + 0.3 * player.blk - 0.2 * player.tov - 0.1 * player.fgp);
	return value;
}

double SF(playerData player) {
	double value;
	value = (0.5 * player.pts + 0.2 * player.ast + 0.3* player.reb + 0.2 * player.stl + 0.3 * player.blk - 0.2 * player.tov - 0.1 * player.fgp);
	return value;
}

void printVector(std::vector<std::vector<std::string> > vectorData) {
	for (int i = 0; i < vectorData.size(); i++)
	{
		for (int j = 0; j < vectorData[i].size(); j++)
		{
			std::cout << vectorData[i][j];
		}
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
			if (vectorData[i][33] != "")
				player.fgp = (double)(stod(vectorData[i][33]));
			else
				player.fgp = 0;
			if (player.pos == "PG")
				player.player_value = PG(player);
			else if (player.pos == "SG")
				player.player_value = SG(player);
			else if (player.pos == "SF")
				player.player_value = SF(player);
			else if (player.pos == "PF")
				player.player_value = C(player);
			else if (player.pos == "C")
				player.player_value = C(player);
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
	return 0;
}
