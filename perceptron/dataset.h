#ifndef __DATASET_H_INCLUDED__
#define __DATASET_H_INCLUDED__

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <string>
#include <math.h> 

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

double* ToMLP(int mode);
#endif