#include "main.h"

double RandomFloat(double a, double b) {
    std::random_device rd;
    std::default_random_engine e(rd());
    std::uniform_real_distribution<> d(a, b);
    return d(e);
}

double getClass(double* arr, double outputs)
{
    double max = arr[0];
    double index = 0;
    for (int i = 1; i < outputs; i++)
    {
        if (arr[i] > max)
        {
            max = arr[i];
            index = i;
        }
    }
    return index;
}

int main(int argc, char* argv[]) {
    srand(static_cast<unsigned int>(time(0)));


    double examples = 250;
    double inputs = 2;
    double hiddensNeuron = 5;
    double hiddensLayers = 2;
    double outputs = 2;
    double *weights;

    double *datacross;
    datacross = new double[(int)(examples * 2)];
    for (int i = 0; i < examples * 2; i++)
        datacross[i] = RandomFloat(-1, 1);

    double *datacrossRes;
    datacrossRes = new double[(int)(examples * 2)];
    for (int i = 0; i < examples * 2; i += outputs){
        std::cout << "datacross[" << i << "] = " << datacross[i] << " AND abs(datacross[" << i << "]) = " << fabs(datacross[i]) << "\n";
        std::cout << "datacross[" << i + 1 << "] = " << datacross[i + 1] << "AND abs(datacross[" << i + 1 << "]) = " << fabs(datacross[i + 1]) << "\n";
        if (fabs(datacross[i]) < 0.3 || fabs(datacross[i + 1]) < 0.3) {
            datacrossRes[i] = 1;
            datacrossRes[i + 1] = -1;
            std::cout << "huhu\n";
        }
        else {
            std::cout << "hehe\n";
            datacrossRes[i] = -1;
            datacrossRes[i + 1] = 1;
        }
    }

    auto data = new double[(int)(examples * inputs)] {-1, -1, 0, 1, 1, 1, 1, 0, 0.3, 0.3, 0.7, 0.7, 0.7, 0.3, 0.3, 0.7};
    auto dataResp = new double[(int)(examples * outputs)] {1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1,1, -1, 1};

    auto totalWeightUnit = (int)((inputs + 1) * ((hiddensNeuron + 1) - 1) + ((hiddensNeuron + 1) * ((hiddensNeuron + 1) - 1) * (hiddensLayers - 1)) + (hiddensNeuron + 1) * outputs) + 1;
    weights = new double[totalWeightUnit];

    for (int i = 0; i < totalWeightUnit; i++)
        weights[i] = RandomFloat(-1, 1);

    int i = 0;
    auto dataArr = new double[2] {examples * inputs, examples * outputs};
    auto dataS = new double[4] {inputs, hiddensNeuron, hiddensLayers, outputs};


    weights = ClassificationMC(datacross, datacrossRes, dataArr, dataS, 1000, 0.01, weights);


    sf::RenderWindow window(sf::VideoMode(1000, 1000), "Croix");
    sf::CircleShape shape(1.f);
    shape.setFillColor(sf::Color::Green);

    for (double i = -1; i < 1; i += 0.002){
        for (double j = -1; j > 1; j += 0.002){
            double *nInputs = new double[2]{i, j};
            double *resp = runExempleMC(weights, nInputs, dataS);
            double ind = getClass(resp, outputs);
            shape.setPosition(i + 1 * 500, j + 1 * 500);
            if (ind == 0)
            {
                window.draw(shape);
                window.display();
            }
        }
    }
    





    /*XoR

    double examples = 56;
    double inputs = 2;
    double hiddensNeuron = 3;
    double hiddensLayers = 3;
    double outputs = 2;
    double *weights;
    auto data = new double[(int)(examples * inputs)] {0.459569091796875, 0.487924575805664, -0.880964660644531, -0.905344009399414, 0.688102645874023, 0.616840972900391, -0.56453369140625, -0.741268615722656, -0.775487670898438, -0.606492652893066, 0.746700897216797, 0.769196472167969, -0.652431106567383, -0.776427612304687, 0.822878723144531, 0.505504150390625, -0.517655029296875, -0.887764434814453, -0.904403991699219, -0.676810531616211, 0.775999984741211, 0.651999969482422, -0.652431106567383, -0.893624267578125, 0.688102645874023, 0.499644317626953, 0.565046081542969, 0.786775970458984, 0.916636047363281, 0.646140060424805, -0.670010681152344, -0.477576370239258, -0.423897705078125, -0.747128524780273, -0.593832855224609, -0.624072074890137, 0.670523071289063, 0.91569221496582, 0.436129760742188, 0.716458053588867, -0.8, -0.8, 0.8, 0.8, 0.326160850524902, -0.571333656311035, 0.830106353759766, -0.454136962890625, 0.548834609985352, -0.459996795654297, -0.553374557495117, 0.905654754638672, 0.884000015258789, -0.899484252929687, 0.724629592895508, -0.588913040161133, 0.736349029541016, -0.911203765869141, 0.437497749328613, -0.530314826965332, -0.559234390258789, 0.630242691040039, -0.664711456298828, 0.735719604492188, -0.617832641601562, 0.436868286132812, -0.764328460693359, 0.431008453369141, 0.308581314086914, -0.864325103759766, -0.488916473388672, 0.436868286132812, 0.560554084777832, -0.612352409362793, -0.828786773681641, 0.624382934570312, 0.865265502929688, -0.624072074890137, 0.666031112670898, -0.717829360961914, -0.916684112548828, 0.483746948242188, -0.676430892944336, 0.565784606933594, -0.395159149169922, 0.893935089111328, 0.548834609985352, -0.782287445068359, 0.39647876739502, -0.723689117431641, 0.460937080383301, -0.917063598632813, -0.36, 0.724000015258789, -0.341265487670898, 0.448587799072266, 0.67189094543457, -0.442417335510254, -0.50063591003418, 0.75915901184082, 0.607432861328125, -0.911203765869141, -0.899104614257813, 0.776738433837891, -0.787767791748047, 0.817757263183594, -0.676430892944336, 0.888075256347656, 0.8, -0.8, -0.891999969482422, 0.891999969482422};
    auto dataResp = new double[(int)(examples * outputs)] {1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1};

    auto totalWeightUnit = (int)((inputs + 1) * ((hiddensNeuron + 1) - 1) + ((hiddensNeuron + 1) * ((hiddensNeuron + 1) - 1) * (hiddensLayers - 1)) + (hiddensNeuron + 1) * outputs) + 1;
    weights = new double[totalWeightUnit];

    for (int i = 0; i < totalWeightUnit; i++)
        weights[i] = RandomFloat(-1, 1);

    auto dataArr = new double[2] {examples * inputs, examples * outputs};
    auto dataS = new double[4] {inputs, hiddensNeuron, hiddensLayers, outputs};



    weights = ClassificationMC(data, dataResp, dataArr, dataS, 1000, 0.1, weights);
    for (double i = -1; i < 1; i += 0.05){
        for (double j = 1; j > -1; j += -0.05){
            double *nInputs = new double[2]{i, j};
            double *resp = runExempleMC(weights, nInputs, dataS);
            std::cout << getClass(resp, outputs) << " ";
        }
        std::cout << "\n";
    }

    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_SINGLE);
    glutInitWindowSize(1000, 1000);
    glutInitWindowPosition(0,0);
    glutCreateWindow("OpenGL - First window demo");
    glutDisplayFunc(renderFunction);
    glutMainLoop();
    return 0;
    */

    /* LINEAIRE SIMPLE

    double examples = 3;
    double inputs = 2;
    double hiddensNeuron = 2;
    double hiddensLayers = 2;
    double outputs = 2;
    double *weights;
    auto data = new double[(int)(examples * inputs)] {-1, -1, 0, 1, 1, 1};
    auto dataResp = new double[(int)(examples * outputs)] {1, -1, -1, 1, -1, 1};

    auto totalWeightUnit = (int)((inputs + 1) * ((hiddensNeuron + 1) - 1) + ((hiddensNeuron + 1) * ((hiddensNeuron + 1) - 1) * (hiddensLayers - 1)) + (hiddensNeuron + 1) * outputs) + 1;
    weights = new double[totalWeightUnit];

    for (int i = 0; i < totalWeightUnit; i++)
        weights[i] = RandomFloat(-1, 1);

    int i = 0;
    auto dataArr = new double[2] {examples * inputs, examples * outputs};
    auto dataS = new double[4] {inputs, hiddensNeuron, hiddensLayers, outputs};



    weights = ClassificationMC(data, dataResp, dataArr, dataS, 10000, 0.01, weights);
    for (double i = -1; i < 1; i += 0.05){
        for (double j = 1; j > -1; j += -0.05){
            double *nInputs = new double[2]{i, j};
            double *resp = runExempleMC(weights, nInputs, dataS);
            std::cout << getClass(resp, outputs) << " ";
        }
        std::cout << "\n";
    }

     */
    return 0;
}