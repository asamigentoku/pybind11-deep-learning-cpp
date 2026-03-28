#include <iostream>
#include <vector>
#include <Model.h>
using namespace std;

int main()
{
    Model model(2);
    //中間層に32個のニューロン
    model.AddDenseLayer(32, "sigmoid");
    //出力層に1個のニューロン
    model.AddDenseLayer(1, "linear");

    std::vector<std::vector<long double>> x = {
        {3, 7},
        {1, 5},
        {4, 3},
        {7, 9}};

    std::vector<std::vector<long double>> y = {
        {10},
        {6},
        {7},
        {16}};

    auto t = model.predict(x);

    for (auto i : t)
    {
        for (auto j : i)
            std::cout << j << " ";
        std::cout << std::endl;
    }

    //バッジ数がデータをどのくらいに分けて処理を行うか
    //"mse"は二乗和誤差、"cen"は交差エントロピー誤差、評価関数を決める
    auto history = model.fit(1000, 0.1, x, y, 4, "mse");

    t = model.predict(x);

    std::cout << std::endl;

    for (auto i : t)
    {
        for (auto j : i)
            std::cout << j << " ";
        std::cout << std::endl;
    }
}