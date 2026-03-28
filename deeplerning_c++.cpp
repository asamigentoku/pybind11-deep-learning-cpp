#include <iostream>
#include <vector>
#include <cmath>
using namespace std;

//sigmaoid関数
vector<vector<long double>>sigmoid(vector<vector<long double>> &x)
{
    vector<vector<long double>> res;

    for (auto batch : x)
    {
        // バッチごとに処理
        vector<long double> t;
        for (auto i : batch)
        {
            t.push_back(1.0 / (1.0 + exp(-i)));
        }
        res.push_back(t);
    }

    return res;
}

//relu関数
vector<vector<long double>>relu(vector<vector<long double>> &x)
{
    vector<vector<long double>> res;

    for (auto batch : x)
    {
        // バッチごとに処理
        vector<long double> t;
        for (long double i : batch)
        {
            t.push_back((i >= 0) * i);
        }
        res.push_back(t);
    }
    return res;
}

//softmax関数
vector<vector<long double>>softmax(vector<vector<long double>> &x)
{
    vector<vector<long double>> res;

    for (auto batch : x)
    {
        // バッチごとに処理
        vector<long double> t;
        long double c = *max_element(batch.begin(), batch.end());
        long double sum = 0;
        for (long double i : batch)
        {
            sum += exp(i - c);
        }
        for (long double i : batch)
        {
            t.push_back(exp(i - c) / sum);
        }
        res.push_back(t);
    }
    return res;
}

vector<vector<long double>>forward(vector<vector<long double>> &x)
{
    if (m_name == "sigmoid") return sigmoid(x);
    else if (m_name == "relu") return relu(x);
    else if (m_name == "softmax") return softmax(x);
    else return x;
}


int main(){

}