#include <vector>
#include <random>
#include "Activation.h"
class Dense
{
public: // public:の位置変更
    Activation m_activation;
    std::vector<long double> bias;//バイアス
    std::vector<std::vector<long double>> neuron;//重み 
    std::vector<std::vector<long double>> last_data;  // NEW!
    std::vector<std::vector<long double>> grad_layer; // NEW! 重みの変化率
    std::vector<long double> grad_bias;               // NEW! バイアスの変化率

    // コンストラクタ
    //重みの初期値をユニット数のvectorを作成
    //ニューロンのニューロン数*入力数のvectorをvectorで作成してニューロンに格納
    Dense(int input_unit, int unit, std::string activation) : bias(unit),
        neuron(unit, std::vector<long double>(input_unit)),
        m_activation(activation)
    {

        double sigma = 0.05;
        if (activation == "relu")
            sigma = std::sqrt(2.0 / (double)input_unit);
        else if (activation == "sigmoid" || activation == "leaner")
            sigma = std::sqrt(1.0 / (double)input_unit);
        else
            sigma = 0.05;

        // 重みとバイアスを初期化
        std::random_device seed;
        //シードを作成して乱数作成機を作成
        std::mt19937 engine(seed());
        // 平均0、標準偏差sigmaの正規分布を生成
        std::normal_distribution<> generator(0.0, sigma);

        for (int i = 0; i < unit; ++i)
        {
            bias[i] = generator(engine);
            for (int j = 0; j < input_unit; ++j)
            {
                neuron[i][j] = generator(engine);
            }
        }
    }

    // forward関数、層全体の出力を順伝播を実行
    std::vector<std::vector<long double>> forward(std::vector<std::vector<long double>> &data)
    {
        //dataをforwardの引数なのでそれを一応履歴としてdataに保存している
        //classの中のlast_dataに
        last_data = data; // NEW!

        std::vector<std::vector<long double>> ans;

        // データごとに処理
        int index = 0; 
        //参照渡しでdataをiに代入している
        for (auto &i : data)
        {

            std::vector<long double> res;
            for (int j = 0; j < neuron.size(); ++j)
            {
                //ここでw1x+w1x+b
                long double t = 0;
                // 入力 * 重み
                for (int k = 0; k < neuron[j].size(); ++k)
                {
                    t += i[k] * neuron[j][k];
                }

                // バイアスの適用
                t -= bias[j];

                res.push_back(t);
            }

            ans.push_back(res);

            ++index;
        }

        //計算した値を活性化層に渡す
        ans = m_activation.forward(ans); // 活性化関数を適用

        //それを出力
        return ans;
    }

    std::vector<std::vector<long double>> backward(std::vector<std::vector<long double>> &data)
    {
        // 返すもの:dx
        // 返さないけど計算するもの:
        // dw, db (= 勾配)

        // まずは活性化関数を通す
        //現在のxに対して微分を行う
        //それぞれの活性化関数の微分の関数は定義されている
        data = m_activation.backward(data);
        //ここでdz/dxを計算している
        //重みを計算->活性化
        //だから活性化関数から微分してく


        // dxを計算
        std::vector<std::vector<long double>> ans;
        for (int i = 0; i < data.size(); ++i)
        {
            std::vector<long double> res;
            for (int j = 0; j < neuron[0].size(); ++j)
            {
                long double t = 0;
                for (int k = 0; k < neuron.size(); ++k)
                {
                    //z=wx+bの微分はwxだからそれを計算している
                    t += neuron[k][j] * data[i][k];
                }
                res.push_back(t);
            }
            ans.push_back(res);
        }
        //dxがどれだけ、入力に対して誤差を減らせたか

        // dwを計算(dw : ニューロンの勾配)
        grad_layer.clear();
        for (int i = 0; i < neuron.size(); ++i)
        {
            std::vector<long double> res;
            for (int j = 0; j < neuron[i].size(); ++j)
            {
                long double t = 0;
                for (int k = 0; k < data.size(); ++k)
                {
                    t += data[k][i] * last_data[k][j];
                }
                res.push_back(t);
            }
            grad_layer.push_back(res);
        }
        //dwがどれだけ、重みに対して誤差を減らせたか

        // dbを計算(db : バイアスの勾配)
        grad_bias.clear();
        for (int i = 0; i < bias.size(); ++i)
        {
            long double t = 0;
            for (int j = 0; j < data.size(); ++j)
            {
                t += data[j][i];
            }
            grad_bias.push_back(t);
        }
        return ans;
        //dbはどれだけ、バイアスに対して誤差を減らせたか
    }
};