#include <iostream>
#include <vector>
#include <cmath>
#include <random> 
using namespace std;

//yは予測データ、tは正解データ,逆になっているの
//二乗和誤差
long double mean_squared_error(std::vector<std::vector<long double>> &y, std::vector<std::vector<long double>> &t)
{
    long double res = 0;
    for (int i = 0; i < y.size(); ++i)
    {
        long double sum = 0;
        for (int j = 0; j < y[0].size(); ++j)
        {
            sum += (y[i][j] - t[i][j]) * (y[i][j] - t[i][j]);
        }

        sum /= 2 * y.size();
        res += sum;
    }

    return res;
}

//交差エントロピー誤差
long double mean_cross_entropy_error(std::vector<std::vector<long double>> &y, std::vector<std::vector<long double>> &t)
{
    long double res = 0;
    for (int i = 0; i < y.size(); ++i)
    {
        long double sum = 0;
        long double delta = 1e-7;
        for (int j = 0; j < y[0].size(); ++j)
        {
            // y[i][j]が0だとバグが起きるのでdeltaを加算して計算
            sum += t[i][j] * std::log(y[i][j] + delta);
        }
        sum *= -1;
        res += sum;
    }
    return res / y.size();
}

// NEW!
std::vector<std::vector<long double>> mean_squared_error_back(std::vector<std::vector<long double>> absolute_error)
{
    return absolute_error; // 本だとこっち

    // 僕の思う二乗和誤差の逆伝播
    std::vector<std::vector<long double>> res;

    for (int i = 0; i < absolute_error.size(); ++i)
    {
        std::vector<long double> t;
        for (int j = 0; j < absolute_error[i].size(); ++j)
        {
            t.push_back(2 * abs(absolute_error[i][j]));
        }
        res.push_back(t);
    }

    return res;
}

// NEW!
std::vector<std::vector<long double>> mean_cross_entropy_error_back(std::vector<std::vector<long double>> error)
{
    return error;
}

class Activation
{
    /* sigmoid関数の定義 */
    std::vector<std::vector<long double>> sigmoid(std::vector<std::vector<long double>> &x)
    {
        std::vector<std::vector<long double>> res;

        for (auto batch : x)
        {
            // バッチごとに処理
            std::vector<long double> t;
            for (auto i : batch)
            {
                t.push_back(1.0 / (1.0 + exp(-i)));
            }
            res.push_back(t);
        }

        last_data = res; // NEW!

        return res;
    }

    /* relu関数の定義 */
    std::vector<std::vector<long double>> relu(std::vector<std::vector<long double>> &x)
    {
        std::vector<std::vector<long double>> res;

        for (auto batch : x)
        {
            // バッチごとに処理
            std::vector<long double> t;
            for (long double i : batch)
            {
                t.push_back((i >= 0) * i);
            }
            res.push_back(t);
        }
        return res;
    }

    /* softmax関数の定義 */
    std::vector<std::vector<long double>> softmax(std::vector<std::vector<long double>> &x)
    {
        std::vector<std::vector<long double>> res;

        for (auto batch : x)
        {
            // バッチごとに処理
            std::vector<long double> t;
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

    // NEW!
    std::vector<std::vector<long double>> relu_back(std::vector<std::vector<long double>> &x)
    {
        std::vector<std::vector<long double>> res = x;

        // 対応する最後に受け取った入力が0未満なら0、そうでないのならxをそのまま
        for (int i = 0; i < x.size(); ++i)
        {
            for (int j = 0; j < x[i].size(); ++j)
            {
                if (last_data[i][j] < 0) res[i][j] = 0;
            }
        }

        return res;
    }

    // NEW!
    std::vector<std::vector<long double>> sigmoid_back(std::vector<std::vector<long double>> &x)
    {
        std::vector<std::vector<long double>> res;

        for (int i = 0; i < x.size(); ++i)
        {
            std::vector<long double> t;
            for (int j = 0; j < x[i].size(); ++j)
            {
                t.push_back(x[i][j] * (1 - last_data[i][j]) * last_data[i][j]);
            }
            res.push_back(t);
        }

        return res;
    }

    // NEW!
    std::vector<std::vector<long double>> softmax_back(std::vector<std::vector<long double>> &x)
    {
        return x;
    }

    std::string m_name;
    std::vector<std::vector<long double>> last_data; // NEW!

public:
    Activation();
    Activation(std::string name) : m_name(name) {}
    /* forward関数の定義 */
    std::vector<std::vector<long double>> forward(std::vector<std::vector<long double>> &x)
    {
        last_data = x; // NEW!
        if (m_name == "sigmoid")
            return sigmoid(x);
        else if (m_name == "relu")
            return relu(x);
        else if (m_name == "softmax")
            return softmax(x);
        else
            return x;
    }

    // NEW!
    std::vector<std::vector<long double>> backward(std::vector<std::vector<long double>> &x)
    {
        if (m_name == "sigmoid")
            return sigmoid_back(x);
        else if (m_name == "softmax")
            return softmax_back(x);
        if (m_name == "relu")
            return relu_back(x);
        else
            return x;
    }
};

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

    // forward関数
    std::vector<std::vector<long double>> forward(std::vector<std::vector<long double>> &data)
    {
        last_data = data; // NEW!

        std::vector<std::vector<long double>> ans;

        // データごとに処理
        for (int index = 0; auto &i : data)
        {

            std::vector<long double> res;
            for (int j = 0; j < neuron.size(); ++j)
            {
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

        ans = m_activation.forward(ans); // 活性化関数を適用

        return ans;
    }

    std::vector<std::vector<long double>> backward(std::vector<std::vector<long double>> &data)
    {
        // 返すもの:dx
        // 返さないけど計算するもの:
        // dw, db (= 勾配)

        // まずは活性化関数を通す
        data = m_activation.backward(data);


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
                    t += neuron[k][j] * data[i][k];
                }
                res.push_back(t);
            }
            ans.push_back(res);
        }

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
    }
};

class Model
{
private:
    int m_input_size, m_output_size;
    std::vector<Dense> model;
    std::vector<std::vector<long double>> diff_error; // NEW!

    std::string m_loss;

    long double caluculate_loss(std::vector<std::vector<long double>> &batch_x, std::vector<std::vector<long double>> &batch_y)
    {
        // cen:考査エントロピー誤差
        // mse:二乗和誤差
        std::vector<std::vector<long double>> t = predict(batch_x);
        if (m_loss == "cen")
            return mean_cross_entropy_error(t, batch_y);
        return mean_squared_error(t, batch_y);
    }

    // NEW! ここで逆伝播を行うss
    void backward()
    {
        std::vector<std::vector<long double>> data;

        // 同じだけど明示的に
        if (m_loss == "mse")
            data = mean_squared_error_back(diff_error);
        else
            data = mean_cross_entropy_error_back(diff_error);


        // forwardとは順番が逆なのに注意!
        for (int i = model.size() - 1; i >= 0; --i)
        {
            data = model[i].backward(data);
        }
    }

    std::vector<std::vector<long double>> numerical_gradient_layer(std::vector<std::vector<long double>> &batch_x, std::vector<std::vector<long double>> &batch_y, int index)
    {
        // index:微分対象のレイヤー

        long double h = 1e-4;
        std::vector<std::vector<long double>> grad(model[index].neuron.size(), std::vector<long double>(model[index].neuron[0].size()));
        for (int i = 0; i < grad.size(); ++i)
        {
            for (int j = 0; j < grad[i].size(); ++j)
            {
                long double tmp = model[index].neuron[i][j];

                model[index].neuron[i][j] = tmp + h;                  // 1
                long double fxh1 = caluculate_loss(batch_x, batch_y); // 2

                model[index].neuron[i][j] = tmp - h;                  // 3
                long double fxh2 = caluculate_loss(batch_x, batch_y); // 4

                grad[i][j] = (fxh1 - fxh2) / (2 * h); // 5
                model[index].neuron[i][j] = tmp;
            }
        }

        return grad;
    }

    std::vector<long double> numerical_gradient_bias(std::vector<std::vector<long double>> &batch_x, std::vector<std::vector<long double>> &batch_y, int index)
    {
        long double h = 1e-4;
        std::vector<long double> grad(model[index].bias.size());
        for (int i = 0; i < grad.size(); ++i)
        {
            long double tmp = model[index].bias[i];

            model[index].bias[i] = tmp + h;                       // 1
            long double fxh1 = caluculate_loss(batch_x, batch_y); // 2

            model[index].bias[i] = tmp - h;                       // 3
            long double fxh2 = caluculate_loss(batch_x, batch_y); // 4

            grad[i] = (fxh1 - fxh2) / (2 * h); // 5
            model[index].bias[i] = tmp;
        }

        return grad;
    }

public:
    Model(int input_size) : m_input_size(input_size),
                            m_output_size(input_size)
    {
    }

    void AddDenseLayer(int unit, std::string activation)
    {
        Dense dense(m_output_size, unit, activation);
        //処理を繰り返せるように、レイヤーをモデルに追加
        model.push_back(dense);
        //最後に更新されたニューロン数が最終的なoutput_sizeになる
        m_output_size = unit;
    }
    //ここでデータの数だけ順伝播
    std::vector<std::vector<long double>> predict(const std::vector<std::vector<long double>> &data)
    {
        std::vector<std::vector<long double>> res = data;
        //ここがレイヤーの層だけ繰り返すところ
        for (auto &layer : model)
        {
            res = layer.forward(res);
        }

        return res;
    }
    //step:学習の回数、learning_rate:学習率、x:入力データ、y:正解データ、batch_size:バッチサイズ、loss:評価関数
    std::vector<long double> fit(int step, long double learning_rate, std::vector<std::vector<long double>> &x, std::vector<std::vector<long double>> &y, int batch_size, std::string loss)
    {
        //学習中の誤差の履歴
        std::vector<long double> history;
        m_loss = loss;

        //ここが学習の繰り返し部分、本体
        for (int current_step = 0; current_step < step; ++current_step)
        {
            std::vector<std::vector<long double>> batch_x, batch_y;
            //バッチされたxとyのリストを作成
            diff_error.clear(); // NEW!
            for (int i = 0; i < batch_size; ++i)
            {
                batch_x.push_back(x[(batch_size * current_step + i) % x.size()]);
                batch_y.push_back(y[(batch_size * current_step + i) % y.size()]);
            }
            //上で分割されたxとyが代入された

            // 逆伝播の準備 // NEW!
            //現在のxに対して予測を行い、誤差を計算してdiff_errorに格納
            auto test_y = predict(batch_x);
            for (int i = 0; i < test_y.size(); ++i)
            {
                //yの大きさ分だけ繰り返す、test_yは予測値、batch_yは正解値
                std::vector<long double> t;
                for (int j = 0; j < test_y[i].size(); ++j)
                {
                    //ここで平均損失を計算している、平均損失は誤差の平均なので、誤差をバッチサイズで割る
                    t.push_back((test_y[i][j] - batch_y[i][j]) / batch_size);
                }
                //それぞれのバッチの誤差をdiff_errorに格納している、これが逆伝播の入力になる
                diff_error.push_back(t);
            }

            // 逆伝播 // NEW!
            backward();

            long double loss_step;
            if (m_loss == "mse")
                loss_step = mean_squared_error(test_y, y);
            else
                loss_step = mean_cross_entropy_error(test_y, y);
            
            int index = 0; 
            for (auto &layer : model)
            {
                // 勾配を計算
                // 数値微分(遅い) // NEW!
                // std::vector<std::vector<long double>> layer_grad = numerical_gradient_layer(batch_x, batch_y, index);
                // std::vector<long double> bias_grad = numerical_gradient_bias(batch_x, batch_y, index);

                // 誤差逆伝播法(早い) // NEW!
                std::vector<std::vector<long double>> layer_grad = layer.grad_layer;
                std::vector<long double> bias_grad = layer.grad_bias;

                // 計算した勾配に従って重みを調整
                // 1.layerの調整
                for (int i = 0; i < layer_grad.size(); ++i)
                {
                    for (int j = 0; j < layer_grad[i].size(); ++j)
                    {
                        layer.neuron[i][j] -= learning_rate * layer_grad[i][j];
                    }
                }


                // 2.biasの調整
                for (int i = 0; i < bias_grad.size(); ++i)
                {
                    layer.bias[i] -= learning_rate * bias_grad[i];
                }

                ++index;
            }

            // 学習経過の記録、あとで誤差をグラフに表示することができる
            history.push_back(loss_step); // NEW!
            // history.push_back(caluculate_loss(batch_x, batch_y)); // NEW!
        }

        return history;
    }
};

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
