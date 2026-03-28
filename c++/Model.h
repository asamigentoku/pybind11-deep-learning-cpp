#include <vector>
#include "Dense.h"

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