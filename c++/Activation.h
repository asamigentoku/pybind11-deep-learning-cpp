#include <vector>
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

    // NEW! 出力z(data)に対してどのくらいxの誤差を計算 dz/dx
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