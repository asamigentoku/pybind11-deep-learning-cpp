#include <pybind11/pybind11.h>

namespace py = pybind11;

// C++で作った関数
int add(int i, int j) {
    return i + j;
}

// モジュール定義
PYBIND11_MODULE(example, m) {
    m.doc() = "pybind11 example plugin"; // モジュールの説明
    m.def("add", &add, "A function which adds two numbers");
}

//python setup.py build_ext --inplaceでコンパイル