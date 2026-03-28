#include <pybind11/pybind11.h>
#include <pybind11/stl.h>   // ← vector対応
#include "c++/Model.h"

namespace py = pybind11;

PYBIND11_MODULE(my_module, m) {
    py::class_<Model>(m, "Model")
        .def(py::init<int>())

        .def("AddDenseLayer", &Model::AddDenseLayer)
        .def("predict", &Model::predict)
        .def("fit", &Model::fit);
}