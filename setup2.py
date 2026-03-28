from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        'my_module',                 # Pythonから import するモジュール名
        ['bindings.cpp'],           # C++ファイル
        include_dirs=[pybind11.get_include()],
        language='c++'
    ),
]

setup(
    name='my_module',
    ext_modules=ext_modules,
)
