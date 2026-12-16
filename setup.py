# setup.py
import glob
from setuptools import setup, Extension
from Cython.Build import cythonize
from Cython.Distutils import build_ext
import numpy

# autograd.cpp is textually included by pyautograd.pyx (cdef extern from
# "autograd.cpp"), so compiling it separately would duplicate symbols.
# pyautograd.cpp is the Cython-generated file and must not be globbed either.
EXCLUDE = {"src/autograd.cpp", "src/pyautograd.cpp"}
cpp_files = [f for f in glob.glob("src/*.cpp") if f not in EXCLUDE]

extensions = [
    Extension(
        "pyautograd",
        sources=["src/pyautograd.pyx"] + cpp_files,
        language="c++",
        extra_compile_args=["-std=c++17", "-O3", "-fopenmp"],
        extra_link_args=["-fopenmp"],
        include_dirs=[
            "src",
            "/usr/lib/gcc/x86_64-linux-gnu/12/include/",
            numpy.get_include()
        ],
        library_dirs=["/usr/lib/x86_64-linux-gnu"]
    )
]

setup(
  name = "AUTOGRAD",
  version='0.0.1',
  cmdclass = {"build_ext": build_ext},
  ext_modules = cythonize(extensions)
)
