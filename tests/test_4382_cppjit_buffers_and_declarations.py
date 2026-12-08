# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import numpy as np
import pytest

import awkward as ak
import awkward._connect.cling

cppjit = pytest.importorskip("cppjit")


def test_cpp_type_reads_numpy_buffer_in_place():
    data = np.array([1.1, 2.2, 3.3])
    array = ak.from_numpy(data)

    cppjit.cppdef(
        """
    template <typename T>
    double total_4382_flat(T& array) {
        double out = 0.0;
        for (auto x : array) {
            out += x;
        }
        return out;
    }
    """
    )
    total = cppjit.gbl.total_4382_flat[array.cpp_type]

    assert total(array) == pytest.approx(6.6)
    data[0] = 100.0
    assert total(array) == pytest.approx(105.5)


def test_cpp_type_after_layout_change():
    array = ak.Array([{"x_4382": 1.1}, {"x_4382": 2.2}])

    cppjit.cppdef(
        """
    template <typename T>
    double total_4382_record(T& array) {
        double out = 0.0;
        for (auto record : array) {
            out += record.x_4382();
        }
        return out;
    }
    """
    )

    assert cppjit.gbl.total_4382_record[array.cpp_type](array) == pytest.approx(3.3)
    array["x_4382"] = array["x_4382"] * 10
    assert cppjit.gbl.total_4382_record[array.cpp_type](array) == pytest.approx(33.0)


def test_cpp_type_after_another_interpreter(monkeypatch):
    array = ak.Array([{"y_4382": [1.1, 2.2]}, {"y_4382": []}, {"y_4382": [3.3]}])

    # declare the same form into a stand-in for ROOT first, keeping ROOT's cache clean
    monkeypatch.setattr(ak._connect.cling, "cache", {})
    generator = ak._connect.cling.togenerator(array.layout.form, flatlist_as_rvec=False)
    generator.generate(lambda source_code: None)

    cppjit.cppdef(
        """
    template <typename T>
    double total_4382_nested(T& array) {
        double out = 0.0;
        for (auto record : array) {
            for (auto y : record.y_4382()) {
                out += y;
            }
        }
        return out;
    }
    """
    )

    assert cppjit.gbl.total_4382_nested[array.cpp_type](array) == pytest.approx(6.6)
