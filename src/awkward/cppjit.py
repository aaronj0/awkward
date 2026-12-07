# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


def register_and_check():
    try:
        import cppjit  # noqa: F401
    except ImportError as err:
        raise ImportError(
            """install the 'cppjit' package (Python 3.12 or later) with:

pip install cppjit
"""
        ) from err
