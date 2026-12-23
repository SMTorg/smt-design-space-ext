"""
Author: Paul Saves <paul.saves@onera.fr>
        Remi Lafage <remi.lafage@onera.fr>
        Jasper Bussemaker <jasper.bussemaker@dlr.de>

This package is distributed under New BSD license.
"""

import ast
from pathlib import Path

from setuptools import setup

# Read __version__ without importing the module in setup
_version_tree = ast.parse(
    Path("smt_design_space_ext/version.py").read_text(encoding="utf-8")
)
__version__ = next(
    ast.literal_eval(node.value)
    for node in _version_tree.body
    if isinstance(node, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
)

setup(
    name="smt_design_space_ext",
    version=__version__,
    author="Paul Saves et al.",
    author_email="paul.saves@onera.fr",
    keywords=["SMT, DesignSpace, Graph"],
    license="BSD-3",
    description="SMT design space extension for hierarchical variables handling",
    install_requires=[
        "numpy>=2.0",
        "smt>=2.15.1,<3",
        "ConfigSpace>=1.2.1,<2",
        "adsg-core>=1.5.3,<2",
    ],
    maintainer="Paul Saves",
    maintainer_email="paul.saves@onera.fr",
    packages=[
        "smt_design_space_ext",
    ],
    python_requires=">=3.10",
    url="https://github.com/SMTorg/smt-design-space-ext",  # use the URL to the github repo
    download_url="https://github.com/SMTorg/smt-design-space-ext/releases",
)
