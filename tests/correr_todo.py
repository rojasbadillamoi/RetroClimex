# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Corre todas las pruebas. Uso: respo_env/bin/python tests/correr_todo.py

Con pytest instalado, `pytest tests/` hace lo mismo.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _comun import correr

MODULOS = ["test_matlab", "test_estadisticos", "test_ventana", "test_knn"]

if __name__ == "__main__":
    fallos = 0
    for nombre in MODULOS:
        mod = importlib.import_module(nombre)
        print(f"\n{nombre}")
        fallos += correr(vars(mod))
    print("\n" + ("hay fallas" if fallos else "todo en orden"))
    sys.exit(1 if fallos else 0)
