# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Arranque compartido de las pruebas.

Funcionan con pytest si está instalado, y también con `python tests/test_x.py`
a secas, que es como se corren hoy en respo_env.
"""
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datos")
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

import matplotlib
matplotlib.use("Agg")           # sin pantalla: las pruebas no abren ventanas


def correr(espacio):
    """Corre todas las funciones test_* del módulo y resume. Devuelve 0 o 1."""
    pruebas = sorted((n, f) for n, f in espacio.items()
                     if n.startswith("test_") and callable(f))
    fallos = 0
    for nombre, fn in pruebas:
        try:
            fn()
            print(f"  ok    {nombre}")
        except AssertionError as e:
            fallos += 1
            print(f"  FALLA {nombre}: {e}")
        except Exception as e:
            fallos += 1
            print(f"  ERROR {nombre}: {type(e).__name__}: {e}")
    print(f"  {len(pruebas) - fallos}/{len(pruebas)} pasaron")
    return 1 if fallos else 0
