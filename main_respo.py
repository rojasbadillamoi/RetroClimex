#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""
main_respo.py — RetroClimex
Punto de entrada de la aplicación.

Uso:
    respo_env/bin/python main_respo.py

Copyright (C) 2026 Moisés Rojas Badilla

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import sys
import os

# Asegurar que el directorio del script esté en el path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Verificar dependencias críticas antes de iniciar Qt
_missing = []
for pkg, import_name in [
    ("PyQt6",        "PyQt6"),
    ("matplotlib",   "matplotlib"),
    ("pandas",       "pandas"),
    ("numpy",        "numpy"),
    ("scipy",        "scipy"),
    ("seaborn",      "seaborn"),
    ("statsmodels",  "statsmodels"),
    ("sklearn",      "sklearn"),
    ("openpyxl",     "openpyxl"),
]:
    try:
        __import__(import_name)
    except ImportError:
        _missing.append(pkg)

if _missing:
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  RetroClimex — Dependencias faltantes                ║")
    print("╠══════════════════════════════════════════════════════╣")
    for pkg in _missing:
        print(f"║  ✗  {pkg:<48}║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  Instalar con:                                       ║")
    print("║  pip install " + " ".join(_missing))
    print("╚══════════════════════════════════════════════════════╝\n")
    sys.exit(1)

# Verificar que los motores de análisis están disponibles
for modulo in ["dendro_respo", "analisis"]:
    try:
        __import__(modulo)
    except ImportError:
        print(f"\nERROR: No se encontró el módulo '{modulo}.py'.")
        print("Asegúrate de que dendro_respo.py y analisis.py están en la misma carpeta.\n")
        sys.exit(1)

# Iniciar aplicación
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from constantes import APP_NAME, APP_VERSION, ESTILO_OSCURO
from ventana_principal import VentanaPrincipal


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName("MoiCedrus")

    # Fuente base
    font = QFont("DM Mono", 11)
    font.setStyleHint(QFont.StyleHint.Monospace)
    app.setFont(font)

    # Estilo global
    app.setStyleSheet(ESTILO_OSCURO)

    ventana = VentanaPrincipal()
    ventana.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
