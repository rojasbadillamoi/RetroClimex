# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Armado de la ventana estacional de 24 meses.

El error que fija esta prueba: mean() y sum() de pandas ignoran los NaN, así
que los años de borde (donde la ventana se sale del registro instrumental)
salían calculados con menos meses de los pedidos, y el dropna() posterior ya no
los veía. Un año de borde mal calculado no se nota en los estadísticos pero
corre la calibración.
"""
import numpy as np
import pandas as pd

from _comun import correr
from analisis import _preparar_serie_clima, MESES_ABREV


def _clima(anios, valor_por_mes):
    d = pd.DataFrame({"ano": anios})
    for i, m in enumerate(MESES_ABREV):
        d[m] = [valor_por_mes(a, i + 1) for a in anios]
    return d


def test_ventana_dentro_del_registro():
    """Promedio Nov-fFeb (delta 3) de un clima donde cada mes vale su número."""
    d = _clima(range(2000, 2011), lambda a, m: float(m))
    s = _preparar_serie_clima(d, "fFeb", 3, "mean")
    # Nov=11, Dic=12, fEne=1, fFeb=2  ->  media 6.5
    assert abs(s.loc[2005] - 6.5) < 1e-12
    assert abs(_preparar_serie_clima(d, "fFeb", 3, "sum").loc[2005] - 26.0) < 1e-12


def test_anios_de_borde_se_anulan_no_se_truncan():
    """El último año no tiene fEne/fFeb: debe desaparecer, no promediarse con 2."""
    d = _clima(range(2000, 2011), lambda a, m: float(m))
    s = _preparar_serie_clima(d, "fFeb", 3, "mean")
    assert 2010 not in s.index, "el año final se calculó con ventana truncada"
    assert 2009 in s.index
    s_prev = _preparar_serie_clima(d, "pJun", 1, "mean")
    assert 2000 not in s_prev.index, "el primer año se calculó con ventana truncada"


def test_los_meses_sin_prefijo_son_el_anio_del_anillo():
    """Convención Schulman: el anillo lleva el año en que empezó a crecer, así
    que 'Nov' es noviembre del mismo año y 'fEne' el enero siguiente."""
    d = _clima(range(2000, 2011), lambda a, m: float(a) + m / 100.0)
    s = _preparar_serie_clima(d, "Nov", 0, "mean")
    assert abs(s.loc[2005] - 2005.11) < 1e-9
    s = _preparar_serie_clima(d, "fEne", 0, "mean")
    assert abs(s.loc[2005] - 2006.01) < 1e-9, "fEne debe ser enero del año siguiente"
    s = _preparar_serie_clima(d, "pDic", 0, "mean")
    assert abs(s.loc[2005] - 2004.12) < 1e-9, "pDic debe ser diciembre del previo"


def test_mes_u_operacion_invalidos():
    d = _clima(range(2000, 2011), lambda a, m: float(m))
    for argumentos in (("Lunes", 0, "mean"), ("Ene", 0, "mediana"), ("pMay", 3, "mean")):
        try:
            _preparar_serie_clima(d, *argumentos)
        except ValueError:
            continue
        raise AssertionError(f"debió rechazar {argumentos}")


if __name__ == "__main__":
    import sys
    print("ventana estacional de 24 meses")
    sys.exit(correr(dict(globals())))
