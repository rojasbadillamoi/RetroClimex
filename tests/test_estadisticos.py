# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Estadísticos de verificación. Cada prueba fija un error que ya ocurrió.

La auditoría del 26-09-2026 contra rederr.m encontró que CE devolvía una copia
de RE y que el R² de verificación usaba r2_score de sklearn, cuya fórmula es en
realidad la de CE. Las dos cosas pasan desapercibidas si el período de
verificación tiene la misma media que el de calibración, así que acá se prueban
con medias distintas a propósito.
"""
import numpy as np
from scipy.stats import pearsonr

from _comun import correr
from analisis import _calcular_estadisticas_verificacion as stats


def test_re_y_ce_difieren_cuando_las_medias_diferen():
    reales = np.array([12.0, 14.0, 16.0, 18.0, 20.0])     # media 16
    estimados = np.array([11.0, 15.0, 15.5, 19.0, 19.5])
    s = stats(reales, estimados, media_calibracion=10.0)   # media de cal. ≠ 16
    sse = np.sum((reales - estimados) ** 2)
    assert abs(s["RE"] - (1 - sse / np.sum((reales - 10.0) ** 2))) < 1e-12
    assert abs(s["CE"] - (1 - sse / np.sum((reales - 16.0) ** 2))) < 1e-12
    assert s["RE"] != s["CE"], "CE volvió a ser una copia de RE"
    assert s["CE"] < s["RE"], "CE es el más exigente de los dos"


def test_re_y_ce_coinciden_en_loocv():
    """Cuando la media de calibración ES la de verificación, coinciden.
    Es esperable por construcción, no un error."""
    reales = np.array([3.0, 5.0, 7.0, 9.0])
    estimados = np.array([3.4, 4.6, 7.3, 8.8])
    s = stats(reales, estimados, media_calibracion=float(reales.mean()))
    assert abs(s["RE"] - s["CE"]) < 1e-12


def test_r2_es_pearson_al_cuadrado_no_la_formula_de_ce():
    """Con sesgo constante el r² no cambia y CE sí. r2_score daría lo de CE."""
    reales = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    estimados = reales + 10.0                      # correlación perfecta, sesgo 10
    s = stats(reales, estimados, media_calibracion=3.0)
    assert abs(s["R2"] - 1.0) < 1e-12, "r² debe ser 1: la correlación es perfecta"
    assert s["CE"] < 0, "CE debe castigar el sesgo"
    r = pearsonr(reales, estimados)[0]
    assert abs(s["R2"] - r ** 2) < 1e-12


def test_prueba_de_signos():
    """Aciertos = años en que real y estimado caen del mismo lado de la media."""
    media = 10.0
    reales = np.array([12.0, 8.0, 13.0, 7.0])
    estimados = np.array([11.0, 9.0, 8.0, 12.0])   # aciertan los dos primeros
    s = stats(reales, estimados, media_calibracion=media)
    assert abs(s["Aciertos_Pct"] - 50.0) < 1e-12


def test_series_degeneradas_no_revientan():
    s = stats(np.array([5.0, 5.0, 5.0]), np.array([5.0, 5.0, 5.0]), 5.0)
    assert np.isnan(s["R2"])          # sin varianza no hay correlación
    assert np.isinf(s["CE"]) or np.isnan(s["CE"])


if __name__ == "__main__":
    import sys
    print("estadísticos de verificación")
    sys.exit(correr(dict(globals())))
