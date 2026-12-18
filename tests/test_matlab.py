# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Equivalencia con geosa11.m del Tree-Ring Toolbox de Meko.

El caso es la reconstrucción de caudal de Patagonia Norte con la cronología
Austro: predictor de 936 años (1084-2019), predictando de 55 (1964-2018, MAF).
Los valores de referencia salen de Austro9.mat, generado por geosa11.m el
10-12-2024, y están congelados en datos/austro9.npz.

Esta es la prueba que vale: si alguna refactorización mueve uno solo de estos
números, el programa dejó de reproducir la referencia.
"""
import numpy as np
import pandas as pd

from _comun import DATOS, correr
import analisis as A

ORO = np.load(DATOS + "/austro9.npz")
TOL = 1e-9      # geosa11 guarda doble precisión; acá sobra margen


def _correr_caso():
    crono = pd.DataFrame({"ano": ORO["yrX"], "valor": ORO["X"]})
    clima = pd.DataFrame({"ano": ORO["yrc"], "Ene": ORO["yc"]})
    for mes in A.MESES_ABREV[1:]:
        clima[mes] = np.nan
    return A.calcular_reconstruccion(crono, clima, "Ene", 0, "mean",
                                     validacion="ambos", nivel_ic=0.95)


def test_estadisticos_de_calibracion():
    st, _, _ = _correr_caso()
    for clave, oro in (("R2_Calibracion_Total", "RSQ"),
                       ("R2_Ajustado", "RSQa"),
                       ("SE_Estimacion", "seest")):
        assert abs(st[clave] - float(ORO[oro])) < TOL, (
            f"{clave}: {st[clave]!r} vs geosa11 {float(ORO[oro])!r}")


def test_validacion_loocv():
    st, _, _ = _correr_caso()
    assert abs(st["RE_LOOCV"] - float(ORO["RE"])) < TOL
    assert abs(st["RMSE_Validacion"] - float(ORO["RMSEv"])) < TOL


def test_serie_reconstruida():
    _, df, _ = _correr_caso()
    rec = df["Clima_Reconstruido"].reindex(ORO["yrrec"]).values
    assert not np.isnan(rec).any(), "faltan años en la reconstrucción"
    assert np.nanmax(np.abs(rec - ORO["yrec"])) < 1e-8


def test_error_estandar_de_prediccion():
    """sep = s_est * sqrt(1+h), año por año. 936 valores."""
    _, df, _ = _correr_caso()
    se = df["SE_Prediccion"].reindex(ORO["yrrec"]).values
    assert np.nanmax(np.abs(se - ORO["sepred"])) < 1e-8


def test_anios_extrapolados():
    _, df, _ = _correr_caso()
    ex = df["Extrapolacion"].reindex(ORO["yrrec"]).fillna(False).astype(bool)
    anios = sorted(np.asarray(ORO["yrrec"])[ex.values].tolist())
    assert anios == sorted(np.asarray(ORO["extrap"]).tolist()), (
        f"{len(anios)} años marcados, geosa11 marca {len(ORO['extrap'])}")


def test_la_pcr_con_un_predictor_reproduce_la_regresion_simple():
    """Con una cronología y un componente, la PCR es la regresión simple salvo
    un cambio de signo en el autovector. Ancla también la vía multivariada a
    geosa11.m, sin necesidad de otro caso de referencia."""
    crono = pd.DataFrame({"ano": ORO["yrX"], "valor": ORO["X"]})
    clima = pd.DataFrame({"ano": ORO["yrc"], "Ene": ORO["yc"]})
    for mes in A.MESES_ABREV[1:]:
        clima[mes] = np.nan
    st, df, _ = A.calcular_reconstruccion_pcr(
        [crono], ["Austro"], clima, "Ene", 0, "mean",
        n_componentes=1, curva_componentes=True)
    assert abs(st["R2_Calibracion_Total"] - float(ORO["RSQ"])) < TOL
    assert abs(st["R2_Ajustado"] - float(ORO["RSQa"])) < TOL
    assert abs(st["SE_Estimacion"] - float(ORO["seest"])) < TOL
    assert abs(st["RE_LOOCV"] - float(ORO["RE"])) < TOL
    assert abs(st["RMSE_Validacion"] - float(ORO["RMSEv"])) < TOL
    rec = df["Clima_Reconstruido"].reindex(ORO["yrrec"]).values
    assert np.nanmax(np.abs(rec - ORO["yrec"])) < 1e-8
    se = df["SE_Prediccion"].reindex(ORO["yrrec"]).values
    assert np.nanmax(np.abs(se - ORO["sepred"])) < 1e-8


if __name__ == "__main__":
    import sys
    print("equivalencia con geosa11.m (caso Austro9)")
    sys.exit(correr(dict(globals())))
