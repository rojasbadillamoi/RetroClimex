# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reconstrucción por análogos (KNN ponderado), portada desde py-recon.

Lo que se prueba acá no es la habilidad del método sino sus propiedades
estructurales, que son las que deciden para qué sirve y para qué no.
"""
import numpy as np
import pandas as pd

from _comun import correr
import analisis as A


def _caso(n_anios=60, n_cronos=6, semilla=1):
    rng = np.random.default_rng(semilla)
    anios = np.arange(1900, 1900 + n_anios)
    senal = rng.normal(size=n_anios)
    X = np.column_stack([senal + rng.normal(scale=0.7, size=n_anios)
                         for _ in range(n_cronos)])
    y = 100.0 + 15.0 * senal + rng.normal(scale=4.0, size=n_anios)
    return anios, X, y


def test_pesos_suman_uno():
    for esq in A._ESQUEMAS_PESO:
        w = A._pesos_vecinos(np.array([0.5, 1.0, 2.0, 4.0]), esq)
        assert abs(w.sum() - 1.0) < 1e-12, esq
        assert (w >= 0).all(), esq


def test_bicuadrado_anula_al_vecino_mas_lejano():
    w = A._pesos_vecinos(np.array([1.0, 2.0, 3.0]), "bicuadrado")
    assert w[-1] == 0.0
    assert w[0] > w[1] > w[2]


def test_pesos_con_distancias_nulas():
    """Si todos los vecinos están a distancia cero no debe dividir por cero."""
    w = A._pesos_vecinos(np.zeros(5), "bicuadrado")
    assert abs(w.sum() - 1.0) < 1e-12
    assert np.isfinite(w).all()


def test_esquema_desconocido_se_rechaza():
    try:
        A._pesos_vecinos(np.array([1.0, 2.0]), "gaussiano")
    except ValueError:
        return
    raise AssertionError("debió rechazar un esquema inexistente")


def test_la_prediccion_no_sale_del_rango_observado():
    """Propiedad de fondo: la estimación es una combinación convexa de valores
    observados, así que el método NO puede reconstruir un extremo sin
    precedentes. Es la razón por la que no reemplaza a la regresión."""
    anios, X, y = _caso()
    f, *_ = A._ajustar_knn(X, y, n_comp=3, k_vecinos=9)
    # se evalúa en puntos muy fuera de la nube de calibración
    X_lejos = np.vstack([X, X.max(axis=0) * 5.0, X.min(axis=0) * 5.0])
    est, *_ = f(X_lejos)
    assert est.min() >= y.min() - 1e-9, "se salió por abajo del rango observado"
    assert est.max() <= y.max() + 1e-9, "se salió por arriba del rango observado"


def test_el_loocv_quita_el_anio_del_pca():
    """Si el año excluido siguiera dentro del ajuste, el RE saldría más alto.
    La curva usa el ajuste honesto, así que debe quedar por debajo del RE que
    se obtiene dejando el año adentro."""
    anios, X, y = _caso()
    curva = A.curva_loocv_knn(X, y, max_comp=3, ks=[9])
    re_honesto = next(c["RE"] for c in curva
                      if c["n_componentes"] == 3 and c["k_vecinos"] == 9)
    # versión tramposa: ajustar con todos los años y predecirse a sí mismo
    f, *_ = A._ajustar_knn(X, y, 3, 9)
    est, *_ = f(X)
    sst = float(np.sum((y - y.mean()) ** 2))
    re_tramposo = 1 - float(np.sum((y - est) ** 2)) / sst
    assert re_honesto < re_tramposo, (
        f"el LOOCV ({re_honesto:.4f}) no puede superar al ajuste "
        f"con el año adentro ({re_tramposo:.4f})")


def test_contrato_de_salida_igual_al_de_la_pcr():
    """Debe devolver (stats, df, col) con las mismas columnas que la PCR, para
    que los paneles y los exportadores no tengan que distinguir el método."""
    anios, X, y = _caso(n_anios=50, n_cronos=4)
    lista = [pd.DataFrame({"ano": anios, "valor": X[:, j]}) for j in range(X.shape[1])]
    clima = pd.DataFrame({"ano": anios, "Ene": y})
    for m in A.MESES_ABREV[1:]:
        clima[m] = np.nan
    st, df, col = A.calcular_reconstruccion_knn(
        lista, [f"c{j}" for j in range(X.shape[1])], clima, "Ene", 0, "mean",
        n_componentes=3, k_vecinos=9, curva_parametros=False, n_ensamble=50)
    for c in ("Clima_Reconstruido", "Clima_Real", "SE_Prediccion",
              "IC_inferior", "IC_superior", "Extrapolacion"):
        assert c in df.columns, f"falta la columna {c}"
    for k in ("RE_LOOCV", "CE_LOOCV", "RE_Verif_1", "RE_Verif_2",
              "RMSE_Validacion", "Compresion_Varianza", "N_Extrapolados"):
        assert k in st, f"falta el estadístico {k}"
    assert (df["IC_inferior"] <= df["Clima_Reconstruido"] + 1e-9).all()
    assert (df["IC_superior"] >= df["Clima_Reconstruido"] - 1e-9).all()


def test_comprime_la_varianza():
    """Promediar vecinos achica la desviación estándar. Se reporta para que
    nadie compare amplitudes con una reconstrucción por regresión."""
    anios, X, y = _caso()
    lista = [pd.DataFrame({"ano": anios, "valor": X[:, j]}) for j in range(X.shape[1])]
    clima = pd.DataFrame({"ano": anios, "Ene": y})
    for m in A.MESES_ABREV[1:]:
        clima[m] = np.nan
    st, _, _ = A.calcular_reconstruccion_knn(
        lista, [f"c{j}" for j in range(X.shape[1])], clima, "Ene", 0, "mean",
        n_componentes=3, k_vecinos=9, curva_parametros=False, n_ensamble=0)
    assert 0.0 < st["Compresion_Varianza"] < 1.0


if __name__ == "__main__":
    import sys
    print("reconstrucción por análogos (KNN)")
    sys.exit(correr(dict(globals())))
