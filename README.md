# RetroClimex

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366001.svg)](https://doi.org/10.5281/zenodo.25366001)

Programa de escritorio (PyQt6) para reconstrucción dendroclimática: análisis de
respuesta climática de cronologías de anillos de árboles y reconstrucción de
variables climáticas a partir de ellas, con la batería de verificación que se
exige en la literatura.

## Qué hace

| Panel | Análisis |
|---|---|
| Respuesta | correlación y función de respuesta cronología–clima sobre ventana de 24 meses (`pMay`–`fAbr`) |
| Clima | exploración de las series climáticas |
| Reconstrucción | regresión simple, con verificación por mitades y leave-one-out |
| PCR | regresión sobre componentes principales, con selección de componentes por RE |
| Correlación móvil | estabilidad temporal de la señal |
| Tendencia | ajuste y significancia de tendencias |
| Épocas superpuestas | respuesta a años extremos |
| Extremos | identificación de años anómalos |

Hay además una reconstrucción no paramétrica por análogos (KNN ponderado en
espacio de componentes principales, `calcular_reconstruccion_knn` en
`analisis.py`), portada desde [py-recon](https://github.com/Kalharap/py-recon).
Todavía **no** tiene panel en la interfaz: se usa desde código.

### Estadísticos que reporta

RE y CE con sus modelos nulos correctos (media de calibración y media de
verificación, según `rederr.m`), r² de verificación como correlación de Pearson
al cuadrado, prueba de signos, prueba del producto de medias, R² ajustado,
error estándar de estimación, RMSE de validación, Durbin-Watson, error estándar
de predicción año por año (`sep = s_est·√(1+h)`) con su intervalo, y marcado de
años extrapolados por el criterio de leverage de Weisberg.

## Validación

`analisis.py` reproduce `geosa11.m` del Tree-Ring Toolbox de Meko a precisión
de punto flotante. El caso de referencia es una reconstrucción de caudal de
Patagonia Norte (predictor de 936 años, predictando de 55), y la comparación
cubre R², R² ajustado, error estándar de estimación, RE, RMSE de validación,
las 936 predicciones, los 936 errores estándar de predicción y los 17 años
marcados como extrapolación. Está congelada como prueba de regresión en
`tests/test_matlab.py`, por las dos vías: regresión simple y PCR.

```bash
respo_env/bin/python tests/correr_todo.py
```

## Instalación

```bash
python3 -m venv respo_env
respo_env/bin/pip install -r requirements.txt
respo_env/bin/python main_respo.py
```

Probado con Python 3.14. `requirements-lock.txt` tiene las versiones exactas
del entorno de desarrollo.

## Límites conocidos

- Con `usa_preblanqueo=True` no se reportan leave-one-out ni intervalos: el
  leverage no describe el modelo que realmente se aplica, porque se ajusta
  sobre residuos y después se reinyecta la estructura AR. Se omiten a
  propósito en vez de reportar un número engañoso.
- La reconstrucción por análogos (KNN) es un promedio ponderado de valores
  observados, así que no puede salirse del rango del período de calibración ni
  conservar su varianza (retiene entre el 50 % y el 75 % de la desviación
  estándar observada, según el caso). Sirve como contraste no paramétrico de la
  regresión, no para afirmar que un evento no tiene precedentes.

## Licencia

Copyright (C) 2026 Moisés Rojas Badilla.

RetroClimex es software libre: puede redistribuirse y modificarse bajo los
términos de la [GNU General Public License](LICENSE), versión 3 o (a elección)
cualquier versión posterior. Se distribuye sin ninguna garantía. Quien
distribuya una versión modificada debe publicarla bajo la misma licencia.

La reconstrucción por análogos se portó desde
[py-recon](https://github.com/Kalharap/py-recon) (MIT, compatible con GPL).

## Cómo citar

Los metadatos de cita están en [`CITATION.cff`](CITATION.cff); GitHub los
ofrece en formato APA y BibTeX con el botón *Cite this repository*.

Cada versión publicada se archiva en Zenodo con su propio DOI:

- **Todas las versiones** (resuelve a la más reciente):
  [10.5281/zenodo.25366001](https://doi.org/10.5281/zenodo.25366001)
- **Versión 2.0.0:**
  [10.5281/zenodo.25366002](https://doi.org/10.5281/zenodo.25366002)

Para que un resultado sea reproducible, cite el DOI de la versión que usó.
