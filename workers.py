# workers.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later
# QThread workers para ejecutar análisis sin congelar la UI.
# Cada worker emite: resultado(dict) en éxito, error(str) en fallo.

import traceback
import pandas as pd
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


# ── BASE WORKER ───────────────────────────────────────────────────────────────
class BaseWorker(QThread):
    resultado = pyqtSignal(dict)
    error     = pyqtSignal(str)

    def _emit_error(self, e: Exception):
        self.error.emit(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")


# ── WORKER: FUNCIÓN RESPUESTA ─────────────────────────────────────────────────
class RespoWorker(BaseWorker):
    """
    Calcula la matriz de correlaciones de función de respuesta.
    Parámetros: df_clima, df_crono, max_delta, op, pw
    Resultado:  {'r': DataFrame, 'xrc': DataFrame, 'yc': DataFrame,
                 'op': str, 'n': int}
    """
    def __init__(self, df_clima, df_crono, max_delta=11, op='mean', pw=False):
        super().__init__()
        self.df_clima  = df_clima
        self.df_crono  = df_crono
        self.max_delta = max_delta
        self.op        = op
        self.pw        = pw

    def run(self):
        try:
            import dendro_respo as dr
            res = dr.respo(self.df_clima, self.df_crono,
                           self.max_delta, self.op, self.pw)
            self.resultado.emit(res)
        except Exception as e:
            self._emit_error(e)


# ── WORKER: CORRELACIONES MÓVILES ────────────────────────────────────────────
class MovilWorker(BaseWorker):
    """
    Calcula correlaciones de Pearson en ventanas deslizantes.
    Resultado: {'anos': list, 'r': list, 'ventana': int, 'paso': int}
    """
    def __init__(self, df_serie, ventana=30, paso=1,
                 col_crono='valor', col_clima=None):
        super().__init__()
        self.df      = df_serie
        self.ventana = ventana
        self.paso    = paso
        self.col_crono = col_crono
        self.col_clima = col_clima

    def run(self):
        try:
            import numpy as np
            from scipy.stats import pearsonr

            df = self.df.copy()

            # Asegurar columna 'ano'
            if 'ano' not in df.columns:
                df = df.reset_index()
                df.rename(columns={df.columns[0]: 'ano'}, inplace=True)

            # Detectar col_crono: preferir 'valor', si no existe usar 2ª columna
            col_crono = self.col_crono
            if col_crono not in df.columns:
                candidatas = [c for c in df.columns if c != 'ano']
                if not candidatas:
                    raise ValueError("El DataFrame no tiene columnas de datos.")
                col_crono = candidatas[0]

            # Detectar col_clima: primera columna que no sea 'ano' ni col_crono
            col_clima = self.col_clima
            if not col_clima or col_clima not in df.columns:
                cols = [c for c in df.columns if c not in ('ano', col_crono)]
                if not cols:
                    raise ValueError(
                        "No se encontró columna de clima. "
                        "El archivo debe tener al menos 3 columnas: "
                        "año, cronología y variable climática."
                    )
                col_clima = cols[0]

            df_idx = df.set_index('ano') if 'ano' in df.columns else df
            df_valid = df_idx[[col_crono, col_clima]].dropna()
            min_year = df_valid.index.min()
            max_year = df_valid.index.max()

            if max_year - min_year < self.ventana:
                raise ValueError(
                    f"Período ({max_year - min_year} años) demasiado corto "
                    f"para ventana de {self.ventana} años."
                )

            anos_r, rs = [], []
            ano = min_year
            while ano + self.ventana <= max_year + 1:
                ventana_df = df_valid.loc[ano : ano + self.ventana - 1]
                if len(ventana_df) >= 8:
                    r, _ = pearsonr(ventana_df[col_crono], ventana_df[col_clima])
                    anos_r.append(ano + self.ventana // 2)
                    rs.append(r)
                ano += self.paso

            if not anos_r:
                raise ValueError("No se pudieron calcular correlaciones.")

            self.resultado.emit({
                'anos':      anos_r,
                'r':         rs,
                'ventana':   self.ventana,
                'paso':      self.paso,
                'df':        df,          # df YA normalizado (columna 'ano' correcta)
                'col_crono': col_crono,   # nombre real de la cronología
                'col_clima': col_clima,   # nombre real del clima
            })
        except Exception as e:
            self._emit_error(e)


# ── WORKER: TENDENCIAS ────────────────────────────────────────────────────────
class TendenciaWorker(BaseWorker):
    """
    Calcula tendencias lineales de cronología y clima.
    Resultado: {'stats': dict, 'df_valid': DataFrame,
                'col_crono': str, 'col_clima': str}
    """
    def __init__(self, df_serie, col_crono='valor', col_clima=None):
        super().__init__()
        self.df        = df_serie
        self.col_crono = col_crono
        self.col_clima = col_clima

    def run(self):
        try:
            import analisis
            from scipy.stats import linregress
            import numpy as np

            df = self.df.copy()

            # ── Normalizar columnas ────────────────────────────────────────────
            # Asegurar que la columna 'ano' existe
            if 'ano' not in df.columns:
                df = df.reset_index()
                df.rename(columns={df.columns[0]: 'ano'}, inplace=True)

            # Detectar col_crono: preferir 'valor', si no existe usar la 2ª columna
            col_crono = self.col_crono
            if col_crono not in df.columns:
                candidatas = [c for c in df.columns if c != 'ano']
                if not candidatas:
                    raise ValueError("El DataFrame no tiene columnas de datos.")
                col_crono = candidatas[0]

            # Detectar col_clima: primera columna que no sea 'ano' ni col_crono
            col_clima = self.col_clima
            if col_clima not in df.columns if col_clima else True:
                cols_extra = [c for c in df.columns
                              if c not in ('ano', col_crono)]
                if not cols_extra:
                    raise ValueError(
                        "No se encontró columna de clima. "
                        "El archivo debe tener al menos 3 columnas: "
                        "año, cronología y variable climática."
                    )
                col_clima = cols_extra[0]

            # ── Calcular tendencias directamente (sin plt.show) ───────────────
            if 'ano' in df.columns:
                df_reg = df.copy()
            else:
                df_reg = df.reset_index().rename(columns={'index': 'ano'})

            df_valid = df_reg[['ano', col_crono, col_clima]].dropna()
            if len(df_valid) < 3:
                raise ValueError("Datos insuficientes para calcular tendencias.")

            anos  = df_valid['ano'].values.astype(float)
            crono = df_valid[col_crono].values.astype(float)
            clima = df_valid[col_clima].values.astype(float)

            rc = linregress(anos, crono)
            rl = linregress(anos, clima)

            stats = {
                'crono': {
                    'pendiente':   rc.slope,
                    'intercepto':  rc.intercept,
                    'valor_p':     rc.pvalue,
                    'valor_r':     rc.rvalue,
                },
                'clima': {
                    'pendiente':   rl.slope,
                    'intercepto':  rl.intercept,
                    'valor_p':     rl.pvalue,
                    'valor_r':     rl.rvalue,
                },
                'n_anos': len(df_valid),
            }

            self.resultado.emit({
                'stats':     stats,
                'df_valid':  df_valid,
                'col_crono': col_crono,
                'col_clima': col_clima,
            })
        except Exception as e:
            self._emit_error(e)


# ── WORKER: AÑOS EXTREMOS ─────────────────────────────────────────────────────
class ExtremosWorker(BaseWorker):
    """
    Calcula anomalías climáticas de años de crecimiento extremo.
    Soporta hemisferio norte y sur (convención Schulman 1956).

    Convención Schulman (hemisferio sur):
      - El año dendrocronológico se asigna al año en que comienza
        el solsticio de invierno austral (junio).
      - El año climático abarca desde abril del año ANTERIOR hasta
        marzo del año en curso, y se etiqueta con el año anterior.
      - Ejemplo: el anillo de 1980 corresponde al clima
        Abr-1979 … Mar-1980.

    Resultado: {'df_anom': DataFrame, 'anos_bajos': list,
                'anos_altos': list, 'meses_usados': list,
                'hemisferio': str}
    """
    def __init__(self, df_crono, df_clima, n_extremos=5,
                 mes_ini='Ene', mes_fin='Dic', hemisferio_sur=False):
        super().__init__()
        self.df_crono       = df_crono
        self.df_clima       = df_clima
        self.n_extremos     = n_extremos
        self.mes_ini        = mes_ini
        self.mes_fin        = mes_fin
        self.hemisferio_sur = hemisferio_sur

    def run(self):
        try:
            import numpy as np

            MESES = ['Ene','Feb','Mar','Abr','May','Jun',
                     'Jul','Ago','Sep','Oct','Nov','Dic']

            crono = self.df_crono.copy()
            crono.rename(columns={crono.columns[0]: 'ano',
                                   crono.columns[1]: 'valor'}, inplace=True)
            clima = self.df_clima.copy()
            clima.rename(columns={clima.columns[0]: 'ano'}, inplace=True)

            if self.hemisferio_sur:
                # ── Construcción del año climático austral (Schulman 1956) ──
                #
                # El solsticio de invierno austral ocurre en JUNIO.
                # El año dendrocronológico X abarca Jun(X) → May(X+1),
                # y se etiqueta con X (el año en que comienza el solsticio).
                #
                # Ejemplo: anillo 2020 = clima Jun-2020 … May-2021
                #
                # Los meses de X   → Jun Jul Ago Sep Oct Nov Dic  (mismo año)
                # Los meses de X+1 → Ene Feb Mar Abr May          (año siguiente)
                # Los meses del año siguiente se prefijan con 'next_' en las
                # columnas para poder identificarlos en la visualización.

                clima_idx = clima.set_index('ano')
                anos_disp = sorted(clima_idx.index.tolist())

                meses_curr = ['Jun','Jul','Ago','Sep','Oct','Nov','Dic']
                meses_next = ['Ene','Feb','Mar','Abr','May']

                filas = []
                for ano in anos_disp:
                    ano_next = ano + 1
                    if ano_next not in clima_idx.index:
                        continue
                    fila = {'ano': ano}   # etiqueta = año del solsticio
                    for m in meses_curr:
                        fila[m] = clima_idx.loc[ano, m]                             if m in clima_idx.columns else np.nan
                    for m in meses_next:
                        fila[f'next_{m}'] = clima_idx.loc[ano_next, m]                             if m in clima_idx.columns else np.nan
                    filas.append(fila)

                clima_sch = pd.DataFrame(filas).set_index('ano')
                # Orden completo del año climático austral: Jun…Dic, Ene…May
                orden_sur = meses_curr + [f'next_{m}' for m in meses_next]

                # Seleccionar el subrango mes_ini → mes_fin dentro del orden austral
                ini_key = self.mes_ini if self.mes_ini in meses_curr                           else f'next_{self.mes_ini}'
                fin_key = self.mes_fin if self.mes_fin in meses_curr                           else f'next_{self.mes_fin}'
                try:
                    i0 = orden_sur.index(ini_key)
                    i1 = orden_sur.index(fin_key)
                except ValueError:
                    i0, i1 = 0, len(orden_sur) - 1
                if i0 > i1:
                    i1 = len(orden_sur) - 1
                meses_sel = orden_sur[i0 : i1 + 1]

                clima_final = clima_sch[
                    [m for m in meses_sel if m in clima_sch.columns]
                ]
                hemisferio_str = 'Sur'

            else:
                # ── Hemisferio norte: año climático = Ene–Dic ─────────────────
                clima_idx = clima.set_index('ano')
                # Seleccionar subrango mes_ini → mes_fin
                try:
                    i0 = MESES.index(self.mes_ini)
                    i1 = MESES.index(self.mes_fin)
                except ValueError:
                    i0, i1 = 0, 11
                if i0 > i1:
                    i1 = 11
                meses_sel = MESES[i0 : i1 + 1]
                cols_disp = [m for m in meses_sel if m in clima_idx.columns]
                clima_final = clima_idx[cols_disp]
                hemisferio_str = 'Norte'

            # ── Unir con cronología ───────────────────────────────────────────
            merged = crono.set_index('ano').join(clima_final, how='inner')
            if len(merged) < self.n_extremos * 2:
                raise ValueError(
                    f"Solo {len(merged)} años comunes. Necesitas al menos "
                    f"{self.n_extremos * 2} para {self.n_extremos} extremos."
                )

            crono_val  = merged['valor'].dropna()
            anos_bajos = crono_val.nsmallest(self.n_extremos).index.tolist()
            anos_altos = crono_val.nlargest(self.n_extremos).index.tolist()

            # ── Anomalías Z ───────────────────────────────────────────────────
            clima_cols = clima_final.columns.tolist()
            clima_sub  = merged[clima_cols]
            media      = clima_sub.mean()
            std        = clima_sub.std().replace(0, np.nan)
            anom       = (clima_sub - media) / std

            anom_b = anom.loc[anom.index.isin(anos_bajos)].mean()
            anom_a = anom.loc[anom.index.isin(anos_altos)].mean()
            df_anom = pd.DataFrame({
                'Anomalia Z (Años Bajos)': anom_b,
                'Anomalia Z (Años Altos)': anom_a,
            })

            self.resultado.emit({
                'df_anom':      df_anom,
                'anos_bajos':   anos_bajos,
                'anos_altos':   anos_altos,
                'meses_usados': clima_cols,
                'hemisferio':   hemisferio_str,
            })
        except Exception as e:
            self._emit_error(e)


# ── WORKER: SEA ───────────────────────────────────────────────────────────────
class SEAWorker(BaseWorker):
    """
    Superposed Epoch Analysis con bootstrap.
    Resultado: dict con arrays de medias y CIs para los 4 paneles.
    """
    def __init__(self, df_crono_completa, df_serie_extraida,
                 n_extremos=5, anos_evento_manual=None,
                 ventana_sea=5, n_iter=1000,
                 col_crono='valor', col_clima=None):
        super().__init__()
        self.df_crono          = df_crono_completa
        self.df_serie          = df_serie_extraida
        self.n_extremos        = n_extremos
        self.anos_evento_manual = anos_evento_manual  # lista de años o None
        self.ventana_sea       = ventana_sea
        self.n_iter            = n_iter
        self.col_crono         = col_crono
        self.col_clima         = col_clima

    def run(self):
        try:
            # Extraemos los datos necesarios para el gráfico internamente
            # en lugar de llamar a plot_epoca_superpuesta() directamente,
            # para poder devolver los arrays al panel y graficar con MplCanvas.
            import analisis
            import numpy as np

            crono = self.df_crono.copy()
            crono.rename(columns={crono.columns[0]:'ano', crono.columns[1]:'valor'}, inplace=True)

            df_ex = self.df_serie.set_index('ano') if 'ano' in self.df_serie.columns else self.df_serie

            # Detectar col_crono automáticamente si 'valor' no existe
            col_crono = self.col_crono
            if col_crono not in df_ex.columns:
                candidatas = [c for c in df_ex.columns if c != 'ano']
                if not candidatas:
                    raise ValueError("El DataFrame no tiene columnas de datos.")
                col_crono = candidatas[0]

            cols  = [c for c in df_ex.columns if c not in ['ano', col_crono]]
            col_c = self.col_clima or (cols[0] if cols else None)
            if col_c is None:
                raise ValueError("No se encontró columna de clima en la serie extraída.")

            df_datos = df_ex[[col_crono, col_c]].dropna()

            if self.anos_evento_manual:
                # Modo manual: años definidos por el usuario
                # No hay distinción alto/bajo — todos los años son "el evento"
                anos_bajos = [a for a in self.anos_evento_manual
                              if a in df_datos.index]
                anos_altos = anos_bajos  # misma lista, se grafica como "evento"
                if not anos_bajos:
                    raise ValueError(
                        "Ningún año del evento coincide con el rango de datos.\n"
                        f"Rango disponible: {df_datos.index.min()}–{df_datos.index.max()}"
                    )
            else:
                crono_val  = df_datos[col_crono]
                anos_bajos = crono_val.nsmallest(self.n_extremos).index.tolist()
                anos_altos = crono_val.nlargest(self.n_extremos).index.tolist()
            x_axis = np.arange(-self.ventana_sea, self.ventana_sea + 1)

            def epocas(anos_evento):
                ep_c, ep_cl = [], []
                for ae in anos_evento:
                    w = range(ae - self.ventana_sea, ae + self.ventana_sea + 1)
                    ep_c.append(df_datos[col_crono].reindex(w).values)
                    ep_cl.append(df_datos[col_c].reindex(w).values)
                return ep_c, ep_cl

            ec_b, ecl_b = epocas(anos_bajos)
            ec_a, ecl_a = epocas(anos_altos)
            media_bc = np.nanmean(ec_b, axis=0)
            media_bcl= np.nanmean(ecl_b, axis=0)
            media_ac = np.nanmean(ec_a, axis=0)
            media_acl= np.nanmean(ecl_a, axis=0)

            anos_disp = df_datos.index.dropna().tolist()
            boot_bc, boot_bcl, boot_ac, boot_acl = [], [], [], []
            for _ in range(self.n_iter):
                ar = np.random.choice(anos_disp, self.n_extremos, replace=True)
                ec, ecl = epocas(ar)
                boot_bc.append(np.nanmean(ec, axis=0))
                boot_bcl.append(np.nanmean(ecl, axis=0))
                boot_ac.append(np.nanmean(ec, axis=0))
                boot_acl.append(np.nanmean(ecl, axis=0))

            def ci(arr): return (np.nanpercentile(arr, 2.5, axis=0),
                                 np.nanpercentile(arr, 97.5, axis=0))

            self.resultado.emit({
                'x': x_axis.tolist(),
                'media_bc': media_bc.tolist(),  'ci_bc': ci(boot_bc),
                'media_bcl':media_bcl.tolist(), 'ci_bcl':ci(boot_bcl),
                'media_ac': media_ac.tolist(),  'ci_ac': ci(boot_ac),
                'media_acl':media_acl.tolist(), 'ci_acl':ci(boot_acl),
                'anos_bajos': anos_bajos, 'anos_altos': anos_altos,
                'col_clima': col_c,
                'ventana': self.ventana_sea, 'n_iter': self.n_iter,
                'modo_manual': bool(self.anos_evento_manual),
                'anos_evento': anos_bajos if self.anos_evento_manual else None,
            })
        except Exception as e:
            self._emit_error(e)


# ── WORKER: RECONSTRUCCIÓN UNIVARIADA ─────────────────────────────────────────
class ReconWorker(BaseWorker):
    """
    Calibración/verificación y reconstrucción univariada.
    Resultado: {'stats': dict, 'df_recon': DataFrame, 'col_clima': str}
    """
    def __init__(self, df_crono, df_clima, mes, delta, op, preblanqueo=False,
                 validacion='ambos', criterio_arma='aic'):
        super().__init__()
        self.df_crono      = df_crono
        self.df_clima      = df_clima
        self.mes           = mes
        self.delta         = delta
        self.op            = op
        self.preblanqueo   = preblanqueo
        self.validacion    = validacion
        self.criterio_arma = criterio_arma

    def run(self):
        try:
            import analisis
            stats, df_recon, col_clima = analisis.calcular_reconstruccion(
                self.df_crono, self.df_clima,
                self.mes, self.delta, self.op,
                usa_preblanqueo=self.preblanqueo,
                validacion=self.validacion,
                criterio_arma=self.criterio_arma
            )
            self.resultado.emit({
                'stats': stats, 'df_recon': df_recon, 'col_clima': col_clima
            })
        except Exception as e:
            self._emit_error(e)


# ── WORKER: RECONSTRUCCIÓN PCR ────────────────────────────────────────────────
class PCRWorker(BaseWorker):
    """
    Calibración/verificación y reconstrucción multivariada (PCR).
    Resultado: {'stats': dict, 'df_recon': DataFrame, 'col_clima': str}
    """
    def __init__(self, lista_cronos, lista_nombres, df_clima,
                 mes, delta, op, n_comp, preblanqueo=False, criterio_arma='aic'):
        super().__init__()
        self.lista_cronos  = lista_cronos
        self.lista_nombres = lista_nombres
        self.df_clima      = df_clima
        self.mes           = mes
        self.delta         = delta
        self.op            = op
        self.n_comp        = n_comp
        self.preblanqueo   = preblanqueo
        self.criterio_arma = criterio_arma

    def run(self):
        try:
            import analisis
            stats, df_recon, col_clima = analisis.calcular_reconstruccion_pcr(
                self.lista_cronos, self.lista_nombres, self.df_clima,
                self.mes, self.delta, self.op, self.n_comp,
                usa_preblanqueo=self.preblanqueo,
                criterio_arma=self.criterio_arma
            )
            self.resultado.emit({
                'stats': stats, 'df_recon': df_recon, 'col_clima': col_clima
            })
        except Exception as e:
            self._emit_error(e)


# ── HELPER ────────────────────────────────────────────────────────────────────
def plt_close_all():
    """Cierra todas las figuras de matplotlib abiertas (evita memory leaks)."""
    try:
        import matplotlib.pyplot as plt
        plt.close('all')
    except Exception:
        pass


def leer_df(path: str) -> pd.DataFrame:
    """Lee un CSV o Excel y devuelve un DataFrame."""
    if path.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(path)
    return pd.read_csv(path, sep=None, engine='python')
