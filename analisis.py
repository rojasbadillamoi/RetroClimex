# analisis.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress, t as stats_t
from typing import Optional, Tuple, Dict, List
from matplotlib.ticker import MaxNLocator
import os # <--- Importación añadida

# --- IMPORTACIONES ESTADÍSTICAS ---
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import r2_score
from scipy.signal import lfilter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

# --- BLOQUE PARA OCULTAR AVISOS MOLESTOS ---
import warnings
from statsmodels.tools.sm_exceptions import ValueWarning, ConvergenceWarning
warnings.simplefilter('ignore', ValueWarning)
warnings.simplefilter('ignore', ConvergenceWarning)
warnings.simplefilter('ignore', FutureWarning)
# ----------------------------------------------------

# Lista de meses para los gráficos
MESES_ABREV = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']

# =============================================================================
# ANÁLISIS 6: CORRELACIONES MÓVILES
# =============================================================================
def plot_correlacion_movil(
    df: pd.DataFrame, col_crono: str = 'valor', col_clima: Optional[str] = None,
    tamano_ventana: int = 30, paso_ventana: int = 1, clima_label: Optional[str] = None,
    out_base: Optional[str] = None, save_png: bool = False, save_pdf: bool = False
) -> Tuple[Optional[str], Optional[str], pd.DataFrame]:
    
    if col_clima is None:
        cols = [c for c in df.columns if c not in ['ano', 'valor']]
        if not cols: raise ValueError("No se encontró columna de clima.")
        col_clima = cols[0]
    df_plot = df.set_index('ano') if 'ano' in df.columns else df
    df_valid = df_plot[[col_crono, col_clima]].dropna()
    min_year = df_valid.index.min(); max_year = df_valid.index.max()
    if max_year - min_year < tamano_ventana:
        raise ValueError(f"Período ({max_year-min_year} años) corto para ventana ({tamano_ventana} años).")
    resultados_r, resultados_anos = [], []
    ano_inicio = min_year
    while ano_inicio + tamano_ventana <= max_year + 1:
        ano_fin = ano_inicio + tamano_ventana - 1
        ano_central = ano_inicio + int(tamano_ventana / 2)
        df_ventana = df_valid.loc[ano_inicio:ano_fin]
        if len(df_ventana) >= 8: 
            r, p_val = pearsonr(df_ventana[col_crono], df_ventana[col_clima])
            resultados_r.append(r); resultados_anos.append(ano_central)
        ano_inicio += paso_ventana
    if not resultados_anos:
        raise ValueError("No se pudieron calcular correlaciones.")
    with plt.style.context('seaborn-v0_8-ticks'):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(resultados_anos, resultados_r, marker='o', linestyle='-', color='black', markersize=4)
        ax.axhline(0, color='grey', linestyle='--', linewidth=0.75)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.set_xlabel('Año', fontsize=12, fontweight='bold'); ax.set_ylabel('Correlación (r)', fontsize=12, fontweight='bold')
        ax.set_title(f"Correlaciones Móviles\n({clima_label or col_clima} vs Cronología, Ventana={tamano_ventana}a, Paso={paso_ventana}a)", fontsize=14)
        ax.set_xlim(min(resultados_anos), max(resultados_anos)); plt.tight_layout()
    ruta_png, ruta_pdf = None, None
    if out_base and (save_png or save_pdf):
        if save_png:
            ruta_png = f"{out_base}.png"; fig.savefig(ruta_png, dpi=300, bbox_inches='tight')
        if save_pdf:
            ruta_pdf = f"{out_base}.pdf"; fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.show()
    df_resultados = pd.DataFrame({'ano_central': resultados_anos, 'correlacion_r': resultados_r})
    return ruta_png, ruta_pdf, df_resultados

# =============================================================================
# ANÁLISIS 5 (T): CÁLCULO DE TENDENCIA
# =============================================================================
def calcular_tendencia(df: pd.DataFrame, col_crono: str = 'valor', col_clima: Optional[str] = None) -> Tuple[Dict, pd.DataFrame]:
    if col_clima is None:
        cols = [c for c in df.columns if c not in ['ano', 'valor']]
        if not cols: raise ValueError("No se encontró columna de clima.")
        col_clima = cols[0]
    if 'ano' in df.columns: df_reg = df.copy()
    else: df_reg = df.reset_index().rename(columns={'index': 'ano'})
    df_valid = df_reg[['ano', col_crono, col_clima]].dropna()
    if len(df_valid) < 3: raise ValueError("Datos insuficientes.")
    anos_valid = df_valid['ano']; crono_series = df_valid[col_crono]; clima_series = df_valid[col_clima]
    res_crono = linregress(anos_valid, crono_series); res_clima = linregress(anos_valid, clima_series)
    stats = {
        "crono": { "pendiente": res_crono.slope, "intercepto": res_crono.intercept, "valor_p": res_crono.pvalue, "valor_r": res_crono.rvalue },
        "clima": { "pendiente": res_clima.slope, "intercepto": res_clima.intercept, "valor_p": res_clima.pvalue, "valor_r": res_clima.rvalue },
        "n_anos": len(df_valid)
    }
    return stats, df_valid

# =============================================================================
# ANÁLISIS 5 (T): GRÁFICO DE TENDENCIA
# =============================================================================
def plot_tendencia(stats: Dict, df_valid: pd.DataFrame, col_crono: str, col_clima: str, crono_label: str, clima_label: str, out_base: Optional[str] = None, save_png: bool = False, save_pdf: bool = False) -> Tuple[Optional[str], Optional[str]]:
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10, 8), sharex=True)
    anos = df_valid['ano']; stats_crono = stats['crono']
    tendencia_crono = stats_crono['pendiente'] * anos + stats_crono['intercepto']
    p_crono_str = f"p = {stats_crono['valor_p']:.3f}" if stats_crono['valor_p'] >= 0.001 else f"p < 0.001"
    ax1.plot(anos, df_valid[col_crono], color='black', linewidth=1.5, label='Datos')
    ax1.plot(anos, tendencia_crono, color='red', linestyle='--', linewidth=2, label=f"Tendencia (p={p_crono_str})")
    ax1.set_ylabel('Índice de Ancho de Anillos', fontweight='bold')
    ax1.set_title(f'Tendencia: {crono_label}', fontsize=12, loc='left')
    ax1.legend(frameon=False); ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
    stats_clima = stats['clima']
    tendencia_clima = stats_clima['pendiente'] * anos + stats_clima['intercepto']
    p_clima_str = f"p = {stats_clima['valor_p']:.3f}" if stats_clima['valor_p'] >= 0.001 else f"p < 0.001"
    ax2.plot(anos, df_valid[col_clima], color='blue', linewidth=1.5, label='Datos', alpha=0.8)
    ax2.plot(anos, tendencia_clima, color='red', linestyle='--', linewidth=2, label=f"Tendencia (p={p_clima_str})")
    ax2.set_ylabel(clima_label, fontweight='bold', color='blue')
    ax2.tick_params(axis='y', colors='blue')
    ax2.set_title(f'Tendencia: {clima_label}', fontsize=12, loc='left')
    ax2.set_xlabel('Año', fontweight='bold')
    ax2.legend(frameon=False); ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    fig.suptitle(f"Análisis de Tendencias Lineales (n={stats['n_anos']} años)", fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    ruta_png, ruta_pdf = None, None
    if out_base and (save_png or save_pdf):
        if save_png:
            ruta_png = f"{out_base}.png"; fig.savefig(ruta_png, dpi=300, bbox_inches='tight')
        if save_pdf:
            ruta_pdf = f"{out_base}.pdf"; fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.show()
    return ruta_png, ruta_pdf

# =============================================================================
# ANÁLISIS 7: AÑOS EXTREMOS (CÁLCULO)
# =============================================================================
def analisis_anos_extremos(df_crono: pd.DataFrame, df_clima: pd.DataFrame, n_extremos: int = 5) -> Tuple[pd.DataFrame, List[int], List[int]]:
    crono_proc = df_crono.copy()
    crono_proc.rename(columns={ crono_proc.columns[0]: 'ano', crono_proc.columns[1]: 'valor' }, inplace=True)
    clima_proc = df_clima.copy()
    clima_proc.rename(columns={ clima_proc.columns[0]: 'ano' }, inplace=True)
    df_merged = pd.merge(crono_proc, clima_proc, on='ano', how='inner')
    if len(df_merged) < n_extremos * 2:
        raise ValueError(f"No hay suficientes años comunes ({len(df_merged)}) para analizar {n_extremos} años extremos.")
    crono_val = df_merged.set_index('ano')['valor'].dropna()
    anos_bajos = crono_val.nsmallest(n_extremos).index.tolist()
    anos_altos = crono_val.nlargest(n_extremos).index.tolist()
    clima_proc = df_merged.set_index('ano'); clima_meses = clima_proc[MESES_ABREV] 
    clima_mean = clima_meses.mean(); clima_std = clima_meses.std()
    clima_anom = (clima_meses - clima_mean) / clima_std
    anom_bajos_df = clima_anom.loc[clima_anom.index.isin(anos_bajos)]
    anom_altos_df = clima_anom.loc[clima_anom.index.isin(anos_altos)]
    anom_bajos_mean = anom_bajos_df.mean(); anom_altos_mean = anom_altos_df.mean()
    df_final = pd.DataFrame({'Anomalia Z (Años Bajos)': anom_bajos_mean, 'Anomalia Z (Años Altos)': anom_altos_mean})
    return df_final, anos_bajos, anos_altos

# =============================================================================
# ANÁLISIS 7: AÑOS EXTREMOS (GRÁFICO)
# =============================================================================
def plot_anos_extremos(df_anomalias: pd.DataFrame, anos_bajos: List[int], anos_altos: List[int], clima_label: str, out_base: Optional[str] = None, save_png: bool = False, save_pdf: bool = False) -> Tuple[Optional[str], Optional[str]]:
    with plt.style.context('seaborn-v0_8-ticks'):
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10, 8), sharex=True)
        meses = df_anomalias.index; anos_bajos.sort(); anos_altos.sort()
        col_bajos = 'Anomalia Z (Años Bajos)'
        colores_bajos = ['blue' if x < 0 else 'red' for x in df_anomalias[col_bajos]]
        ax1.bar(meses, df_anomalias[col_bajos], color=colores_bajos, alpha=0.7)
        ax1.axhline(0, color='grey', linestyle='--', linewidth=1)
        ax1.set_ylabel("Anomalía (Z-score)", fontweight='bold')
        anos_bajos_str = ", ".join(map(str, anos_bajos))
        ax1.set_title(f"Años de Crecimiento Bajo (n={len(anos_bajos)}) | {anos_bajos_str}", loc='left')
        ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
        col_altos = 'Anomalia Z (Años Altos)'
        colores_altos = ['blue' if x < 0 else 'red' for x in df_anomalias[col_altos]]
        ax2.bar(meses, df_anomalias[col_altos], color=colores_altos, alpha=0.7)
        ax2.axhline(0, color='grey', linestyle='--', linewidth=1)
        ax2.set_ylabel("Anomalía (Z-score)", fontweight='bold')
        anos_altos_str = ", ".join(map(str, anos_altos))
        ax2.set_title(f"Años de Crecimiento Alto (n={len(anos_altos)}) | {anos_altos_str}", loc='left')
        ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
        fig.suptitle(f"Análisis de Años Extremos vs Anomalías de {clima_label}", fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    ruta_png, ruta_pdf = None, None
    if out_base and (save_png or save_pdf):
        if save_png:
            ruta_png = f"{out_base}.png"; fig.savefig(ruta_png, dpi=300, bbox_inches='tight')
        if save_pdf:
            ruta_pdf = f"{out_base}.pdf"; fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.show()
    return ruta_png, ruta_pdf

# =============================================================================
# ANÁLISIS 5 (E): ÉPOCA SUPERPUESTA (GRÁFICO)
# =============================================================================
def plot_epoca_superpuesta(df_crono_completa: pd.DataFrame, df_serie_extraida: pd.DataFrame, col_crono: str = 'valor', col_clima: Optional[str] = None, n_extremos: int = 5, ventana_sea: int = 5, n_iteraciones: int = 1000, crono_label: str = 'Cronología', clima_label: str = 'Clima', out_base: Optional[str] = None, save_png: bool = False, save_pdf: bool = False) -> Tuple[Optional[str], Optional[str]]:
    crono_proc = df_crono_completa.copy()
    crono_proc.rename(columns={crono_proc.columns[0]: 'ano', crono_proc.columns[1]: 'valor'}, inplace=True)
    if col_clima is None:
        cols = [c for c in df_serie_extraida.columns if c not in ['ano', col_crono]]
        if not cols: raise ValueError("No se encontró columna de clima.")
        col_clima = cols[0]
    df_ex_proc = df_serie_extraida.set_index('ano') if 'ano' in df_serie_extraida.columns else df_serie_extraida
    df_datos = df_ex_proc[[col_crono, col_clima]].dropna()
    crono_val = df_datos[col_crono]
    anos_bajos = crono_val.nsmallest(n_extremos).index.tolist()
    anos_altos = crono_val.nlargest(n_extremos).index.tolist()
    x_axis = np.arange(-ventana_sea, ventana_sea + 1)
    epocas_bajas_crono, epocas_bajas_clima = [], []
    epocas_altas_crono, epocas_altas_clima = [], []
    for ano_evento in anos_bajos:
        anos_ventana = range(ano_evento - ventana_sea, ano_evento + ventana_sea + 1)
        epocas_bajas_crono.append(df_datos[col_crono].reindex(anos_ventana).values)
        epocas_bajas_clima.append(df_datos[col_clima].reindex(anos_ventana).values)
    for ano_evento in anos_altos:
        anos_ventana = range(ano_evento - ventana_sea, ano_evento + ventana_sea + 1)
        epocas_altas_crono.append(df_datos[col_crono].reindex(anos_ventana).values)
        epocas_altas_clima.append(df_datos[col_clima].reindex(anos_ventana).values)
    media_bajas_crono = np.nanmean(np.array(epocas_bajas_crono), axis=0)
    media_bajas_clima = np.nanmean(np.array(epocas_bajas_clima), axis=0)
    media_altas_crono = np.nanmean(np.array(epocas_altas_crono), axis=0)
    media_altas_clima = np.nanmean(np.array(epocas_altas_clima), axis=0)
    anos_disponibles = df_datos.index.dropna().tolist()
    boot_bajas_crono, boot_bajas_clima = [], []
    boot_altas_crono, boot_altas_clima = [], []
    for _ in range(n_iteraciones):
        anos_aleatorios = np.random.choice(anos_disponibles, n_extremos, replace=True)
        epoca_aleatoria_crono, epoca_aleatoria_clima = [], []
        for ano_evento in anos_aleatorios:
            anos_ventana = range(ano_evento - ventana_sea, ano_evento + ventana_sea + 1)
            epoca_aleatoria_crono.append(df_datos[col_crono].reindex(anos_ventana).values)
            epoca_aleatoria_clima.append(df_datos[col_clima].reindex(anos_ventana).values)
        boot_bajas_crono.append(np.nanmean(np.array(epoca_aleatoria_crono), axis=0))
        boot_bajas_clima.append(np.nanmean(np.array(epoca_aleatoria_clima), axis=0))
        boot_altas_crono.append(np.nanmean(np.array(epoca_aleatoria_crono), axis=0))
        boot_altas_clima.append(np.nanmean(np.array(epoca_aleatoria_clima), axis=0))
    ci_bajas_crono_inf = np.nanpercentile(np.array(boot_bajas_crono), 2.5, axis=0)
    ci_bajas_crono_sup = np.nanpercentile(np.array(boot_bajas_crono), 97.5, axis=0)
    ci_bajas_clima_inf = np.nanpercentile(np.array(boot_bajas_clima), 2.5, axis=0)
    ci_bajas_clima_sup = np.nanpercentile(np.array(boot_bajas_clima), 97.5, axis=0)
    ci_altas_crono_inf = np.nanpercentile(np.array(boot_altas_crono), 2.5, axis=0)
    ci_altas_crono_sup = np.nanpercentile(np.array(boot_altas_crono), 97.5, axis=0)
    ci_altas_clima_inf = np.nanpercentile(np.array(boot_altas_clima), 2.5, axis=0)
    ci_altas_clima_sup = np.nanpercentile(np.array(boot_altas_clima), 97.5, axis=0)
    with plt.style.context('seaborn-v0_8-ticks'):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(nrows=2, ncols=2, figsize=(12, 8))
        color_banda = 'lightblue' 
        ax1.plot(x_axis, media_bajas_crono, 'k-', marker='.', zorder=10, label='Media del Evento')
        ax1.fill_between(x_axis, ci_bajas_crono_inf, ci_bajas_crono_sup, color=color_banda, alpha=0.3, zorder=1, label='95% CI (azar)')
        ax1.set_title(f'Cronología ({crono_label})', loc='left'); ax1.set_ylabel('Índice de Ancho de Anillos', fontweight='bold')
        ax1.text(0.02, 0.98, f"Años de Crecimiento Bajo (n={len(anos_bajos)})", transform=ax1.transAxes, ha='left', va='top', fontweight='bold')
        ax2.plot(x_axis, media_bajas_clima, 'b--', marker='.', zorder=10)
        ax2.fill_between(x_axis, ci_bajas_clima_inf, ci_bajas_clima_sup, color=color_banda, alpha=0.3, zorder=1)
        ax2.set_title(f'Clima ({clima_label})', loc='left'); ax2.set_ylabel(clima_label, fontweight='bold', color='blue'); ax2.tick_params(axis='y', colors='blue')
        ax3.plot(x_axis, media_altas_crono, 'k-', marker='.', zorder=10)
        ax3.fill_between(x_axis, ci_altas_crono_inf, ci_altas_crono_sup, color=color_banda, alpha=0.3, zorder=1)
        ax3.set_ylabel('Índice de Ancho de Anillos', fontweight='bold'); ax3.set_xlabel('Lag (años)', fontweight='bold')
        ax3.text(0.02, 0.98, f"Años de Crecimiento Alto (n={len(anos_altos)})", transform=ax3.transAxes, ha='left', va='top', fontweight='bold')
        ax4.plot(x_axis, media_altas_clima, 'b--', marker='.', zorder=10)
        ax4.fill_between(x_axis, ci_altas_clima_inf, ci_altas_clima_sup, color=color_banda, alpha=0.3, zorder=1)
        ax4.set_xlabel('Lag (años)', fontweight='bold'); ax4.set_ylabel(clima_label, fontweight='bold', color='blue'); ax4.tick_params(axis='y', colors='blue')
        ax1.legend(loc='lower right', frameon=False)
        for ax in [ax1, ax2, ax3, ax4]:
            ax.axvline(0, color='red', linestyle=':', linewidth=1.0)
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            ax.set_xticks(x_axis[::2])
        fig.suptitle(f"Análisis de Época Superpuesta (SEA) con Bootstrap ({n_iteraciones} iter.)", fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    ruta_png, ruta_pdf = None, None
    if out_base and (save_png or save_pdf):
        if save_png:
            ruta_png = f"{out_base}.png"; fig.savefig(ruta_png, dpi=300, bbox_inches='tight')
        if save_pdf:
            ruta_pdf = f"{out_base}.pdf"; fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.show()
    return ruta_png, ruta_pdf


# =============================================================================
# ANÁLISIS 8: FUNCIONES DE RECONSTRUCCIÓN
# =============================================================================
def _preparar_serie_clima(
    df_clima: pd.DataFrame, 
    mes_objetivo: str, 
    delta: int, 
    op: str = 'mean'
) -> pd.Series:
    """
    Toma el df de clima bruto (12 meses) y crea una serie estacional (ej. fEne_d2).
    """
    clima_proc = df_clima.copy()
    clima_proc.rename(columns={clima_proc.columns[0]: 'ano'}, inplace=True)
    
    meses_prev = [f'p{m}' for m in MESES_ABREV[4:]]
    meses_curr = MESES_ABREV[:]
    meses_fut  = [f'f{m}' for m in MESES_ABREV[:4]]
    nombres_ventana_24 = meses_prev + meses_curr + meses_fut

    parte_prev = clima_proc.iloc[:, 5:13].shift(1)
    parte_curr = clima_proc.iloc[:, 1:13]
    parte_fut  = clima_proc.iloc[:, 1:5].shift(-1)
    
    xrc = pd.concat([parte_prev, parte_curr, parte_fut], axis=1)
    xrc.columns = nombres_ventana_24
    xrc.index = clima_proc['ano']
    
    if mes_objetivo not in nombres_ventana_24:
        raise ValueError(f"Mes objetivo '{mes_objetivo}' no es un nombre válido (ej. 'Ene', 'pAgo', 'fMar')")
        
    i_mes_fin = nombres_ventana_24.index(mes_objetivo)
    i_mes_inicio = i_mes_fin - delta
    
    if i_mes_inicio < 0:
        raise ValueError(f"Delta ({delta}) demasiado grande para el mes {mes_objetivo}.")

    ventana_cols = xrc.iloc[:, i_mes_inicio : (i_mes_fin + 1)]

    if op == 'mean': serie_estacional = ventana_cols.mean(axis=1)
    elif op == 'sum': serie_estacional = ventana_cols.sum(axis=1)
    else: raise ValueError(f"Operación '{op}' no reconocida.")

    # mean() y sum() de pandas ignoran los NaN, así que los años de borde (donde
    # la ventana se sale del registro) saldrían calculados con menos meses de los
    # pedidos y el dropna() de abajo ya no los quitaría. Se anulan a mano.
    serie_estacional = serie_estacional.where(ventana_cols.notna().all(axis=1))

    serie_estacional.name = f"Clima_{mes_objetivo}_d{delta}"
    return serie_estacional.dropna()

def _calcular_estadisticas_verificacion(reales, estimados, media_calibracion):
    """
    Calcula R2, RE, CE, Prueba de Signos y Prueba de Producto de Medias.

    RE y CE comparten el numerador (suma de cuadrados del error) pero difieren en
    el modelo nulo con que se comparan: RE usa la media del período de
    calibración y CE la media del propio período de verificación. CE es el más
    exigente de los dos. Ver rederr.m de Meko y Fritts et al. (1990) ec. 4.39.
    """
    reales_np = np.array(reales); estimados_np = np.array(estimados)
    # R2 de verificación = correlación de Pearson al cuadrado. No usar r2_score:
    # esa fórmula es en realidad la de CE, no la de r².
    if len(reales_np) > 1 and np.std(reales_np) > 0 and np.std(estimados_np) > 0:
        r_cuadrado = pearsonr(reales_np, estimados_np)[0] ** 2
    else:
        r_cuadrado = np.nan
    numerador_re = np.sum((reales_np - estimados_np) ** 2)
    denominador_re = np.sum((reales_np - media_calibracion) ** 2)
    if denominador_re == 0: re = -np.inf
    else: re = 1 - (numerador_re / denominador_re)
    # CE: mismo error, pero el modelo nulo es la media de la verificación
    denominador_ce = np.sum((reales_np - np.mean(reales_np)) ** 2) if len(reales_np) else 0
    if denominador_ce == 0: ce = -np.inf
    else: ce = 1 - (numerador_re / denominador_ce)
    reales_dev = reales_np - media_calibracion
    estimados_dev = estimados_np - media_calibracion
    aciertos = np.sum((reales_dev * estimados_dev) > 0)
    total_valido = len(reales_dev)
    aciertos_pct = (aciertos / total_valido) * 100 if total_valido > 0 else 0
    producto = reales_dev * estimados_dev
    prod_pos = producto[producto > 0]; prod_neg = producto[producto < 0]
    t_pmt = np.nan
    if len(prod_pos) > 1 and len(prod_neg) > 1:
        media_pos = np.mean(prod_pos); media_neg = np.mean(prod_neg)
        var_pos = np.var(prod_pos, ddof=1); var_neg = np.var(prod_neg, ddof=1)
        n_pos = len(prod_pos); n_neg = len(prod_neg)
        denominador_t = np.sqrt((var_pos / n_pos) + (var_neg / n_neg))
        if denominador_t > 0:
            t_pmt = (media_pos - np.abs(media_neg)) / denominador_t
    return {"R2": r_cuadrado, "RE": re, "CE": ce, "Aciertos_Pct": aciertos_pct, "t_PMT": t_pmt}

# Órdenes candidatos para el pre-blanqueo. armawht1.m de Meko admite AR o ARMA
# con p+q <= 3 y elige por FPE de Akaike; acá se usa AIC sobre el mismo espacio.
_ORDENES_ARMA = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 0, 1), (2, 0, 1)]


def _get_arma_modelo(series: pd.Series, criterio: str = 'aic'):
    """
    Ajusta el mejor modelo ARMA y devuelve el modelo y sus residuos.

    criterio: 'aic' penaliza 2 por parámetro y es el equivalente al FPE que usa
              armawht1.m de Meko. Es eficiente para predicción pero elige un
              orden de más en ~1 de cada 4 series (verificado por Monte Carlo
              con AR(1) sintético: acierta 45/60 contra 59/60 de BIC).
              'bic' penaliza ln(n) por parámetro -- con n≈900 eso es 3,4 veces
              más duro -- y es consistente para identificar el orden verdadero.

    Se descartan los ajustes que no converjan: su verosimilitud no es un máximo
    y por lo tanto su AIC/BIC no es comparable ni sus residuos son un filtro
    válido. Si gana el orden (0,0,0) la serie no tiene persistencia que valga la
    pena remover y los "residuos" son la serie centrada: no se pre-blanquea.
    """
    if criterio not in ('aic', 'bic'):
        raise ValueError(f"Criterio de orden ARMA '{criterio}' no reconocido (use 'aic' o 'bic').")

    original_index = series.index
    series_vals = np.asarray(series.values, dtype=float)

    mejor, mejor_puntaje = None, np.inf
    for orden in _ORDENES_ARMA:
        try:
            m = ARIMA(series_vals, order=orden).fit()
        except Exception:
            continue
        if orden != (0, 0, 0) and not getattr(m, 'mle_retvals', {}).get('converged', True):
            continue
        puntaje = m.aic if criterio == 'aic' else m.bic
        if np.isfinite(puntaje) and puntaje < mejor_puntaje:
            mejor, mejor_puntaje = m, puntaje
    if mejor is None:                       # ningún orden convergió
        mejor = ARIMA(series_vals, order=(0, 0, 0)).fit()

    residuos = pd.Series(mejor.resid, index=original_index, name=f"{series.name}_resid")
    return mejor, residuos


def _preblanquear_predictor(serie: pd.Series, criterio: str = 'aic') -> Tuple[pd.Series, str]:
    """
    Pre-blanquea una cronología, igual que armawht1.m en geosa11.m.

    El modelo se ajusta sobre TODA la cronología disponible (no sólo el período
    de calibración): la persistencia es una propiedad biológica del árbol y se
    estima mejor con la serie completa. Devuelve los residuos re-centrados en la
    media original para que la regresión conserve la escala del predictor.
    """
    serie = serie.dropna()
    modelo, residuos = _get_arma_modelo(serie, criterio)
    orden = modelo.model.order
    etiqueta_criterio = criterio.upper()
    if orden == (0, 0, 0):
        return serie, f"sin pre-blanqueo ({etiqueta_criterio} eligió orden 0)"
    return residuos + serie.mean(), f"ARMA{orden[0]},{orden[2]} ({etiqueta_criterio})"

def _entrenar_y_predecir_uni(df_entrenamiento, df_verificacion, col_crono, col_clima):
    """
    Helper para regresión Univariada (1 crono).

    El pre-blanqueo, si se pidió, ya se aplicó sobre la cronología antes de
    llegar acá (ver _preblanquear_predictor), así que esto es siempre OLS.
    """
    df_entrenamiento = df_entrenamiento.dropna(); df_verificacion = df_verificacion.dropna()
    media_clima_entrenamiento = df_entrenamiento[col_clima].mean()
    reg = linregress(df_entrenamiento[col_crono], df_entrenamiento[col_clima])
    clima_estimado = reg.intercept + reg.slope * df_verificacion[col_crono]
    clima_real = df_verificacion[col_clima]
    return clima_real.values, clima_estimado.values, media_clima_entrenamiento

def _validacion_loocv(x_cal: np.ndarray, y_cal: np.ndarray) -> Dict:
    """
    Validación cruzada leave-one-out sobre el período de calibración completo.

    Es el esquema que usa geosa11.m de Meko y el script de LOOCV de Shah: se
    reajusta la recta n veces dejando un año fuera cada vez y se predice ese año
    con el modelo que no lo vio. Aprovecha los n años completos, a diferencia de
    la partición por mitades, que sólo calibra con n/2. Como contrapartida, no
    detecta pérdida de habilidad por no-estacionariedad: conviene reportar ambas.
    """
    n = len(y_cal)
    estimados = np.full(n, np.nan)
    for i in range(n):
        mask = np.ones(n, dtype=bool); mask[i] = False
        reg = linregress(x_cal[mask], y_cal[mask])
        estimados[i] = reg.intercept + reg.slope * x_cal[i]
    # En LOOCV el período de verificación es el de calibración, así que RE y CE
    # se miden contra la misma media y coinciden por construcción.
    stats = _calcular_estadisticas_verificacion(y_cal, estimados, np.mean(y_cal))
    err = y_cal - estimados
    stats["RMSE_Validacion"] = float(np.sqrt(np.mean(err ** 2)))
    stats["estimados"] = estimados
    return stats


def _incertidumbre_prediccion(
    x_cal: np.ndarray, y_cal: np.ndarray, x_full: pd.Series, n_param: int = 1
) -> Dict:
    """
    Error estándar de predicción año a año e indicador de extrapolación.

    Sigue Weisberg (1985) ec. 9.2, igual que sepred2.m: sep = s * sqrt(1 + h),
    donde h es el leverage del año a predecir. Para una regresión de un solo
    predictor h tiene forma cerrada, 1/n + (x0 - x̄)²/Sxx, que es lo que el
    toolbox de Meko aproxima con el elipsoide mínimo de mce1.m.
    """
    n = len(y_cal)
    reg = linregress(x_cal, y_cal)
    resid = y_cal - (reg.intercept + reg.slope * x_cal)
    # grados de libertad: n - 1 (intercepto) - n_param (pendientes)
    se_est = float(np.sqrt(np.sum(resid ** 2) / (n - 1 - n_param)))

    media_x = float(np.mean(x_cal))
    sxx = float(np.sum((x_cal - media_x) ** 2))
    leverage = 1.0 / n + (x_full - media_x) ** 2 / sxx
    sep = se_est * np.sqrt(1.0 + leverage)

    # Un año es extrapolación si su predictor cae fuera del rango calibrado
    extrapolacion = (x_full < np.min(x_cal)) | (x_full > np.max(x_cal))

    r2 = reg.rvalue ** 2
    r2_aj = 1 - ((n - 1) / (n - n_param - 1)) * (1 - r2)
    # Durbin-Watson sobre los residuos de calibración
    dw = float(np.sum(np.diff(resid) ** 2) / np.sum(resid ** 2))

    return {
        "SE_Estimacion": se_est,
        "R2_Ajustado": float(r2_aj),
        "Durbin_Watson": dw,
        "sep": sep,
        "extrapolacion": extrapolacion,
        "N_Extrapolados": int(extrapolacion.sum()),
    }


def calcular_reconstruccion(
    df_crono_completa: pd.DataFrame,
    df_clima: pd.DataFrame,
    mes_objetivo: str, delta: int, op: str,
    col_crono: str = 'valor', usa_preblanqueo: bool = False,
    validacion: str = 'ambos', nivel_ic: float = 0.95,
    criterio_arma: str = 'aic'
) -> Tuple[Dict, pd.DataFrame, str]:
    """
    Realiza la calibración/verificación y reconstrucción Univariada.

    validacion:    'loocv' (leave-one-out, como MATLAB y el script de Jeff),
                   'mitades' (partición 50/50, prueba de estabilidad temporal),
                   'ambos' (por defecto; reporta las dos).
    nivel_ic:      nivel del intervalo de predicción que se agrega al df de salida.
    criterio_arma: 'aic' o 'bic' para elegir el orden del pre-blanqueo.
    """
    serie_clima = _preparar_serie_clima(df_clima, mes_objetivo, delta, op)
    col_clima = serie_clima.name
    
    crono_proc_simple = df_crono_completa.copy()
    crono_proc_simple.rename(columns={crono_proc_simple.columns[0]: 'ano', crono_proc_simple.columns[1]: col_crono}, inplace=True)
    crono_proc_simple.set_index('ano', inplace=True)

    # Pre-blanqueo al estilo de geosa11.m: se aplica SÓLO al predictor y antes de
    # todo lo demás. Así la regresión sigue siendo OLS y el leverage, el error
    # estándar de predicción y el LOOCV siguen describiendo el modelo real.
    modelo_pw = "no"
    if usa_preblanqueo:
        serie_pw, modelo_pw = _preblanquear_predictor(crono_proc_simple[col_crono], criterio_arma)
        crono_proc_simple = crono_proc_simple.reindex(serie_pw.index)
        crono_proc_simple[col_crono] = serie_pw

    df_ex_proc = pd.merge(crono_proc_simple[[col_crono]], serie_clima, left_index=True, right_index=True, how='right')
    
    df_calibracion = df_ex_proc[[col_crono, col_clima]].dropna()
    if len(df_calibracion) < 20:
        raise ValueError(f"Período de calibración muy corto ({len(df_calibracion)} años).")
    
    df_calibracion.index = df_calibracion.index.astype(int)
    
    if validacion not in ('loocv', 'mitades', 'ambos'):
        raise ValueError(f"Método de validación '{validacion}' no reconocido.")

    stats_verificacion = {"Metodo_Validacion": validacion}

    if validacion in ('mitades', 'ambos'):
        n_total = len(df_calibracion); n_mitad = n_total // 2
        df_mitad1 = df_calibracion.iloc[:n_mitad]; df_mitad2 = df_calibracion.iloc[n_mitad:]
        reales1, estimados1, media_cal1 = _entrenar_y_predecir_uni(df_mitad1, df_mitad2, col_crono, col_clima)
        stats1 = _calcular_estadisticas_verificacion(reales1, estimados1, media_cal1)
        reales2, estimados2, media_cal2 = _entrenar_y_predecir_uni(df_mitad2, df_mitad1, col_crono, col_clima)
        stats2 = _calcular_estadisticas_verificacion(reales2, estimados2, media_cal2)
        stats_verificacion.update({
            "Periodo 1 (Entrena)": f"{df_mitad1.index.min()}-{df_mitad1.index.max()}",
            "Periodo 2 (Verifica)": f"{df_mitad2.index.min()}-{df_mitad2.index.max()}",
            "R2_Verif_2": stats1["R2"], "RE_Verif_2": stats1["RE"], "CE_Verif_2": stats1["CE"],
            "Aciertos_Pct_2": stats1["Aciertos_Pct"], "t_PMT_2": stats1["t_PMT"],
            "Periodo 1 (Verifica)": f"{df_mitad1.index.min()}-{df_mitad1.index.max()}",
            "Periodo 2 (Entrena)": f"{df_mitad2.index.min()}-{df_mitad2.index.max()}",
            "R2_Verif_1": stats2["R2"], "RE_Verif_1": stats2["RE"], "CE_Verif_1": stats2["CE"],
            "Aciertos_Pct_1": stats2["Aciertos_Pct"], "t_PMT_1": stats2["t_PMT"],
        })

    df_calibracion_final = df_calibracion.dropna()

    if validacion in ('loocv', 'ambos'):
        loo = _validacion_loocv(df_calibracion_final[col_crono].values,
                                df_calibracion_final[col_clima].values)
        stats_verificacion.update({
            "Periodo_LOOCV": f"{df_calibracion_final.index.min()}-{df_calibracion_final.index.max()}",
            "N_LOOCV": len(df_calibracion_final),
            "R2_LOOCV": loo["R2"], "RE_LOOCV": loo["RE"], "CE_LOOCV": loo["CE"],
            "Aciertos_Pct_LOOCV": loo["Aciertos_Pct"], "t_PMT_LOOCV": loo["t_PMT"],
            "RMSE_Validacion": loo["RMSE_Validacion"],
        })
    # Modelo final: siempre OLS sobre el predictor (pre-blanqueado o no)
    reg_final = linregress(df_calibracion_final[col_crono], df_calibracion_final[col_clima])
    crono_completa_val = crono_proc_simple[col_crono].dropna()
    clima_reconstruido = reg_final.intercept + reg_final.slope * crono_completa_val
    clima_reconstruido.name = "Clima_Reconstruido"
    stats_verificacion["R2_Calibracion_Total"] = reg_final.rvalue ** 2
    stats_verificacion["Modelo_Preblanqueo"] = modelo_pw

    df_final_recon = pd.DataFrame(clima_reconstruido)
    df_final_recon['Clima_Real'] = serie_clima
    df_final_recon.index = df_final_recon.index.astype(int)

    crono_recon = crono_proc_simple[col_crono].dropna()
    crono_recon.index = crono_recon.index.astype(int)
    inc = _incertidumbre_prediccion(
        df_calibracion_final[col_crono].values,
        df_calibracion_final[col_clima].values,
        crono_recon)
    gl = len(df_calibracion_final) - 2
    t_crit = float(stats_t.ppf(0.5 + nivel_ic / 2.0, gl))
    df_final_recon['SE_Prediccion'] = inc["sep"]
    df_final_recon['IC_inferior'] = df_final_recon['Clima_Reconstruido'] - t_crit * inc["sep"]
    df_final_recon['IC_superior'] = df_final_recon['Clima_Reconstruido'] + t_crit * inc["sep"]
    df_final_recon['Extrapolacion'] = inc["extrapolacion"].reindex(df_final_recon.index)
    for k in ("SE_Estimacion", "R2_Ajustado", "Durbin_Watson", "N_Extrapolados"):
        stats_verificacion[k] = inc[k]
    stats_verificacion["Nivel_IC"] = nivel_ic

    return stats_verificacion, df_final_recon, col_clima

def plot_reconstruccion(
    df_recon: pd.DataFrame,
    stats: Dict,
    crono_label: str,
    clima_label: str,
    out_base: Optional[str] = None,
    save_png: bool = False,
    save_pdf: bool = False
) -> Tuple[Optional[str], Optional[str]]:
    """
    Grafica la serie reconstruida (larga) vs la real (corta).
    """
    with plt.style.context('seaborn-v0_8-ticks'):
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # --- CAMBIOS DE ETIQUETA ---
        ax.plot(df_recon.index, df_recon['Clima_Reconstruido'], color='black', linewidth=1.5, label='Reconstrucción')
        ax.plot(df_recon.index, df_recon['Clima_Real'], color='blue', linewidth=1.2, label='Datos Instrumentales')
        
        ax.set_xlabel('Año', fontsize=12, fontweight='bold')
        ax.set_ylabel(clima_label, fontsize=12, fontweight='bold') # Ya viene limpio
        ax.set_title(f'Reconstrucción de {clima_label} basada en {crono_label}', fontsize=16, pad=20)
        # ---------------------------

        r2_total = stats.get("R2_Calibracion_Total", 0.0)
        ax.text(0.02, 0.98, f"R² Calibración Total = {r2_total:.3f}", 
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                verticalalignment='top', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        ax.legend(loc='upper right', frameon=False)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        plt.tight_layout()
    ruta_png, ruta_pdf = None, None
    if out_base and (save_png or save_pdf):
        if save_png:
            ruta_png = f"{out_base}.png"; fig.savefig(ruta_png, dpi=300, bbox_inches='tight')
        if save_pdf:
            ruta_pdf = f"{out_base}.pdf"; fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
    plt.show()
    return ruta_png, ruta_pdf

# =============================================================================
# ¡FUNCIONES DE RECONSTRUCCIÓN MULTIVARIADA (PCR) ACTUALIZADAS!
# =============================================================================

def _ajustar_pcr(X_ent: np.ndarray, y_ent: np.ndarray, k: int):
    """Escala, extrae k componentes y ajusta la regresión. Devuelve un predictor."""
    scaler = StandardScaler().fit(X_ent)
    pca = PCA(n_components=k).fit(scaler.transform(X_ent))
    lm = LinearRegression().fit(pca.transform(scaler.transform(X_ent)), y_ent)
    def predecir(X):
        return lm.predict(pca.transform(scaler.transform(X)))
    return predecir, scaler, pca, lm


def curva_loocv_pcr(X: np.ndarray, y: np.ndarray, max_comp: int) -> List[Dict]:
    """
    RE/CE por validación cruzada leave-one-out para 1..max_comp componentes.

    Es el criterio con que geosa11.m decide cuántos predictores entran (RMSEv por
    paso). El R² de calibración siempre sube al agregar componentes, así que no
    sirve para elegir: el máximo de esta curva sí.
    """
    n = len(y)
    max_comp = int(min(max_comp, X.shape[1], n - 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    curva = []
    for k in range(1, max_comp + 1):
        pred = np.empty(n)
        for i in range(n):
            m = np.ones(n, dtype=bool); m[i] = False
            f, *_ = _ajustar_pcr(X[m], y[m], k)
            pred[i] = f(X[i:i + 1])[0]
        err = y - pred
        sse = float(np.sum(err ** 2))
        # calibración con todos los años, para contrastar
        f_cal, *_ = _ajustar_pcr(X, y, k)
        r2_cal = 1 - float(np.sum((y - f_cal(X)) ** 2)) / sst
        curva.append({
            "n_componentes": k,
            "R2_Calibracion": r2_cal,
            "RE": 1 - sse / sst,          # en LOOCV RE y CE coinciden
            "RMSE": float(np.sqrt(sse / n)),
        })
    return curva


def _entrenar_y_predecir_multi(
    df_entrenamiento: pd.DataFrame,
    df_verificacion: pd.DataFrame,
    cols_crono: List[str],
    col_clima: str,
    n_componentes: int
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Helper para regresión múltiple (PCR).

    El pre-blanqueo, si se pidió, ya se aplicó sobre las cronologías antes de
    llegar acá, así que esto es siempre PCR sobre las series tal cual vienen.
    """
    media_clima_entrenamiento = df_entrenamiento[col_clima].mean()
    predecir, *_ = _ajustar_pcr(df_entrenamiento[cols_crono].values,
                                df_entrenamiento[col_clima].values,
                                n_componentes)
    estimado = predecir(df_verificacion[cols_crono].values)
    return df_verificacion[col_clima].values, estimado, media_clima_entrenamiento


def calcular_reconstruccion_pcr(
    lista_crono_completas: List[pd.DataFrame],
    lista_nombres_crono: List[str],
    df_clima: pd.DataFrame,
    mes_objetivo: str,
    delta: int,
    op: str,
    n_componentes: int,
    usa_preblanqueo: bool = False,
    curva_componentes: bool = True,
    nivel_ic: float = 0.95,
    criterio_arma: str = 'aic'
) -> Tuple[Dict, pd.DataFrame, str]:
    """
    Realiza la calibración/verificación y reconstrucción Multivariada (PCR).

    curva_componentes: calcula RE por leave-one-out para 1..n cronologías, que
                       es el criterio con que se elige n_componentes.
    criterio_arma:     'aic' o 'bic' para elegir el orden del pre-blanqueo.
    """
    
    serie_clima = _preparar_serie_clima(df_clima, mes_objetivo, delta, op)
    col_clima = serie_clima.name
    
    dfs_crono_procesadas = []
    cols_crono_nombres = []
    for df, nombre in zip(lista_crono_completas, lista_nombres_crono):
        nombre_limpio = os.path.splitext(nombre)[0].replace(" ", "_")
        crono_temp = df.copy()
        crono_temp.rename(columns={
            crono_temp.columns[0]: 'ano',
            crono_temp.columns[1]: nombre_limpio
        }, inplace=True)
        dfs_crono_procesadas.append(crono_temp.set_index('ano'))
        cols_crono_nombres.append(nombre_limpio)

    X_completa = pd.concat(dfs_crono_procesadas, axis=1, join='outer')

    # Pre-blanqueo al estilo de geosa11.m: sólo los predictores, antes de todo lo
    # demás, con el modelo ajustado sobre cada cronología completa.
    modelos_pw = {}
    if usa_preblanqueo:
        for col in cols_crono_nombres:
            serie_pw, etiqueta = _preblanquear_predictor(X_completa[col], criterio_arma)
            X_completa[col] = serie_pw
            modelos_pw[col] = etiqueta
    
    df_calibracion_bruto = pd.merge(X_completa, serie_clima, left_index=True, right_index=True, how='inner').dropna()
    df_calibracion = df_calibracion_bruto.copy()
    
    df_calibracion.index = df_calibracion.index.astype(int)

    if len(df_calibracion) < 20:
        raise ValueError(f"Período de calibración muy corto ({len(df_calibracion)} años).")

    n_total = len(df_calibracion); n_mitad = n_total // 2
    df_mitad1 = df_calibracion.iloc[:n_mitad]; df_mitad2 = df_calibracion.iloc[n_mitad:]
    
    reales1, estimados1, media_cal1 = _entrenar_y_predecir_multi(
        df_mitad1, df_mitad2, cols_crono_nombres, col_clima, n_componentes)
    stats1 = _calcular_estadisticas_verificacion(reales1, estimados1, media_cal1)
    
    reales2, estimados2, media_cal2 = _entrenar_y_predecir_multi(
        df_mitad2, df_mitad1, cols_crono_nombres, col_clima, n_componentes)
    stats2 = _calcular_estadisticas_verificacion(reales2, estimados2, media_cal2)
    
    stats_verificacion = {
        "Periodo 1 (Entrena)": f"{df_mitad1.index.min()}-{df_mitad1.index.max()}",
        "Periodo 2 (Verifica)": f"{df_mitad2.index.min()}-{df_mitad2.index.max()}",
        "R2_Verif_2": stats1["R2"], "RE_Verif_2": stats1["RE"], "CE_Verif_2": stats1["CE"],
        "Aciertos_Pct_2": stats1["Aciertos_Pct"], "t_PMT_2": stats1["t_PMT"],
        "Periodo 1 (Verifica)": f"{df_mitad1.index.min()}-{df_mitad1.index.max()}",
        "Periodo 2 (Entrena)": f"{df_mitad2.index.min()}-{df_mitad2.index.max()}",
        "R2_Verif_1": stats2["R2"], "RE_Verif_1": stats2["RE"], "CE_Verif_1": stats2["CE"],
        "Aciertos_Pct_1": stats2["Aciertos_Pct"], "t_PMT_1": stats2["t_PMT"],
    }
    
    # 6. Calibración final: siempre PCR sobre las series tal cual llegan
    #    (ya pre-blanqueadas arriba si se pidió), así el modelo aplicado a la
    #    reconstrucción es el mismo que se valida.
    Y_calibracion = df_calibracion[col_clima]
    X_calibracion = df_calibracion[cols_crono_nombres]

    predecir, _, _, modelo_pcr_final = _ajustar_pcr(
        X_calibracion.values, Y_calibracion.values, n_componentes)
    yh_cal = predecir(X_calibracion.values)
    sst = float(np.sum((Y_calibracion.values - Y_calibracion.mean()) ** 2))
    resid_cal = Y_calibracion.values - yh_cal
    stats_verificacion["R2_Calibracion_Total"] = 1 - float(np.sum(resid_cal ** 2)) / sst
    stats_verificacion["Modelo_Preblanqueo"] = modelos_pw or "no"

    # 7. Reconstrucción
    X_completa_val = X_completa[cols_crono_nombres].dropna()
    X_completa_val.index = X_completa_val.index.astype(int)
    clima_reconstruido = pd.Series(predecir(X_completa_val.values),
                                   index=X_completa_val.index,
                                   name="Clima_Reconstruido")

    df_final_recon = pd.DataFrame(clima_reconstruido)
    df_final_recon['Clima_Real'] = serie_clima
    df_final_recon.index = df_final_recon.index.astype(int)

    # 8. Curva de RE por leave-one-out en función del número de componentes.
    #    Es el criterio para elegir n_componentes: el R² de calibración siempre
    #    sube, esta curva no.
    if curva_componentes:
        curva = curva_loocv_pcr(X_calibracion.values, Y_calibracion.values,
                                max_comp=min(len(cols_crono_nombres), 10))
        stats_verificacion["Curva_LOOCV"] = curva
        if curva:
            mejor = max(curva, key=lambda c: c["RE"])
            stats_verificacion["N_Componentes_Optimo"] = mejor["n_componentes"]
            stats_verificacion["RE_LOOCV"] = next(
                (c["RE"] for c in curva if c["n_componentes"] == n_componentes), np.nan)
            stats_verificacion["RMSE_Validacion"] = next(
                (c["RMSE"] for c in curva if c["n_componentes"] == n_componentes), np.nan)

    # 9. Diagnóstico e incertidumbre, con leverage sobre los componentes
    n_cal = len(Y_calibracion)
    se_est = float(np.sqrt(np.sum(resid_cal ** 2) / (n_cal - n_componentes - 1)))
    stats_verificacion["SE_Estimacion"] = se_est
    stats_verificacion["R2_Ajustado"] = 1 - ((n_cal - 1) / (n_cal - n_componentes - 1)) * (
        1 - stats_verificacion["R2_Calibracion_Total"])
    stats_verificacion["Durbin_Watson"] = float(
        np.sum(np.diff(resid_cal) ** 2) / np.sum(resid_cal ** 2))

    _, scaler_f, pca_f, _ = _ajustar_pcr(X_calibracion.values, Y_calibracion.values,
                                         n_componentes)
    Z_cal = np.column_stack([np.ones(n_cal),
                             pca_f.transform(scaler_f.transform(X_calibracion.values))])
    Z_all = np.column_stack([np.ones(len(X_completa_val)),
                             pca_f.transform(scaler_f.transform(X_completa_val.values))])
    XtX_inv = np.linalg.pinv(Z_cal.T @ Z_cal)
    h = np.einsum('ij,jk,ik->i', Z_all, XtX_inv, Z_all)      # leverage por año
    h_cal = np.einsum('ij,jk,ik->i', Z_cal, XtX_inv, Z_cal)
    sep = se_est * np.sqrt(1.0 + h)
    gl = n_cal - n_componentes - 1
    t_crit = float(stats_t.ppf(0.5 + nivel_ic / 2.0, gl))
    sep_s = pd.Series(sep, index=X_completa_val.index).reindex(df_final_recon.index)
    df_final_recon['SE_Prediccion'] = sep_s
    df_final_recon['IC_inferior'] = df_final_recon['Clima_Reconstruido'] - t_crit * sep_s
    df_final_recon['IC_superior'] = df_final_recon['Clima_Reconstruido'] + t_crit * sep_s
    # En multivariado no hay un rango simple: se marca extrapolación cuando el
    # leverage supera el máximo observado en calibración (criterio de Weisberg).
    extrap = pd.Series(h > h_cal.max(), index=X_completa_val.index)
    df_final_recon['Extrapolacion'] = extrap.reindex(df_final_recon.index)
    stats_verificacion["N_Extrapolados"] = int(extrap.sum())
    stats_verificacion["Nivel_IC"] = nivel_ic

    return stats_verificacion, df_final_recon, col_clima


# =============================================================================
# ANÁLISIS 9: RECONSTRUCCIÓN POR ANÁLOGOS (KNN PONDERADO EN ESPACIO DE PC)
# =============================================================================
# Portado desde py-recon (Perera, UNLV, doi 10.5281/zenodo.23424323), que lo
# implementa al estilo de Gangopadhyay, Harding et al.: en vez de ajustar una
# recta, se busca para cada año a reconstruir los k años de calibración más
# parecidos en el espacio de componentes principales y se promedia el clima
# observado de esos años, ponderado por cercanía.
#
# Diferencias respecto del original, todas en la misma dirección: que el
# resultado sea verificable con los mismos criterios que la regresión.
#   - RE, CE, prueba de signos y producto de medias con
#     _calcular_estadisticas_verificacion, no sólo R².
#   - Verificación por mitades además de leave-one-out.
#   - En el LOOCV se quita el año del conjunto de entrenamiento ANTES de
#     escalar y de extraer los componentes. El original lo deja dentro y sólo
#     descarta al vecino más cercano (que es el propio año): eso deja al año
#     influyendo en el escalado y en los autovectores, y el LOOCV sale
#     optimista.
#   - Se elige k y el número de componentes por la curva de RE, no por defecto.
#
# Límite de fondo, que se reporta siempre: la predicción es un promedio
# ponderado de valores OBSERVADOS, así que la reconstrucción no puede salirse
# del rango del período de calibración ni reproducir su varianza. No sirve para
# responder si un evento no tiene precedentes; sirve como contraste no
# paramétrico de la regresión.

_ESQUEMAS_PESO = ('bicuadrado', 'inversa', 'uniforme')


def _pesos_vecinos(distancias: np.ndarray, esquema: str = 'bicuadrado',
                   eps: float = 1e-12) -> np.ndarray:
    """Convierte distancias a pesos normalizados que suman 1."""
    d = np.asarray(distancias, dtype=float)
    if np.allclose(d, 0.0):
        w = np.zeros_like(d)
        w[0] = 1.0
        return w
    if esquema == 'uniforme':
        w = np.ones_like(d)
    elif esquema == 'inversa':
        w = 1.0 / (d + eps)
    elif esquema == 'bicuadrado':
        # (1-u^2)^2 con u = d/d_max: cae suave y anula al vecino más lejano.
        # Se divide por d.max() exacto (no d.max()+eps, como el original) para
        # que el más lejano quede en u=1 y pese cero de verdad: el núcleo
        # bicuadrado se anula en el ancho de banda por definición. Acá d.max()>0
        # está garantizado por el corte de más arriba.
        u = d / d.max()
        w = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        if not np.any(w > 0):
            w = 1.0 / (d + eps)
    else:
        raise ValueError(f"Esquema de peso '{esquema}' no reconocido "
                         f"(use {', '.join(_ESQUEMAS_PESO)}).")
    s = w.sum()
    return w / s if s > 0 else np.full_like(w, 1.0 / len(w))


def _ajustar_knn(X_ent: np.ndarray, y_ent: np.ndarray, n_comp: int,
                 k_vecinos: int, esquema: str = 'bicuadrado'):
    """
    Escala, extrae n_comp componentes y devuelve un predictor por análogos.

    El predictor devuelve (estimado, distancia al vecino más cercano, índices de
    los vecinos, pesos). Se ajusta igual que _ajustar_pcr para que las dos vías
    compartan el mismo espacio de componentes.
    """
    k_vecinos = int(min(k_vecinos, len(y_ent)))
    scaler = StandardScaler().fit(X_ent)
    pca = PCA(n_components=n_comp).fit(scaler.transform(X_ent))
    Z_ent = pca.transform(scaler.transform(X_ent))

    def predecir(X):
        Z = pca.transform(scaler.transform(np.atleast_2d(X)))
        d = np.sqrt(((Z[:, None, :] - Z_ent[None, :, :]) ** 2).sum(axis=2))
        orden = np.argsort(d, axis=1)[:, :k_vecinos]
        est = np.empty(len(Z))
        pesos = np.empty((len(Z), k_vecinos))
        for i in range(len(Z)):
            w = _pesos_vecinos(d[i, orden[i]], esquema)
            pesos[i] = w
            est[i] = float(np.dot(w, y_ent[orden[i]]))
        return est, d.min(axis=1), orden, pesos

    return predecir, scaler, pca, Z_ent


def curva_loocv_knn(X: np.ndarray, y: np.ndarray, max_comp: int,
                    ks: Optional[List[int]] = None,
                    esquema: str = 'bicuadrado') -> List[Dict]:
    """
    RE por leave-one-out sobre una grilla de (nº de componentes, nº de vecinos).

    Es el equivalente de curva_loocv_pcr: el KNN no tiene R² de calibración que
    suba sin control, pero sí dos parámetros libres que hay que fijar con un
    criterio. El año excluido sale del entrenamiento antes del escalado y del
    PCA, así que el RE de esta curva no está inflado.
    """
    n = len(y)
    max_comp = int(min(max_comp, X.shape[1], n - 2))
    if ks is None:
        ks = [k for k in (3, 5, 7, 9, 11, 15, 21) if k < n - 1]
    sst = float(np.sum((y - np.mean(y)) ** 2))
    curva = []
    for nc in range(1, max_comp + 1):
        for k in ks:
            pred = np.empty(n)
            for i in range(n):
                m = np.ones(n, dtype=bool)
                m[i] = False
                f, *_ = _ajustar_knn(X[m], y[m], nc, k, esquema)
                pred[i] = f(X[i:i + 1])[0][0]
            sse = float(np.sum((y - pred) ** 2))
            curva.append({
                "n_componentes": nc,
                "k_vecinos": k,
                "RE": 1 - sse / sst,       # en LOOCV RE y CE coinciden
                "RMSE": float(np.sqrt(sse / n)),
            })
    return curva


def _entrenar_y_predecir_knn(df_entrenamiento, df_verificacion, cols_crono,
                             col_clima, n_comp, k_vecinos, esquema):
    """Entrena en un período y predice en el otro (para la prueba por mitades)."""
    X_ent = df_entrenamiento[cols_crono].values
    y_ent = df_entrenamiento[col_clima].values
    f, *_ = _ajustar_knn(X_ent, y_ent, n_comp, k_vecinos, esquema)
    est, *_ = f(df_verificacion[cols_crono].values)
    return df_verificacion[col_clima].values, est, float(np.mean(y_ent))


def calcular_reconstruccion_knn(
    lista_crono_completas: List[pd.DataFrame],
    lista_nombres_crono: List[str],
    df_clima: pd.DataFrame,
    mes_objetivo: str,
    delta: int,
    op: str,
    n_componentes: int = 5,
    k_vecinos: int = 9,
    esquema_peso: str = 'bicuadrado',
    usa_preblanqueo: bool = False,
    curva_parametros: bool = True,
    nivel_ic: float = 0.95,
    criterio_arma: str = 'aic',
    n_ensamble: int = 500,
    semilla: int = 42
) -> Tuple[Dict, pd.DataFrame, str]:
    """
    Reconstrucción por análogos (KNN ponderado) con la verificación de siempre.

    Devuelve lo mismo que calcular_reconstruccion_pcr: (stats, df, col_clima).
    La incertidumbre NO es un intervalo de predicción de regresión: sale del
    remuestreo de los k vecinos con probabilidad igual a su peso, así que
    describe cuán de acuerdo están los años análogos, no el error del modelo.
    """
    if esquema_peso not in _ESQUEMAS_PESO:
        raise ValueError(f"Esquema de peso '{esquema_peso}' no reconocido "
                         f"(use {', '.join(_ESQUEMAS_PESO)}).")

    serie_clima = _preparar_serie_clima(df_clima, mes_objetivo, delta, op)
    col_clima = serie_clima.name

    dfs, cols = [], []
    for df, nombre in zip(lista_crono_completas, lista_nombres_crono):
        limpio = os.path.splitext(nombre)[0].replace(" ", "_")
        tmp = df.copy()
        tmp.rename(columns={tmp.columns[0]: 'ano', tmp.columns[1]: limpio},
                   inplace=True)
        dfs.append(tmp.set_index('ano'))
        cols.append(limpio)

    X_completa = pd.concat(dfs, axis=1, join='outer')

    modelos_pw = {}
    if usa_preblanqueo:
        for c in cols:
            serie_pw, etiqueta = _preblanquear_predictor(X_completa[c], criterio_arma)
            X_completa[c] = serie_pw
            modelos_pw[c] = etiqueta

    df_cal = pd.merge(X_completa, serie_clima, left_index=True, right_index=True,
                      how='inner').dropna()
    df_cal.index = df_cal.index.astype(int)
    if len(df_cal) < 20:
        raise ValueError(f"Período de calibración muy corto ({len(df_cal)} años).")

    n_componentes = int(min(n_componentes, len(cols), len(df_cal) - 2))
    k_vecinos = int(min(k_vecinos, len(df_cal) - 1))

    X_cal = df_cal[cols].values
    y_cal = df_cal[col_clima].values
    media_cal = float(np.mean(y_cal))

    stats: Dict = {}

    # 1. Verificación por mitades, en las dos direcciones
    n_mitad = len(df_cal) // 2
    m1, m2 = df_cal.iloc[:n_mitad], df_cal.iloc[n_mitad:]
    r1, e1, mc1 = _entrenar_y_predecir_knn(m1, m2, cols, col_clima,
                                           n_componentes, k_vecinos, esquema_peso)
    s1 = _calcular_estadisticas_verificacion(r1, e1, mc1)
    r2_, e2, mc2 = _entrenar_y_predecir_knn(m2, m1, cols, col_clima,
                                            n_componentes, k_vecinos, esquema_peso)
    s2 = _calcular_estadisticas_verificacion(r2_, e2, mc2)
    stats.update({
        "Periodo 1 (Entrena)": f"{m1.index.min()}-{m1.index.max()}",
        "Periodo 2 (Verifica)": f"{m2.index.min()}-{m2.index.max()}",
        "R2_Verif_2": s1["R2"], "RE_Verif_2": s1["RE"], "CE_Verif_2": s1["CE"],
        "Aciertos_Pct_2": s1["Aciertos_Pct"], "t_PMT_2": s1["t_PMT"],
        "Periodo 1 (Verifica)": f"{m1.index.min()}-{m1.index.max()}",
        "Periodo 2 (Entrena)": f"{m2.index.min()}-{m2.index.max()}",
        "R2_Verif_1": s2["R2"], "RE_Verif_1": s2["RE"], "CE_Verif_1": s2["CE"],
        "Aciertos_Pct_1": s2["Aciertos_Pct"], "t_PMT_1": s2["t_PMT"],
    })

    # 2. Leave-one-out con el año fuera del PCA y del escalado
    pred_loo = np.empty(len(y_cal))
    for i in range(len(y_cal)):
        m = np.ones(len(y_cal), dtype=bool)
        m[i] = False
        f, *_ = _ajustar_knn(X_cal[m], y_cal[m], n_componentes, k_vecinos, esquema_peso)
        pred_loo[i] = f(X_cal[i:i + 1])[0][0]
    s_loo = _calcular_estadisticas_verificacion(y_cal, pred_loo, media_cal)
    stats.update({
        "R2_LOOCV": s_loo["R2"], "RE_LOOCV": s_loo["RE"], "CE_LOOCV": s_loo["CE"],
        "Aciertos_Pct_LOOCV": s_loo["Aciertos_Pct"], "t_PMT_LOOCV": s_loo["t_PMT"],
        "RMSE_Validacion": float(np.sqrt(np.mean((y_cal - pred_loo) ** 2))),
    })

    # 3. Modelo final y reconstrucción
    predecir, scaler_f, pca_f, Z_cal = _ajustar_knn(
        X_cal, y_cal, n_componentes, k_vecinos, esquema_peso)

    X_val = X_completa[cols].dropna()
    X_val.index = X_val.index.astype(int)
    est, dist_min, vecinos, pesos = predecir(X_val.values)
    recon = pd.Series(est, index=X_val.index, name="Clima_Reconstruido")

    df_rec = pd.DataFrame(recon)
    df_rec['Clima_Real'] = serie_clima
    df_rec.index = df_rec.index.astype(int)

    # 4. Bandas por remuestreo de los vecinos, ponderado por peso
    rng = np.random.default_rng(semilla)
    if n_ensamble and n_ensamble > 0:
        alfa = (1.0 - nivel_ic) / 2.0
        lo = np.empty(len(X_val)); hi = np.empty(len(X_val)); sd = np.empty(len(X_val))
        for i in range(len(X_val)):
            muestras = rng.choice(y_cal[vecinos[i]], size=n_ensamble,
                                  replace=True, p=pesos[i])
            lo[i], hi[i] = np.percentile(muestras, [100 * alfa, 100 * (1 - alfa)])
            sd[i] = float(np.std(muestras, ddof=1))
        idx = X_val.index
        df_rec['SE_Prediccion'] = pd.Series(sd, index=idx).reindex(df_rec.index)
        df_rec['IC_inferior'] = pd.Series(lo, index=idx).reindex(df_rec.index)
        df_rec['IC_superior'] = pd.Series(hi, index=idx).reindex(df_rec.index)

    # 5. Diagnóstico propio del método de análogos
    #    "Sin análogo" es el equivalente del leverage alto en la regresión: el
    #    año queda más lejos de la nube de calibración que cualquier año de
    #    calibración de su propio vecino más cercano.
    d_cal = np.sqrt(((Z_cal[:, None, :] - Z_cal[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d_cal, np.inf)
    umbral_analogo = float(d_cal.min(axis=1).max())
    sin_analogo = pd.Series(dist_min > umbral_analogo, index=X_val.index)
    df_rec['Extrapolacion'] = sin_analogo.reindex(df_rec.index)

    sd_obs = float(np.std(y_cal, ddof=1))
    sd_rec = float(np.std(est, ddof=1))
    stats.update({
        "Modelo_Preblanqueo": modelos_pw or "no",
        "N_Componentes": n_componentes,
        "K_Vecinos": k_vecinos,
        "Esquema_Peso": esquema_peso,
        "Nivel_IC": nivel_ic,
        "Umbral_Analogo": umbral_analogo,
        "N_Sin_Analogo": int(sin_analogo.sum()),
        "N_Extrapolados": int(sin_analogo.sum()),
        "Rango_Calibracion": (float(np.min(y_cal)), float(np.max(y_cal))),
        "Rango_Reconstruccion": (float(np.min(est)), float(np.max(est))),
        "Compresion_Varianza": sd_rec / sd_obs if sd_obs > 0 else np.nan,
        "Dist_Media_Vecino": float(np.mean(dist_min)),
        "Nota_Metodo": ("La reconstrucción es un promedio ponderado de valores "
                        "observados: no puede salirse del rango de calibración "
                        "ni igualar su varianza. Úsese como contraste de la "
                        "regresión, no para afirmar que un evento no tiene "
                        "precedentes."),
    })

    # 6. Curva de RE para elegir k y el número de componentes
    if curva_parametros:
        curva = curva_loocv_knn(X_cal, y_cal,
                                max_comp=min(len(cols), 10), esquema=esquema_peso)
        stats["Curva_LOOCV"] = curva
        if curva:
            mejor = max(curva, key=lambda c: c["RE"])
            stats["N_Componentes_Optimo"] = mejor["n_componentes"]
            stats["K_Vecinos_Optimo"] = mejor["k_vecinos"]
            stats["RE_Optimo"] = mejor["RE"]

    return stats, df_rec, col_clima
