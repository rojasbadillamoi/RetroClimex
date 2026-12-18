# dendro_respo.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, t, linregress
from statsmodels.tsa.ar_model import AutoReg
from typing import Dict, Any, List, Optional, Tuple
from matplotlib.ticker import MaxNLocator

# =============================================================================
# CONFIGURACIÓN GLOBAL
# =============================================================================
MESES_ABREV = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']

# =============================================================================
# FUNCIÓN PRINCIPAL: respo
# =============================================================================
def respo(x: pd.DataFrame, 
          y: pd.DataFrame, 
          max_delta: int, 
          op: str = 'mean', 
          pw: bool = False) -> Dict[str, Any]:
    """
    Calcula correlaciones de función de respuesta entre clima y cronología.
    """
    if op not in ['mean', 'sum', 'max', 'min']:
        raise ValueError("Operación 'op' inválida: elija 'mean', 'sum', 'max' o 'min'.")

    x_proc = x.copy()
    y_proc = y.copy()
    x_proc.rename(columns={x_proc.columns[0]: 'ano'}, inplace=True)
    y_proc.rename(columns={y_proc.columns[0]: 'ano', y_proc.columns[1]: 'valor'}, inplace=True)

    merged_df = pd.merge(x_proc, y_proc, on='ano', how='inner')
    xc = merged_df.iloc[:, :13] 
    yc = merged_df[['ano', 'valor']]
    
    meses_prev = [f'p{m}' for m in MESES_ABREV[4:]]
    meses_curr = MESES_ABREV[:]
    meses_fut  = [f'f{m}' for m in MESES_ABREV[:4]]
    nombres_ventana_24 = meses_prev + meses_curr + meses_fut

    parte_prev = xc.iloc[:, 5:13].shift(1)
    parte_curr = xc.iloc[:, 1:13]
    parte_fut  = xc.iloc[:, 1:5].shift(-1)
    
    xrc = pd.concat([parte_prev, parte_curr, parte_fut], axis=1)
    xrc.columns = nombres_ventana_24
    
    indices_validos = xrc.index[1:-1]
    xrc = xrc.loc[indices_validos].copy()
    yc_final = yc.loc[indices_validos].copy()
    
    crono_series = yc_final['valor']
    n_obs = len(crono_series)

    if pw:
        xrc_pw = xrc.copy()
        for col in xrc_pw.columns:
            serie = xrc_pw[col].dropna()
            if len(serie) > 15:
                try:
                    modelo = AutoReg(serie, lags=1, old_names=False).fit()
                    xrc_pw.loc[serie.index, col] = modelo.resid
                except Exception:
                    pass
        xrc = xrc_pw

    deltas = range(max_delta + 1)
    r_mat = pd.DataFrame(np.nan, index=nombres_ventana_24, columns=deltas)
    crono_np = crono_series.values
    
    for delta in deltas:
        for i_mes_fin in range(23, -1, -1):
            i_mes_inicio = i_mes_fin - delta
            if i_mes_inicio < 0: break
            ventana_cols = xrc.iloc[:, i_mes_inicio : (i_mes_fin + 1)]
            if op == 'mean': predictor = ventana_cols.mean(axis=1)
            elif op == 'sum': predictor = ventana_cols.sum(axis=1)
            elif op == 'max': predictor = ventana_cols.max(axis=1)
            elif op == 'min': predictor = ventana_cols.min(axis=1)
            
            mask = np.isfinite(crono_np) & np.isfinite(predictor.values)
            if np.sum(mask) > 10:
                r, _ = pearsonr(crono_np[mask], predictor.values[mask])
                r_mat.iloc[i_mes_fin, delta] = r

    r_mat.index.name = "Mes Final"
    r_mat.columns.name = "Delta"
    return {'r': r_mat, 'xrc': xrc, 'yc': yc_final, 'op': op, 'n': n_obs}

# =============================================================================
# FUNCIÓN DE GRAFICADO HEATMAP: plot_respo (¡ACTUALIZADA!)
# =============================================================================
def plot_respo(r_mat: pd.DataFrame, n: int, alpha: float = 0.05, 
               out_base: Optional[str] = None, save_png: bool = False, save_pdf: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """Genera el mapa de calor de correlaciones, destacando el Top 5 con un asterisco."""
    
    df_lib = n - 2
    r_safe = r_mat.clip(-0.99999, 0.99999)
    t_stat = np.abs(r_safe) * np.sqrt(df_lib / (1 - r_safe**2))
    p_values = 2 * t.sf(t_stat, df=df_lib)
    mask_sig = p_values < alpha

    # --- ENCONTRAR TOP 5 ---
    top_5_indices = r_mat.abs().unstack().sort_values(ascending=False).head(5).index
    top_5_coords = set(top_5_indices)
    # -------------------------------

    fig, ax = plt.subplots(figsize=(max(10, r_mat.shape[1] * 0.7), 10))
    sns.heatmap(r_mat, annot=False, cmap="vlag", center=0, vmin=-1, vmax=1,
                ax=ax, cbar_kws={'label': 'Coeficiente de Correlación (r)'},
                linewidths=0.5, linecolor='white')

    for i in range(r_mat.shape[0]): 
        for j in range(r_mat.shape[1]):
            val = r_mat.iloc[i, j]
            if pd.notna(val):
                mes_label = r_mat.index[i]
                delta_val = r_mat.columns[j]
                
                es_sig = mask_sig[i, j]
                es_top_5 = (delta_val, mes_label) in top_5_coords
                
                fontweight = 'bold' if es_sig or es_top_5 else 'normal'
                color_txt = 'white' if abs(val) > 0.7 else 'black'
                
                # --- ¡NUEVO ESTILO! Asterisco ---
                label_str = f"{val:.2f}"
                if es_top_5:
                    label_str += "*" # Añade el asterisco
                    fontweight = 'bold'
                    color_txt = 'black' # Forzar negro para que el asterisco sea visible
                # -------------------------------

                ax.text(j + 0.5, i + 0.5, label_str, 
                        ha='center', va='center',
                        color=color_txt, 
                        fontweight=fontweight, 
                        fontsize=9)

    # (Resto de la función sin cambios)
    ax.set_title(f"Función de Respuesta Climática\n(n={n}, p < {alpha})", fontsize=14, pad=20)
    ax.set_xlabel("Agrupación (Delta)", fontsize=12)
    ax.set_ylabel("Mes Final", fontsize=12)
    ax.set_xticklabels([f"Δ={d}" for d in r_mat.columns], rotation=45, ha='right')
    ax.set_yticklabels(r_mat.index, rotation=0)
    plt.tight_layout()

    ruta_png, ruta_pdf = None, None
    if out_base and (save_png or save_pdf):
        if save_png:
            ruta_png = f"{out_base}.png"
            try: fig.savefig(ruta_png, dpi=300, bbox_inches='tight')
            except OSError: ruta_png = None
        if save_pdf:
            ruta_pdf = f"{out_base}.pdf"
            try: fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
            except OSError: ruta_pdf = None
    
    plt.show() 
    return ruta_png, ruta_pdf

# =============================================================================
# FUNCIÓN DE EXTRACCIÓN: extract_series
# =============================================================================
def extract_series(res_obj: Dict[str, Any], target_month: str, target_delta: int) -> pd.DataFrame:
    """Extrae la serie climática específica y la une a la cronología."""
    # (Esta función no cambia)
    xrc, yc, op = res_obj['xrc'], res_obj['yc'], res_obj['op']
    if target_month not in xrc.columns:
        raise ValueError(f"Mes '{target_month}' no válido.")
    i_fin = list(xrc.columns).index(target_month)
    i_ini = i_fin - target_delta
    if i_ini < 0: raise ValueError("Delta demasiado grande.")

    ventana = xrc.iloc[:, i_ini : (i_fin + 1)]
    if op == 'mean': serie = ventana.mean(axis=1)
    elif op == 'sum': serie = ventana.sum(axis=1)
    else: serie = ventana.mean(axis=1)

    serie.name = f"Clima_{target_month}_d{target_delta}"
    return pd.merge(yc, serie, left_index=True, right_index=True, how='inner')

# =============================================================================
# FUNCIÓN: plot_comparison (Estilo "caja" simple)
# =============================================================================
def plot_comparison(df: pd.DataFrame, col_crono: str = 'valor', col_clima: Optional[str] = None,
                    clima_label: Optional[str] = None,
                    out_base: Optional[str] = None, save_png: bool = False, save_pdf: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """Grafica comparación con estilo de caja estándar (sin ejes flotantes)."""
    # (Esta función no cambia)
    if col_clima is None:
        cols = [c for c in df.columns if c not in ['ano', 'valor']]
        if not cols: raise ValueError("No se encontró columna de clima.")
        col_clima = cols[0]

    df_plot = df.set_index('ano') if 'ano' in df.columns else df
    valid_mask = np.isfinite(df_plot[col_crono]) & np.isfinite(df_plot[col_clima])
    n = np.sum(valid_mask)
    if n < 3: raise ValueError("Datos insuficientes.")
    
    r, _ = pearsonr(df_plot[col_crono][valid_mask], df_plot[col_clima][valid_mask])
    label_clima_final = clima_label if clima_label else col_clima

    with plt.style.context('seaborn-v0_8-ticks'):
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        color1 = 'black'
        ax1.plot(df_plot.index, df_plot[col_crono], color=color1, linewidth=2, label='Cronología')
        ax1.set_xlabel('Año', fontsize=12, fontweight='bold')
        
        label_crono = 'Índice de Ancho de Anillos (invertido)' if r < 0 else 'Índice de Ancho de Anillos'
        if r < 0:
            ax1.invert_yaxis()
            
        ax1.set_ylabel(label_crono, color=color1, fontsize=12, fontweight='bold')
        ax1.tick_params(axis='y', colors=color1)
        ax1.grid(False)
        
        ax2 = ax1.twinx()
        color2 = '#1f77b4'
        ax2.plot(df_plot.index, df_plot[col_clima], color=color2, linewidth=1.5, label=label_clima_final, linestyle='--', alpha=0.8)
        ax2.set_ylabel(label_clima_final, color=color2, fontsize=12, fontweight='bold')
        ax2.tick_params(axis='y', colors=color2)
        ax2.grid(False)

        plt.title(f"Cronología vs {label_clima_final}", fontsize=14, pad=20)
        ax1.text(0.02, 0.98, f"r = {r:.3f}", transform=ax1.transAxes, fontsize=12, fontweight='bold',
                 verticalalignment='top')

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', frameon=False)
        
        ax1.set_xlim(df_plot.index.min(), df_plot.index.max())
        plt.tight_layout()

    ruta_png, ruta_pdf = None, None
    if out_base and (save_png or save_pdf):
        if save_png:
            ruta_png = f"{out_base}.png"
            try: fig.savefig(ruta_png, dpi=300, bbox_inches='tight')
            except OSError: ruta_png = None
        if save_pdf:
            ruta_pdf = f"{out_base}.pdf"
            try: fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight')
            except OSError: ruta_pdf = None
    
    plt.show()
    return ruta_png, ruta_pdf
