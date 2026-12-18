# panel_clima.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later
# Pestaña "Análisis Climático" — exploración a escala diaria, mensual y anual.

import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTabWidget, QComboBox, QSpinBox, QCheckBox,
    QLabel, QLineEdit, QPushButton, QMessageBox,
    QDoubleSpinBox, QScrollArea
)
from PyQt6.QtCore import Qt

import constantes
from constantes import (
    COLOR_BG, COLOR_BG_CARD, COLOR_BG_RESULT, COLOR_BORDER,
    COLOR_TEXT, COLOR_TEXT_DIM, COLOR_TEXT_TITLE, DATA
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider
)
from workers import BaseWorker, leer_df

# Color propio de esta pestaña
COLOR_CLIMA_TAB = "#e07a40"


# ══════════════════════════════════════════════════════════════════════════════
# WORKER DIARIO
# ══════════════════════════════════════════════════════════════════════════════
class ClimaWorker(BaseWorker):
    """
    Calcula estadísticas sobre series climáticas a distintas escalas.
    Soporta escala diaria (requiere archivo con fechas), mensual y anual
    (usa el archivo mensual ya cargado en el DataStore).
    """
    def __init__(self, df, escala, params):
        super().__init__()
        self.df     = df
        self.escala = escala   # 'diario', 'mensual', 'anual'
        self.params = params

    def run(self):
        try:
            if self.escala == 'diario':
                res = self._calc_diario()
            elif self.escala == 'mensual':
                res = self._calc_mensual()
            else:
                res = self._calc_anual()
            self.resultado.emit(res)
        except Exception as e:
            self._emit_error(e)

    def _calc_diario(self):
        p   = self.params
        df  = self.df.copy()

        # Detectar columna de fecha y valor
        col_fecha = p.get('col_fecha') or df.columns[0]
        col_valor = p.get('col_valor') or df.columns[1]
        df[col_fecha] = pd.to_datetime(df[col_fecha], errors='coerce')
        df = df.dropna(subset=[col_fecha, col_valor])
        df = df.set_index(col_fecha).sort_index()
        serie = df[col_valor].astype(float)

        # Filtros
        if p.get('ano_ini'):
            serie = serie[serie.index.year >= int(p['ano_ini'])]
        if p.get('ano_fin'):
            serie = serie[serie.index.year <= int(p['ano_fin'])]
        if p.get('mes_ini') and p.get('mes_fin'):
            mi = int(p['mes_ini']); mf = int(p['mes_fin'])
            if mi <= mf:
                serie = serie[(serie.index.month >= mi) & (serie.index.month <= mf)]
            else:  # cruce de año
                serie = serie[(serie.index.month >= mi) | (serie.index.month <= mf)]

        # Estadísticas básicas
        stats = {
            'n':       len(serie),
            'media':   float(serie.mean()),
            'mediana': float(serie.median()),
            'std':     float(serie.std()),
            'min':     float(serie.min()),
            'max':     float(serie.max()),
            'p5':      float(serie.quantile(0.05)),
            'p95':     float(serie.quantile(0.95)),
        }

        # Agregación según ventana elegida
        ventana = p.get('ventana_dias', 30)
        serie_roll = serie.rolling(ventana, min_periods=max(1, ventana//3)).mean()

        # Percentiles diarios del año (climatología)
        clim = serie.groupby([serie.index.month, serie.index.day]).agg(
            media='mean', p10=lambda x: x.quantile(0.10),
            p90=lambda x: x.quantile(0.90)
        ).reset_index()
        clim.columns = ['mes', 'dia', 'media', 'p10', 'p90']

        return {
            'escala':       'diario',
            'serie':        serie,
            'serie_roll':   serie_roll,
            'stats':        stats,
            'climatologia': clim,
            'col_valor':    col_valor,
            'ventana':      ventana,
        }

    def _calc_mensual(self):
        p   = self.params
        df  = self.df.copy()

        MESES = ['Ene','Feb','Mar','Abr','May','Jun',
                 'Jul','Ago','Sep','Oct','Nov','Dic']

        # Normalizar nombres de columna
        df.rename(columns={df.columns[0]: 'ano'}, inplace=True)

        # Filtro de años
        if p.get('ano_ini'):
            df = df[df['ano'] >= int(p['ano_ini'])]
        if p.get('ano_fin'):
            df = df[df['ano'] <= int(p['ano_fin'])]

        # Columnas de meses disponibles
        cols_mes = [m for m in MESES if m in df.columns]
        if not cols_mes:
            raise ValueError("No se encontraron columnas de meses (Ene…Dic).")

        # Filtro de meses
        mes_ini_nom = p.get('mes_ini_nom', 'Ene')
        mes_fin_nom = p.get('mes_fin_nom', 'Dic')
        if mes_ini_nom in MESES and mes_fin_nom in MESES:
            i0 = MESES.index(mes_ini_nom)
            i1 = MESES.index(mes_fin_nom)
            if i0 <= i1:
                cols_sel = MESES[i0:i1+1]
            else:  # cruce de año (ej. Nov→Mar)
                cols_sel = MESES[i0:] + MESES[:i1+1]
            cols_mes = [m for m in cols_sel if m in cols_mes]

        df_mes = df[['ano'] + cols_mes].set_index('ano')

        # Estadísticas por mes
        stats_mes = {
            m: {
                'media':  float(df_mes[m].mean()),
                'std':    float(df_mes[m].std()),
                'p10':    float(df_mes[m].quantile(0.10)),
                'p90':    float(df_mes[m].quantile(0.90)),
            } for m in cols_mes
        }

        # Serie de anomalías
        operacion = p.get('operacion', 'mean')
        if operacion == 'mean':
            serie_anual = df_mes[cols_mes].mean(axis=1)
        elif operacion == 'sum':
            serie_anual = df_mes[cols_mes].sum(axis=1)
        else:
            serie_anual = df_mes[cols_mes].mean(axis=1)

        media_ref = serie_anual.mean()
        std_ref   = serie_anual.std()
        anomalias = (serie_anual - media_ref) / std_ref if std_ref > 0 else serie_anual * 0

        # Umbral para filtrar años extremos
        umbral = float(p.get('umbral_z', 1.5))
        anos_positivos = anomalias[anomalias >  umbral].index.tolist()
        anos_negativos = anomalias[anomalias < -umbral].index.tolist()

        return {
            'escala':         'mensual',
            'df_mes':         df_mes,
            'cols_mes':       cols_mes,
            'stats_mes':      stats_mes,
            'serie_anual':    serie_anual,
            'anomalias':      anomalias,
            'media_ref':      float(media_ref),
            'umbral':         umbral,
            'anos_positivos': anos_positivos,
            'anos_negativos': anos_negativos,
            'operacion':      operacion,
        }

    def _calc_anual(self):
        p   = self.params
        df  = self.df.copy()

        MESES = ['Ene','Feb','Mar','Abr','May','Jun',
                 'Jul','Ago','Sep','Oct','Nov','Dic']
        df.rename(columns={df.columns[0]: 'ano'}, inplace=True)
        if p.get('ano_ini'):
            df = df[df['ano'] >= int(p['ano_ini'])]
        if p.get('ano_fin'):
            df = df[df['ano'] <= int(p['ano_fin'])]

        cols_mes = [m for m in MESES if m in df.columns]
        if not cols_mes:
            raise ValueError("No se encontraron columnas de meses.")

        df_idx = df.set_index('ano')
        operacion = p.get('operacion', 'mean')
        if operacion == 'mean':
            serie = df_idx[cols_mes].mean(axis=1)
        elif operacion == 'sum':
            serie = df_idx[cols_mes].sum(axis=1)
        else:
            serie = df_idx[cols_mes].mean(axis=1)

        # Tendencia lineal
        from scipy.stats import linregress
        anos_np = np.array(serie.index, dtype=float)
        vals_np = serie.values
        mask    = np.isfinite(vals_np)
        if mask.sum() > 3:
            slope, intercept, r, p_val, _ = linregress(anos_np[mask], vals_np[mask])
            tendencia = slope * anos_np + intercept
        else:
            slope = intercept = r = p_val = 0.0
            tendencia = vals_np * 0

        # Filtro por umbral
        media = float(serie.mean())
        std   = float(serie.std())
        umbral = float(p.get('umbral_z', 1.5))
        z_scores   = (serie - media) / std if std > 0 else serie * 0
        anos_pos   = z_scores[z_scores >  umbral].index.tolist()
        anos_neg   = z_scores[z_scores < -umbral].index.tolist()

        return {
            'escala':     'anual',
            'serie':      serie,
            'tendencia':  tendencia,
            'anos':       serie.index.tolist(),
            'slope':      float(slope),
            'r':          float(r),
            'p_val':      float(p_val),
            'media':      media,
            'std':        std,
            'umbral':     umbral,
            'z_scores':   z_scores,
            'anos_pos':   anos_pos,
            'anos_neg':   anos_neg,
            'operacion':  operacion,
        }


# ══════════════════════════════════════════════════════════════════════════════
# PANEL PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
class PanelClima(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._res    = None
        self._build_ui()

    def refresh_theme(self):
        if hasattr(self, '_splitter'):
            self._splitter.setStyleSheet(
                f"QSplitter::handle{{background:{constantes.c('BORDER')};}}"
            )
        if hasattr(self, '_ctrl_widget'):
            self._ctrl_widget.setStyleSheet(
                f"background:{constantes.c('BG')};"
            )
        if hasattr(self, 'result_panel'):
            self.result_panel.refresh_theme()
            if self._res is not None:
                self._draw(self._res)

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        self._splitter = splitter
        splitter.setStyleSheet(
            f"QSplitter::handle{{background:{constantes.c('BORDER')};}}"
        )
        splitter.addWidget(self._build_ctrl())
        splitter.addWidget(self._build_result())
        splitter.setSizes([310, 800])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter)

    # ── PANEL IZQUIERDO ───────────────────────────────────────────────────────
    def _build_ctrl(self):
        w = QWidget()
        w.setFixedWidth(310)
        self._ctrl_widget = w
        w.setStyleSheet(f"background:{constantes.c('BG')};")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        lay.addWidget(InfoButton(
            "Análisis Climático Multi-escala",
            r"Explora series climáticas a tres resoluciones temporales:\n\n"
            r"· Diario: requiere archivo con columna de fecha y valor. "
            r"Permite filtrar por rango de años y meses, calcular climatología "
            r"y aplicar suavizado con ventana móvil.\n\n"
            r"· Mensual: usa el archivo mensual estándar (Año + 12 meses). "
            r"Muestra distribución por mes, anomalías e identifica años extremos.\n\n"
            r"· Anual: agrega el archivo mensual a resolución anual, calcula "
            r"tendencia lineal e identifica años fuera de umbral Z.",
            accent=COLOR_CLIMA_TAB
        ))
        lay.addWidget(HDivider())

        # ── Escala (tabs internos) ─────────────────────────────────────────
        self._scale_tabs = QTabWidget()
        self._scale_tabs.setDocumentMode(True)
        self._scale_tabs.setStyleSheet(f"""
            QTabBar::tab {{
                background: {constantes.c("BG_PANEL")};
                color: {constantes.c("TEXT_DIM")};
                border: none;
                border-bottom: 2px solid transparent;
                padding: 6px 10px;
                font-size: 12px;
            }}
            QTabBar::tab:selected {{
                color: {COLOR_CLIMA_TAB};
                border-bottom: 2px solid {COLOR_CLIMA_TAB};
            }}
        """)

        self._scale_tabs.addTab(self._build_tab_diario(),  "Diario")
        self._scale_tabs.addTab(self._build_tab_mensual(), "Mensual")
        self._scale_tabs.addTab(self._build_tab_anual(),   "Anual")
        lay.addWidget(self._scale_tabs)

        lay.addWidget(HDivider())
        self.progress = ProgressBar(COLOR_CLIMA_TAB)
        lay.addWidget(self.progress)
        self.run_btn = RunButton("Analizar", COLOR_CLIMA_TAB)
        self.run_btn.clicked.connect(self._run)
        lay.addWidget(self.run_btn)
        self.exp_btn = SecButton("Exportar")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self._export)
        lay.addWidget(self.exp_btn)
        lay.addStretch()
        return w

    def _line_edit(self, placeholder="", tooltip=""):
        """Helper para crear QLineEdit con estilo consistente."""
        le = QLineEdit()
        le.setPlaceholderText(placeholder)
        if tooltip:
            le.setToolTip(tooltip)
        le.setStyleSheet(f"""
            QLineEdit {{
                background: {constantes.c("BG_CARD")};
                border: 1px solid {constantes.c("BORDER_SOFT")};
                border-radius: 6px;
                color: {constantes.c("TEXT")};
                padding: 6px 10px;
                font-size: 13px;
                font-family: 'DM Mono', monospace;
            }}
            QLineEdit:focus {{ border-color: {COLOR_CLIMA_TAB}; }}
        """)
        return le

    def _spinbox(self, lo, hi, val, step=1):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setSingleStep(step)
        return s

    def _label_field(self, layout, label_text, widget, tooltip=""):
        """Añade un SectionLabel + widget al layout."""
        sl = QVBoxLayout(); sl.setSpacing(4)
        lbl = SectionLabel(label_text)
        if tooltip:
            lbl.setToolTip(tooltip)
        sl.addWidget(lbl)
        sl.addWidget(widget)
        layout.addLayout(sl)

    # ── Tab Diario ────────────────────────────────────────────────────────────
    def _build_tab_diario(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(8)

        lay.addWidget(SectionLabel("Archivo diario"))
        self.fz_diario = FileDropZone(
            "Datos diarios",
            "Fecha + Valor · .csv / .xlsx",
            accent=COLOR_CLIMA_TAB
        )
        self.fz_diario.setToolTip(
            "Archivo con al menos dos columnas:\n"
            "  · Fecha (cualquier formato reconocible: YYYY-MM-DD, DD/MM/YYYY...)\n"
            "  · Valor numérico (temperatura, precipitación, etc.)"
        )
        lay.addWidget(self.fz_diario)

        self._label_field(lay, "Columna fecha",
            self._line_edit("auto-detecta", "Nombre exacto de la columna de fechas. Vacío = primera columna."))
        self._label_field(lay, "Columna valor",
            self._line_edit("auto-detecta", "Nombre exacto de la columna de valores. Vacío = segunda columna."))

        # Guardar referencias
        items = lay.count()
        self._d_col_fecha = lay.itemAt(items-2).layout().itemAt(1).widget()
        self._d_col_valor = lay.itemAt(items-1).layout().itemAt(1).widget()

        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Filtros"))

        row_ano = QHBoxLayout()
        self._d_ano_ini = self._spinbox(1800, 2100, 1950)
        self._d_ano_fin = self._spinbox(1800, 2100, 2024)
        row_ano.addWidget(QLabel("Año:"))
        row_ano.addWidget(self._d_ano_ini)
        row_ano.addWidget(QLabel("—"))
        row_ano.addWidget(self._d_ano_fin)
        lay.addLayout(row_ano)

        MESES_NUM = ["(todos)", "1","2","3","4","5","6","7","8","9","10","11","12"]
        row_mes = QHBoxLayout()
        self._d_mes_ini = QComboBox(); self._d_mes_ini.addItems(MESES_NUM)
        self._d_mes_fin = QComboBox(); self._d_mes_fin.addItems(MESES_NUM)
        row_mes.addWidget(QLabel("Mes:"))
        row_mes.addWidget(self._d_mes_ini)
        row_mes.addWidget(QLabel("—"))
        row_mes.addWidget(self._d_mes_fin)
        lay.addLayout(row_mes)

        self._label_field(lay, "Ventana suavizado (días)",
            self._spinbox(1, 365, 30),
            "Número de días para la media móvil. 1 = sin suavizado.")
        self._d_ventana = lay.itemAt(lay.count()-1).layout().itemAt(1).widget()

        lay.addStretch()
        return tab

    # ── Tab Mensual ───────────────────────────────────────────────────────────
    def _build_tab_mensual(self):
        MESES_ABR = ['Ene','Feb','Mar','Abr','May','Jun',
                     'Jul','Ago','Sep','Oct','Nov','Dic']
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(8)

        # FileDropZone con indicador de DataStore
        lay.addWidget(SectionLabel("Archivo mensual"))
        self.fz_mensual = FileDropZone(
            "Datos mensuales",
            "Año + 12 meses · .csv / .xlsx",
            accent=COLOR_CLIMA_TAB
        )
        lay.addWidget(self.fz_mensual)
        # Si ya hay clima en el DataStore, pre-cargar
        if DATA.has_clima and DATA.clima_path:
            self.fz_mensual._set_file(DATA.clima_path)

        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Filtros"))

        row_ano = QHBoxLayout()
        self._m_ano_ini = self._spinbox(1800, 2100, 1950)
        self._m_ano_fin = self._spinbox(1800, 2100, 2024)
        row_ano.addWidget(QLabel("Año:"))
        row_ano.addWidget(self._m_ano_ini)
        row_ano.addWidget(QLabel("—"))
        row_ano.addWidget(self._m_ano_fin)
        lay.addLayout(row_ano)

        row_mes = QHBoxLayout()
        self._m_mes_ini = QComboBox(); self._m_mes_ini.addItems(MESES_ABR)
        self._m_mes_fin = QComboBox(); self._m_mes_fin.addItems(MESES_ABR)
        self._m_mes_fin.setCurrentText("Dic")
        row_mes.addWidget(QLabel("Mes:"))
        row_mes.addWidget(self._m_mes_ini)
        row_mes.addWidget(QLabel("—"))
        row_mes.addWidget(self._m_mes_fin)
        lay.addLayout(row_mes)

        self._label_field(lay, "Operación estacional",
            QComboBox(),
            "Cómo agregar los meses del período seleccionado a un solo valor por año.")
        self._m_op = lay.itemAt(lay.count()-1).layout().itemAt(1).widget()
        self._m_op.addItems(["mean", "sum", "max", "min"])

        self._label_field(lay, "Umbral anomalía (Z-score)",
            QDoubleSpinBox(),
            "Años con anomalía mayor a este umbral se marcan como extremos.")
        self._m_umbral = lay.itemAt(lay.count()-1).layout().itemAt(1).widget()
        self._m_umbral.setRange(0.5, 4.0)
        self._m_umbral.setSingleStep(0.25)
        self._m_umbral.setValue(1.5)

        lay.addStretch()
        return tab

    # ── Tab Anual ─────────────────────────────────────────────────────────────
    def _build_tab_anual(self):
        MESES_ABR = ['Ene','Feb','Mar','Abr','May','Jun',
                     'Jul','Ago','Sep','Oct','Nov','Dic']
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(8)

        lay.addWidget(SectionLabel("Archivo mensual"))
        self.fz_anual = FileDropZone(
            "Datos mensuales",
            "Año + 12 meses · .csv / .xlsx",
            accent=COLOR_CLIMA_TAB
        )
        lay.addWidget(self.fz_anual)
        if DATA.has_clima and DATA.clima_path:
            self.fz_anual._set_file(DATA.clima_path)

        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Filtros"))

        row_ano = QHBoxLayout()
        self._a_ano_ini = self._spinbox(1800, 2100, 1950)
        self._a_ano_fin = self._spinbox(1800, 2100, 2024)
        row_ano.addWidget(QLabel("Año:"))
        row_ano.addWidget(self._a_ano_ini)
        row_ano.addWidget(QLabel("—"))
        row_ano.addWidget(self._a_ano_fin)
        lay.addLayout(row_ano)

        row_mes = QHBoxLayout()
        self._a_mes_ini = QComboBox(); self._a_mes_ini.addItems(MESES_ABR)
        self._a_mes_fin = QComboBox(); self._a_mes_fin.addItems(MESES_ABR)
        self._a_mes_fin.setCurrentText("Dic")
        row_mes.addWidget(QLabel("Mes:"))
        row_mes.addWidget(self._a_mes_ini)
        row_mes.addWidget(QLabel("—"))
        row_mes.addWidget(self._a_mes_fin)
        lay.addLayout(row_mes)

        self._label_field(lay, "Operación",
            QComboBox())
        self._a_op = lay.itemAt(lay.count()-1).layout().itemAt(1).widget()
        self._a_op.addItems(["mean", "sum", "max", "min"])

        self._label_field(lay, "Umbral extremos (Z-score)",
            QDoubleSpinBox(),
            "Años con |Z| mayor a este umbral se marcan como extremos en el gráfico.")
        self._a_umbral = lay.itemAt(lay.count()-1).layout().itemAt(1).widget()
        self._a_umbral.setRange(0.5, 4.0)
        self._a_umbral.setSingleStep(0.25)
        self._a_umbral.setValue(1.5)

        self._a_chk_tendencia = QCheckBox("Mostrar tendencia lineal")
        self._a_chk_tendencia.setChecked(True)
        lay.addWidget(self._a_chk_tendencia)

        lay.addStretch()
        return tab

    # ── RESULT ────────────────────────────────────────────────────────────────
    def _build_result(self):
        self.result_panel = ResultPanel("ANÁLISIS CLIMÁTICO")
        return self.result_panel

    # ── RUN ───────────────────────────────────────────────────────────────────
    def _run(self):
        escala = ["diario", "mensual", "anual"][self._scale_tabs.currentIndex()]

        if escala == "diario":
            if not self.fz_diario.is_loaded:
                QMessageBox.warning(self, "Datos faltantes",
                    "Carga un archivo de datos diarios.")
                return
            try:
                df = leer_df(self.fz_diario.path)
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e)); return
            params = {
                'col_fecha':    self._d_col_fecha.text().strip() or None,
                'col_valor':    self._d_col_valor.text().strip() or None,
                'ano_ini':      self._d_ano_ini.value(),
                'ano_fin':      self._d_ano_fin.value(),
                'mes_ini':      None if self._d_mes_ini.currentIndex() == 0
                                else self._d_mes_ini.currentText(),
                'mes_fin':      None if self._d_mes_fin.currentIndex() == 0
                                else self._d_mes_fin.currentText(),
                'ventana_dias': self._d_ventana.value(),
            }

        elif escala == "mensual":
            if not self.fz_mensual.is_loaded:
                QMessageBox.warning(self, "Datos faltantes",
                    "Carga un archivo mensual o calcula primero en Función Respuesta.")
                return
            try:
                df = leer_df(self.fz_mensual.path)
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e)); return
            params = {
                'ano_ini':      self._m_ano_ini.value(),
                'ano_fin':      self._m_ano_fin.value(),
                'mes_ini_nom':  self._m_mes_ini.currentText(),
                'mes_fin_nom':  self._m_mes_fin.currentText(),
                'operacion':    self._m_op.currentText(),
                'umbral_z':     self._m_umbral.value(),
            }

        else:  # anual
            if not self.fz_anual.is_loaded:
                QMessageBox.warning(self, "Datos faltantes",
                    "Carga un archivo mensual o calcula primero en Función Respuesta.")
                return
            try:
                df = leer_df(self.fz_anual.path)
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e)); return
            params = {
                'ano_ini':   self._a_ano_ini.value(),
                'ano_fin':   self._a_ano_fin.value(),
                'mes_ini_nom': self._a_mes_ini.currentText(),
                'mes_fin_nom': self._a_mes_fin.currentText(),
                'operacion': self._a_op.currentText(),
                'umbral_z':  self._a_umbral.value(),
                'tendencia': self._a_chk_tendencia.isChecked(),
            }

        self.run_btn.set_running()
        self.progress.start()
        self._worker = ClimaWorker(df, escala, params)
        self._worker.resultado.connect(self._on_result)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_result(self, res):
        self.progress.stop()
        self.run_btn.set_done()
        self._res = res
        self.exp_btn.setEnabled(True)
        self._draw(res)

    def _on_error(self, msg):
        self.progress.stop()
        self.run_btn.set_error("Error")
        QMessageBox.critical(self, "Error en el cálculo", msg)

    # ── DIBUJAR ───────────────────────────────────────────────────────────────
    def _draw(self, res):
        import constantes as _c
        escala = res['escala']
        fig    = self.result_panel.fig
        fig.clear()
        fig.patch.set_facecolor(_c.c("BG_RESULT"))

        if escala == 'diario':
            self._draw_diario(fig, res)
        elif escala == 'mensual':
            self._draw_mensual(fig, res)
        else:
            self._draw_anual(fig, res)

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        self.result_panel.canvas.draw()

    def _ax_style(self, ax):
        import constantes as _c
        ax.set_facecolor(_c.c("BG_RESULT"))
        ax.tick_params(colors=_c.c("TEXT_DIM"), labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(_c.c("BORDER"))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def _draw_diario(self, fig, res):
        import constantes as _c
        TD = _c.c("TEXT_DIM"); TT = _c.c("TEXT_TITLE"); BR = _c.c("BG_RESULT")
        serie      = res['serie']
        serie_roll = res['serie_roll']
        stats      = res['stats']
        col_v      = res['col_valor']
        ventana    = res['ventana']

        gs   = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)
        ax1  = fig.add_subplot(gs[0, :])   # serie completa
        ax2  = fig.add_subplot(gs[1, 0])   # histograma
        ax3  = fig.add_subplot(gs[1, 1])   # boxplot mensual

        # Serie + suavizado
        self._ax_style(ax1)
        ax1.plot(serie.index, serie.values, color='#4a6080',
                 linewidth=0.6, alpha=0.5, label='Diario')
        ax1.plot(serie_roll.index, serie_roll.values,
                 color=COLOR_CLIMA_TAB, linewidth=1.6,
                 label=f'Media móvil {ventana}d')
        ax1.axhline(stats['media'], color=TD, linewidth=0.75,
                    linestyle='--', alpha=0.6)
        ax1.set_ylabel(col_v, fontsize=9, color=TD, fontfamily='monospace')
        ax1.legend(fontsize=8, frameon=False, labelcolor='white',
                   loc='upper right')

        # Histograma
        self._ax_style(ax2)
        ax2.hist(serie.dropna(), bins=40, color=COLOR_CLIMA_TAB,
                 alpha=0.7, edgecolor='none')
        ax2.axvline(stats['p5'],  color='#e74c3c', linewidth=1,
                    linestyle=':', label='p5/p95')
        ax2.axvline(stats['p95'], color='#e74c3c', linewidth=1, linestyle=':')
        ax2.set_xlabel(col_v, fontsize=8, color=TD, fontfamily='monospace')
        ax2.set_ylabel('Frecuencia', fontsize=8, color=TD, fontfamily='monospace')
        ax2.set_title('Distribución', fontsize=9, color=TT,
                      fontfamily='monospace', loc='left')
        ax2.legend(fontsize=7, frameon=False, labelcolor=TD)

        # Boxplot mensual
        self._ax_style(ax3)
        MESES_NOM = ['E','F','M','A','M','J','J','A','S','O','N','D']
        data_box  = [serie[serie.index.month == m].dropna().values
                     for m in range(1, 13)]
        bp = ax3.boxplot(data_box, patch_artist=True, notch=False,
                         medianprops=dict(color='white', linewidth=1.5),
                         boxprops=dict(facecolor=COLOR_CLIMA_TAB+'55',
                                       edgecolor=COLOR_CLIMA_TAB),
                         whiskerprops=dict(color=TD),
                         capprops=dict(color=TD),
                         flierprops=dict(marker='.', color=TD,
                                         markersize=3, alpha=0.5))
        ax3.set_xticks(range(1, 13))
        ax3.set_xticklabels(MESES_NOM, fontsize=8, color=TD)
        ax3.set_title('Distribución mensual', fontsize=9, color=TT,
                      fontfamily='monospace', loc='left')

        # Resumen estadístico en el título
        fig.suptitle(
            f'Análisis Diario  ·  {col_v}  ·  n={stats["n"]:,}  ·  '
            f'μ={stats["media"]:.2f}  ·  σ={stats["std"]:.2f}',
            fontsize=10, color=TT, fontfamily='monospace'
        )
        self.result_panel.set_title(
            f"CLIMA DIARIO  ·  {col_v}  ·  n={stats['n']:,}"
        )

    def _draw_mensual(self, fig, res):
        import constantes as _c
        TD = _c.c("TEXT_DIM"); TT = _c.c("TEXT_TITLE")
        df_mes   = res['df_mes']
        cols_mes = res['cols_mes']
        anom     = res['anomalias']
        ser_an   = res['serie_anual']
        umbral   = res['umbral']
        anos_pos = res['anos_positivos']
        anos_neg = res['anos_negativos']
        op       = res['operacion']

        gs   = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
        ax1  = fig.add_subplot(gs[0, :])  # anomalías anuales
        ax2  = fig.add_subplot(gs[1, 0])  # media mensual
        ax3  = fig.add_subplot(gs[1, 1])  # variabilidad mensual (std)

        # Anomalías
        self._ax_style(ax1)
        colors = [COLOR_CLIMA_TAB if v > 0 else '#4a90d9'
                  for v in anom.values]
        ax1.bar(anom.index, anom.values, color=colors, alpha=0.8, width=0.8)
        ax1.axhline( umbral, color='#e74c3c', linewidth=1, linestyle='--',
                    label=f'±{umbral} Z')
        ax1.axhline(-umbral, color='#e74c3c', linewidth=1, linestyle='--')
        ax1.axhline(0, color=TD, linewidth=0.75, linestyle=':')
        ax1.set_ylabel('Anomalía (Z-score)', fontsize=9, color=TD,
                       fontfamily='monospace')
        ax1.legend(fontsize=8, frameon=False, labelcolor=TD)
        ax1.set_title(
            f'Anomalías ({op})  ·  >{umbral}σ: {len(anos_pos)} años  ·  '
            f'<-{umbral}σ: {len(anos_neg)} años',
            fontsize=8.5, color=TT, fontfamily='monospace', loc='left'
        )

        # Media por mes
        self._ax_style(ax2)
        medias = [res['stats_mes'][m]['media'] for m in cols_mes]
        ax2.bar(range(len(cols_mes)), medias, color=COLOR_CLIMA_TAB,
                alpha=0.75, width=0.7)
        ax2.set_xticks(range(len(cols_mes)))
        ax2.set_xticklabels(cols_mes, fontsize=8, color=TD,
                            fontfamily='monospace')
        ax2.set_title('Media mensual', fontsize=9, color=TT,
                      fontfamily='monospace', loc='left')

        # Std por mes
        self._ax_style(ax3)
        stds = [res['stats_mes'][m]['std'] for m in cols_mes]
        ax3.bar(range(len(cols_mes)), stds, color='#8aaac8',
                alpha=0.75, width=0.7)
        ax3.set_xticks(range(len(cols_mes)))
        ax3.set_xticklabels(cols_mes, fontsize=8, color=TD,
                            fontfamily='monospace')
        ax3.set_title('Variabilidad mensual (σ)', fontsize=9, color=TT,
                      fontfamily='monospace', loc='left')

        fig.suptitle(
            f'Análisis Mensual  ·  período {df_mes.index.min()}–{df_mes.index.max()}',
            fontsize=10, color=TT, fontfamily='monospace'
        )
        self.result_panel.set_title(
            f"CLIMA MENSUAL  ·  {df_mes.index.min()}–{df_mes.index.max()}"
        )

    def _draw_anual(self, fig, res):
        import constantes as _c
        TD = _c.c("TEXT_DIM"); TT = _c.c("TEXT_TITLE")
        serie    = res['serie']
        anos     = res['anos']
        tend     = res['tendencia']
        umbral   = res['umbral']
        z        = res['z_scores']
        anos_pos = res['anos_pos']
        anos_neg = res['anos_neg']
        slope    = res['slope']
        r_val    = res['r']
        p_val    = res['p_val']
        op       = res['operacion']

        gs   = fig.add_gridspec(2, 1, height_ratios=[2.5, 1], hspace=0.35)
        ax1  = fig.add_subplot(gs[0])
        ax2  = fig.add_subplot(gs[1])

        # Serie anual + tendencia + extremos
        self._ax_style(ax1)
        ax1.plot(anos, serie.values, color='#c8daf0', linewidth=1.4,
                 alpha=0.9, label=f'{op} anual')
        if res.get('tendencia') is not None and slope != 0:
            ax1.plot(anos, tend, color='#e74c3c', linewidth=1.8,
                     linestyle='--', label=f'Tendencia (r={r_val:.3f})')

        # Marcar extremos
        pos_vals = serie[serie.index.isin(anos_pos)]
        neg_vals = serie[serie.index.isin(anos_neg)]
        if not pos_vals.empty:
            ax1.scatter(pos_vals.index, pos_vals.values,
                        color=COLOR_CLIMA_TAB, s=35, zorder=5,
                        label=f'>{umbral}σ ({len(anos_pos)})')
        if not neg_vals.empty:
            ax1.scatter(neg_vals.index, neg_vals.values,
                        color='#4a90d9', s=35, zorder=5,
                        label=f'<-{umbral}σ ({len(anos_neg)})')

        ax1.set_ylabel(f'Valor ({op})', fontsize=9, color=TD,
                       fontfamily='monospace')
        ax1.legend(fontsize=8, frameon=False, labelcolor='white',
                   loc='upper right')
        p_str = f'p={p_val:.3f}' if p_val >= 0.001 else 'p<0.001'
        ax1.set_title(
            f'Serie anual  ·  pendiente={slope:.4f}/año  ·  {p_str}',
            fontsize=8.5, color=TT, fontfamily='monospace', loc='left'
        )

        # Z-scores
        self._ax_style(ax2)
        z_colors = [COLOR_CLIMA_TAB if v > 0 else '#4a90d9' for v in z.values]
        ax2.bar(z.index, z.values, color=z_colors, alpha=0.75, width=0.8)
        ax2.axhline( umbral, color='#e74c3c', linewidth=0.8, linestyle='--')
        ax2.axhline(-umbral, color='#e74c3c', linewidth=0.8, linestyle='--')
        ax2.axhline(0, color=TD, linewidth=0.5, linestyle=':')
        ax2.set_ylabel('Z-score', fontsize=8, color=TD, fontfamily='monospace')
        ax2.set_xlabel('Año', fontsize=9, color=TD, fontfamily='monospace')

        fig.suptitle(
            f'Análisis Anual  ·  {serie.index.min()}–{serie.index.max()}  ·  '
            f'n={len(serie)} años',
            fontsize=10, color=TT, fontfamily='monospace'
        )
        self.result_panel.set_title(
            f"CLIMA ANUAL  ·  {serie.index.min()}–{serie.index.max()}"
        )

    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar", "analisis_clima",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;CSV (*.csv)",
            options=QFileDialog.Option.DontUseNativeDialog
        )
        if not path or not self._res:
            return
        if path.endswith('.csv'):
            res = self._res
            escala = res['escala']
            if escala == 'diario':
                res['serie'].to_csv(path, header=True)
            elif escala == 'mensual':
                res['anomalias'].to_csv(path, header=True)
            else:
                res['serie'].to_csv(path, header=True)
        else:
            self.result_panel.fig.savefig(
                path, dpi=300, bbox_inches='tight',
                facecolor=constantes.c("BG_RESULT")
            )
