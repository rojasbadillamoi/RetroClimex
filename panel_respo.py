# panel_respo.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later
# Panel "Función Respuesta": heatmap de correlaciones clima-cronología.

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QComboBox, QCheckBox, QLabel, QMessageBox, QScrollArea,
    QToolButton, QListWidget, QListWidgetItem, QPushButton,
    QAbstractItemView
)
from PyQt6.QtCore import Qt
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection

import constantes
from constantes import (
    COLOR_BG, COLOR_BG_CARD, COLOR_BG_RESULT, COLOR_BORDER,
    COLOR_TEXT, COLOR_TEXT_DIM, COLOR_TEXT_TITLE, COLOR_RESPO,
    COLOR_CLIMA, VENTANA_24, MESES_ABREV, DATA
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider
)
from workers import RespoWorker, leer_df


class PanelRespo(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker      = None
        self._res         = None
        self._cache       = {}     # {(crono, clima): res_dict}
        self._cronos_df   = {}     # {nombre: DataFrame}
        self._climas_df   = {}     # {nombre: DataFrame}
        self._crono_activa= None
        self._clima_activo= None
        self._sel_mes     = None
        self._sel_delta   = None
        self._sel_rect    = None
        self._build_ui()

    # ── CONSTRUCCIÓN DE UI ────────────────────────────────────────────────────

    def refresh_theme(self):
        """Refresca colores del panel al cambiar de tema."""
        if hasattr(self, 'lbl_sel') and self._sel_mes is None:
            self.lbl_sel.setStyleSheet(
                f"font-size:12px; color:{constantes.c('TEXT_DIM')};"
                f"background:{constantes.c('BG_CARD')};"
                f"border:1px solid {constantes.c('BORDER')};"
                f"border-radius:5px; padding:5px 10px;"
            )
        if hasattr(self, '_splitter'):
            self._splitter.setStyleSheet(
                f"QSplitter::handle{{background:{constantes.c('BORDER')};}}"
            )
        if hasattr(self, '_ctrl_widget'):
            self._ctrl_widget.setStyleSheet(
                f"background:{constantes.c('BG')};"
            )
        if hasattr(self, '_scroll_ctrl'):
            self._scroll_ctrl.setStyleSheet(f"""
                QScrollArea {{
                    background: {constantes.c('BG')};
                    border: none;
                }}
                QScrollBar:vertical {{
                    background: {constantes.c('BG_PANEL')};
                    width: 6px; border: none;
                }}
                QScrollBar::handle:vertical {{
                    background: {constantes.c('BORDER_SOFT')};
                    border-radius: 3px; min-height: 20px;
                }}
            """)
        # Refrescar canvas matplotlib — limpiar caché para redibujar con colores nuevos
        if hasattr(self, 'result_panel'):
            self.result_panel.refresh_theme()
            if self._res is not None:
                self._cache.clear()   # forzar redibujo con colores del tema nuevo
                self._draw_heatmap(self._res)

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        self._splitter = splitter
        splitter.setStyleSheet(f"QSplitter::handle{{background:{constantes.c('BORDER')};}}") 

        splitter.addWidget(self._build_ctrl())
        splitter.addWidget(self._build_result())
        splitter.setSizes([310, 800])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        root.addWidget(splitter)

    # ── PANEL IZQUIERDO (controles) ───────────────────────────────────────────
    def _build_ctrl(self):
        # Contenido del panel izquierdo
        inner = QWidget()
        self._ctrl_widget = inner
        inner.setStyleSheet(f"background:{constantes.c('BG')};") 
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        # --- Archivos ---
        lay.addWidget(InfoButton(
            "Función Respuesta Climática",
            "Calcula correlaciones de Pearson entre cronología y clima en una ventana de 24 meses (8 meses del año anterior, 12 del actual, 4 del siguiente).\n\nEl resultado es un mapa de calor con el coeficiente r para cada agrupación estacional. Las celdas con borde dorado son los 5 valores más altos.\n\nHaz clic en una celda para extraer la serie o enviarla a Corr. Móviles.",
            accent=COLOR_RESPO
        ))
        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Datos de entrada"))

        # ── Cronologías (múltiples) ───────────────────────────────────
        # ── Clima (múltiples archivos/hojas) ─────────────────────────
        self._btn_clima = QPushButton("+ Cargar clima")
        self._btn_clima.setFixedHeight(32)
        self._btn_clima.setToolTip(
            "Selecciona uno o varios archivos de clima.\n\n"
            "· Un archivo .xlsx con varias hojas → cada hoja es una fuente de clima.\n"
            "· Varios archivos → cada archivo es una fuente de clima.\n\n"
            "Primera columna = Año, siguientes = meses (Ene…Dic)."
        )
        self._btn_clima.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1.5px dashed {COLOR_CLIMA};
                border-radius: 6px;
                color: {COLOR_CLIMA};
                font-size: 13px;
                font-weight: 600;
                padding: 0 10px;
            }}
            QPushButton:hover {{ background: {COLOR_CLIMA}22; border-style: solid; }}
        """)
        self._btn_clima.clicked.connect(self._cargar_climas)
        lay.addWidget(self._btn_clima)

        # Lista seleccionable de fuentes de clima
        self._clima_list = QListWidget()
        self._clima_list.setFixedHeight(80)
        self._clima_list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self._clima_list.setToolTip(
            "Selecciona la fuente de clima a usar en el análisis.\n"
            "Al cambiar, el caché se limpia y se recalcula."
        )
        self._clima_list.setStyleSheet(f"""
            QListWidget {{
                background: {constantes.c('BG_CARD')};
                border: 1px solid {constantes.c('BORDER')};
                border-radius: 6px;
                color: {constantes.c('TEXT')};
                font-size: 13px;
            }}
            QListWidget::item:selected {{
                background: {COLOR_CLIMA}44;
                color: {COLOR_CLIMA};
            }}
        """)
        self._clima_list.currentItemChanged.connect(self._on_clima_changed)
        lay.addWidget(self._clima_list)

        self._lbl_clima_status = QLabel("Sin clima cargado")
        self._lbl_clima_status.setStyleSheet(
            f"font-size:11px; color:{constantes.c('TEXT_DIM')}; background:transparent;"
        )
        lay.addWidget(self._lbl_clima_status)


        # Un solo botón — detecta automáticamente 1 archivo multicol o varios archivos
        self._btn_crono = QPushButton("+ Cargar cronologías")
        self._btn_crono.setFixedHeight(32)
        self._btn_crono.setToolTip(
            "Selecciona uno o varios archivos de cronología.\n\n"
            "· Un archivo con varias columnas → cada columna es una cronología.\n"
            "· Varios archivos → cada archivo es una cronología.\n\n"
            "La primera columna siempre debe ser el año."
        )
        self._btn_crono.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1.5px dashed {COLOR_RESPO};
                border-radius: 6px;
                color: {COLOR_RESPO};
                font-size: 13px;
                font-weight: 600;
                padding: 0 10px;
            }}
            QPushButton:hover {{ background: {COLOR_RESPO}22; border-style: solid; }}
        """)
        self._btn_crono.clicked.connect(self._cargar_cronologias)
        lay.addWidget(self._btn_crono)

        # Lista seleccionable de cronologías
        self._crono_list = QListWidget()
        self._crono_list.setFixedHeight(100)
        self._crono_list.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self._crono_list.setToolTip(
            "Selecciona una cronología para ver su mapa de correlaciones.\n"
            "Los resultados se guardan en caché para no recalcular."
        )
        self._crono_list.setStyleSheet(f"""
            QListWidget {{
                background: {constantes.c('BG_CARD')};
                border: 1px solid {constantes.c('BORDER')};
                border-radius: 6px;
                color: {constantes.c('TEXT')};
                font-size: 13px;
            }}
            QListWidget::item:selected {{
                background: {COLOR_RESPO}44;
                color: {COLOR_RESPO};
            }}
        """)
        self._crono_list.currentItemChanged.connect(self._on_crono_changed)
        lay.addWidget(self._crono_list)

        # Etiqueta de estado
        self._lbl_crono_status = QLabel("Sin cronologías cargadas")
        self._lbl_crono_status.setStyleSheet(
            f"font-size:11px; color:{constantes.c('TEXT_DIM')}; background:transparent;"
        )
        lay.addWidget(self._lbl_crono_status)

        lay.addWidget(HDivider())

        # --- Parámetros ---
        lay.addWidget(SectionLabel("Parámetros"))

        self.cmb_op = QComboBox()
        self.cmb_op.addItems(["mean", "sum", "max", "min"])
        self.cmb_op.setToolTip("Operación de agrupación estacional")
        op_lay = QVBoxLayout()
        op_lay.setSpacing(4)
        op_lay.addWidget(SectionLabel("Operación"))
        op_lay.addWidget(self.cmb_op)
        lay.addLayout(op_lay)

        self.cmb_delta = QComboBox()
        self.cmb_delta.addItems(["5", "8", "11"])
        self.cmb_delta.setCurrentText("11")
        d_lay = QVBoxLayout()
        d_lay.setSpacing(4)
        d_lay.addWidget(SectionLabel("Delta máximo (meses)"))
        d_lay.addWidget(self.cmb_delta)
        lay.addLayout(d_lay)

        self.cmb_alpha = QComboBox()
        self.cmb_alpha.addItems(["0.10 / 0.05 / 0.01", "Solo 0.05", "Solo 0.01"])
        self.cmb_alpha.setToolTip("Niveles de significancia a mostrar en el mapa")
        a_lay = QVBoxLayout()
        a_lay.setSpacing(4)
        a_lay.addWidget(SectionLabel("Significancia"))
        a_lay.addWidget(self.cmb_alpha)
        lay.addLayout(a_lay)

        self.chk_pw = QCheckBox("Pre-blanqueo ARMA")
        lay.addWidget(self.chk_pw)

        lay.addWidget(HDivider())

        # --- Botones ---
        self.progress = ProgressBar(COLOR_RESPO)
        lay.addWidget(self.progress)

        self.run_btn = RunButton("Calcular Respo", COLOR_RESPO)
        self.run_btn.clicked.connect(self._run)
        lay.addWidget(self.run_btn)

        self.exp_btn = SecButton("Exportar PNG / PDF")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self._export)
        lay.addWidget(self.exp_btn)

        lay.addWidget(HDivider())

        # ── Selección de celda ─────────────────────────────────────
        lay.addWidget(SectionLabel("Celda seleccionada"))
        self.lbl_sel = QLabel("—  ninguna")
        self.lbl_sel.setStyleSheet(
            f"font-size:12px; color:{constantes.c('TEXT_DIM')};"
            f"background:{constantes.c('BG_CARD')};"
            f"border:1px solid {constantes.c('BORDER')};"
            f"border-radius:5px; padding:5px 10px;"
        )
        self.lbl_sel.setToolTip(
            "Haz clic en una celda del mapa para seleccionarla.\n"
            "Luego usa los botones de abajo para extraer o enviar la serie."
        )
        lay.addWidget(self.lbl_sel)

        self.ext_btn = RunButton("Extraer serie → Excel", COLOR_RESPO)
        self.ext_btn.setEnabled(False)
        self.ext_btn.setToolTip(
            "Extrae la serie climática de la celda seleccionada\n"
            "y la guarda como archivo Excel (.xlsx)."
        )
        self.ext_btn.clicked.connect(self._extraer_serie)
        lay.addWidget(self.ext_btn)

        self.mov_btn = SecButton("Enviar a Corr. Móviles →")
        self.mov_btn.setEnabled(False)
        self.mov_btn.setToolTip(
            "Envía la serie extraída directamente a la pestaña\n"
            "Correlaciones Móviles sin necesidad de guardar un archivo."
        )
        self.mov_btn.clicked.connect(self._enviar_a_movil)
        lay.addWidget(self.mov_btn)

        self.tend_btn = SecButton("Enviar a Tendencias →")
        self.tend_btn.setEnabled(False)
        self.tend_btn.setToolTip(
            "Envía la serie extraída directamente a la pestaña\n"
            "Tendencias sin necesidad de guardar un archivo."
        )
        self.tend_btn.clicked.connect(self._enviar_a_tendencias)
        lay.addWidget(self.tend_btn)

        lay.addStretch()

        # Envolver en QScrollArea para que sea desplazable
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(260)
        scroll.setMaximumWidth(520)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet(f"""
            QScrollArea {{
                background: {constantes.c('BG')};
                border: none;
            }}
            QScrollBar:vertical {{
                background: {constantes.c('BG_PANEL')};
                width: 6px; border: none;
            }}
            QScrollBar::handle:vertical {{
                background: {constantes.c('BORDER_SOFT')};
                border-radius: 3px; min-height: 20px;
            }}
        """)
        self._scroll_ctrl = scroll
        return scroll


    # ── CARGA DE CRONOLOGÍAS ──────────────────────────────────────────────────

    def _cargar_climas(self):
        """
        Carga fuentes de clima desde uno o varios archivos.
        · Un archivo .xlsx con varias hojas → cada hoja es una fuente.
        · Un archivo .csv                   → una sola fuente (nombre = archivo).
        · Varios archivos                   → cada archivo es una fuente.
        """
        import os
        from PyQt6.QtWidgets import QFileDialog
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Cargar datos de clima", "",
            "Archivos de datos (*.csv *.xlsx *.xls);;Todos (*)",
            options=QFileDialog.Option.DontUseNativeDialog
        )
        if not paths:
            return

        for path in paths:
            ext  = os.path.splitext(path)[1].lower()
            base = os.path.splitext(os.path.basename(path))[0]
            try:
                if ext in ('.xlsx', '.xls'):
                    # Leer todas las hojas
                    import pandas as pd
                    xls = pd.ExcelFile(path)
                    hojas = xls.sheet_names
                    if len(hojas) == 1:
                        df = pd.read_excel(path, sheet_name=hojas[0])
                        self._registrar_clima(df, base)
                    else:
                        for hoja in hojas:
                            df = pd.read_excel(path, sheet_name=hoja)
                            nombre = f"{base} · {hoja}"
                            self._registrar_clima(df, nombre)
                else:
                    df = leer_df(path)
                    self._registrar_clima(df, base)
            except Exception as e:
                QMessageBox.warning(self, "Error al leer",
                    f"{os.path.basename(path)}:\n{e}")

        n = len(self._climas_df)
        self._lbl_clima_status.setText(
            f"{n} fuente{'s' if n != 1 else ''} de clima cargada{'s' if n != 1 else ''}"
            if n > 0 else "Sin clima cargado"
        )
        if self._clima_list.currentRow() < 0 and self._clima_list.count() > 0:
            self._clima_list.setCurrentRow(0)

    def _registrar_clima(self, df, nombre):
        """Registra un DataFrame de clima en el diccionario y la lista."""
        # Evitar nombre duplicado
        base = nombre; i = 2
        while nombre in self._climas_df:
            nombre = f"{base}_{i}"; i += 1
        self._climas_df[nombre] = df
        if not self._clima_list.findItems(nombre, Qt.MatchFlag.MatchExactly):
            self._clima_list.addItem(QListWidgetItem(nombre))
        # Publicar en DataStore el primero que llegue
        if len(self._climas_df) == 1:
            DATA.set_clima(None, df)

    def _on_clima_changed(self, item):
        """Al cambiar fuente de clima, limpiar caché y recalcular si hay crono."""
        if item is None:
            return
        self._clima_activo = item.text()
        self._cache.clear()   # forzar recalculo con nuevo clima
        self._lbl_clima_status.setText(
            f"Clima: {self._clima_activo}"
        )
        # Si hay cronología activa, recalcular
        if self._crono_activa:
            self._calcular_crono(self._crono_activa)

    def _get_df_clima(self):
        """Devuelve el DataFrame del clima actualmente seleccionado."""
        if self._clima_activo and self._clima_activo in self._climas_df:
            return self._climas_df[self._clima_activo]
        return None

    def _cargar_cronologias(self):
        """
        Carga cronologías desde uno o varios archivos.
        Detección automática:
          · Un archivo con VARIAS columnas → cada columna = una cronología.
          · Un archivo con DOS columnas    → una sola cronología (nombre = archivo).
          · VARIOS archivos               → cada archivo = una cronología.
        La primera columna siempre debe ser el año.
        """
        import os
        from PyQt6.QtWidgets import QFileDialog
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Cargar cronologías", "",
            "Archivos de datos (*.csv *.xlsx *.xls);;Todos (*)",
            options=QFileDialog.Option.DontUseNativeDialog
        )
        if not paths:
            return

        for path in paths:
            try:
                df = leer_df(path)
            except Exception as e:
                QMessageBox.warning(self, "Error al leer",
                    f"{os.path.basename(path)}:\n{e}")
                continue

            df.rename(columns={df.columns[0]: 'ano'}, inplace=True)
            cols_crono = [c for c in df.columns if c != 'ano']
            if not cols_crono:
                QMessageBox.warning(self, "Archivo inválido",
                    f"{os.path.basename(path)} no tiene columnas de datos.")
                continue

            nombre_archivo = os.path.splitext(os.path.basename(path))[0]

            # Un archivo con una sola cronología: nombre = nombre del archivo
            # Un archivo con varias cronologías: nombre = nombre de la columna
            # Varios archivos: nombre = nombre del archivo
            if len(cols_crono) == 1:
                pares = [(cols_crono[0], nombre_archivo)]
            else:
                pares = [(col, col) for col in cols_crono]

            for col, nombre in pares:
                serie = df[['ano', col]].dropna().copy()
                serie.columns = ['ano', 'valor']
                # Evitar duplicados de nombre
                base = nombre; i = 2
                while nombre in self._cronos_df:
                    nombre = f"{base}_{i}"; i += 1
                self._cronos_df[nombre] = serie
                if not self._crono_list.findItems(
                        nombre, Qt.MatchFlag.MatchExactly):
                    self._crono_list.addItem(QListWidgetItem(nombre))

        self._actualizar_status()
        if self._crono_list.currentRow() < 0 and self._crono_list.count() > 0:
            self._crono_list.setCurrentRow(0)

    def _actualizar_status(self):
        n = len(self._cronos_df)
        self._lbl_crono_status.setText(
            f"{n} cronología{'s' if n != 1 else ''} cargada{'s' if n != 1 else ''}"
            if n > 0 else "Sin cronologías cargadas"
        )

    def _on_crono_changed(self, item):
        """Al seleccionar una cronología, mostrar su mapa (desde caché si existe)."""
        if item is None:
            return
        nombre = item.text()
        self._crono_activa = nombre

        # Si ya está calculado, mostrar desde caché
        if nombre in self._cache:
            self._res = self._cache[nombre]
            self._draw_heatmap(self._res)
            self._lbl_crono_status.setText(
                f"📊 {nombre}  (desde caché)"
            )
            # Limpiar selección de celda al cambiar de cronología
            self._sel_mes = None; self._sel_delta = None
            self.lbl_sel.setText("—  ninguna")
            self.ext_btn.setEnabled(False)
            self.mov_btn.setEnabled(False)
            return

        # Si no está calculado, lanzar worker solo si hay clima cargado
        if not self._climas_df:
            self._lbl_crono_status.setText(
                f"⚠ Carga el clima para calcular {nombre}"
            )
            return
        self._lbl_crono_status.setText(f"⏳ Calculando {nombre}...")
        self._calcular_crono(nombre)

    def _calcular_crono(self, nombre):
        """Lanza el worker para calcular la función respuesta de una cronología."""
        df_clima = self._get_df_clima()
        if df_clima is None:
            return
        try:
            df_crono = self._cronos_df[nombre].copy()
        except Exception as e:
            QMessageBox.critical(self, "Error al leer", str(e)); return

        max_delta = int(self.cmb_delta.currentText())
        op  = self.cmb_op.currentText()
        pw  = self.chk_pw.isChecked()

        self.run_btn.set_running()
        self.progress.start()

        worker = RespoWorker(df_clima, df_crono, max_delta, op, pw)
        worker._nombre = nombre  # etiquetar para identificar al recibir resultado
        worker.resultado.connect(lambda res, n=nombre: self._on_result_crono(res, n))
        worker.error.connect(self._on_error)
        worker.start()
        self._worker = worker

    # ── PANEL DERECHO (resultado) ─────────────────────────────────────────────
    def _build_result(self):
        self.result_panel = ResultPanel("FUNCIÓN RESPUESTA")
        # Conectar click en el canvas
        self.result_panel.canvas.mpl_connect('button_press_event', self._on_canvas_click)
        return self.result_panel

    # ── LÓGICA ────────────────────────────────────────────────────────────────
    def _run(self):
        """Calcula la función respuesta para la cronología seleccionada.
        Si hay varias cronologías, calcula la activa y guarda en caché.
        Para recalcular todas, borra el caché primero.
        """
        if not self._climas_df:
            QMessageBox.warning(self, "Datos faltantes",
                                "Carga al menos una fuente de clima antes de calcular.")
            return
        if not self._cronos_df:
            QMessageBox.warning(self, "Sin cronologías",
                                "Carga al menos una cronología con los botones de arriba.")
            return

        # Limpiar caché al recalcular (parámetros pueden haber cambiado)
        self._cache.clear()

        # Publicar clima en DataStore
        df_clima = self._get_df_clima()
        if df_clima is None:
            QMessageBox.warning(self, "Sin clima", "Selecciona una fuente de clima.")
            return
        DATA.set_clima(None, df_clima)
        # Publicar primera cronología en DataStore para otras pestañas
        primera = next(iter(self._cronos_df.values()))
        DATA.set_crono(None, primera)

        # Calcular la cronología actualmente seleccionada
        nombre = self._crono_activa
        if nombre is None and self._crono_list.count() > 0:
            self._crono_list.setCurrentRow(0)
            nombre = self._crono_list.item(0).text()
            self._crono_activa = nombre
        if nombre:
            self._calcular_crono(nombre)


    def _on_result(self, res: dict):
        """Resultado para compatibilidad legacy (no se usa con múltiples cronos)."""
        self._on_result_crono(res, self._crono_activa or '?')

    def _on_result_crono(self, res: dict, nombre: str):
        self.progress.stop()
        self.run_btn.set_done()
        # Guardar en caché
        self._cache[nombre] = res
        self._crono_activa = nombre
        self._res = res
        self.exp_btn.setEnabled(True)
        self._draw_heatmap(res)
        self._lbl_crono_status.setText(
            f"✓ {nombre}  ·  caché: {len(self._cache)}/{len(self._cronos_df)}"
        )
        # Actualizar barra de estado en ventana principal
        self._update_statusbar(res)

    def _on_error(self, msg: str):
        self.progress.stop()
        self.run_btn.set_error("Error")
        QMessageBox.critical(self, "Error en el cálculo", msg)

    def _update_statusbar(self, res):
        """Notifica a la ventana principal para actualizar la barra de estado."""
        win = self.window()
        if hasattr(win, 'set_status'):
            n = res.get('n', '—')
            op = res.get('op', '—')
            crono_name = self._crono_activa or '—'
            clima_name = self._clima_activo or '—'
            win.set_status(crono=crono_name, clima=clima_name, n=str(n),
                           ultimo="Función Respuesta")

    # ── HEATMAP ───────────────────────────────────────────────────────────────
    def _draw_heatmap(self, res: dict, sel: tuple = None):
        r_mat: pd.DataFrame = res['r']
        n: int              = res['n']

        # Variables de color — definidas al inicio para uso en toda la función
        TT = constantes.c("TEXT_TITLE")
        TD = constantes.c("TEXT_DIM")
        BC = constantes.c("BG_CARD")
        BO = constantes.c("BORDER")
        BR = constantes.c("BG_RESULT")

        fig = self.result_panel.fig
        fig.clear()

        ax = fig.add_subplot(111)
        ax.set_facecolor(BR)
        fig.patch.set_facecolor(BR)

        nrows, ncols = r_mat.shape
        df_lib = n - 2

        # Umbrales de significancia (t → r)
        def r_crit(t_crit):
            return t_crit / np.sqrt(df_lib + t_crit**2)

        R90 = r_crit(t_dist.ppf(0.95, df_lib))  # two-tailed 90%
        R95 = r_crit(t_dist.ppf(0.975, df_lib)) # two-tailed 95%
        R99 = r_crit(t_dist.ppf(0.995, df_lib)) # two-tailed 99%

        # Top 5 valores absolutos
        flat = [(abs(r_mat.iloc[i, j]), i, j)
                for i in range(nrows) for j in range(ncols)
                if pd.notna(r_mat.iloc[i, j])]
        flat.sort(reverse=True)
        top5 = {(i, j) for _, i, j in flat[:5]}

        # Colormap divergente
        cmap = plt.get_cmap('RdBu_r')
        norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)

        # Dibujar celdas
        for i in range(nrows):
            for j in range(ncols):
                val = r_mat.iloc[i, j]
                if pd.isna(val):
                    continue
                color = cmap(norm(val))
                rect  = plt.Rectangle([j, nrows - i - 1], 1, 1,
                                      facecolor=color, edgecolor=constantes.c("BG_RESULT"),
                                      linewidth=0.5)
                ax.add_patch(rect)

                # Texto dentro de la celda
                is_top  = (i, j) in top5
                aval    = abs(val)
                stars   = ('***' if aval >= R99 else
                            '**'  if aval >= R95 else
                            '*'   if aval >= R90 else '')

                # Color de texto: negro o blanco según luminancia real del fondo
                # RdBu_r: extremos rojo/azul son oscuros, centro claro → texto oscuro
                r_ch, g_ch, b_ch, _ = color
                luminance = 0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch
                txt_color = '#111111' if luminance > 0.45 else 'white'
                weight    = 'bold' if is_top else 'normal'
                label     = f"{val:.2f}{stars}"

                ax.text(j + 0.5, nrows - i - 0.55, label,
                        ha='center', va='center',
                        color=txt_color, fontsize=8.5,
                        fontweight=weight,
                        fontfamily='monospace')

                # Borde dorado para Top 5
                if is_top:
                    border = plt.Rectangle([j + 0.03, nrows - i - 0.97],
                                           0.94, 0.94,
                                           facecolor='none',
                                           edgecolor='#ffd84a',
                                           linewidth=1.5)
                    ax.add_patch(border)

                # Borde blanco/negro grueso para celda seleccionada
                if sel is not None and (i, j) == sel:
                    sel_border = plt.Rectangle([j + 0.05, nrows - i - 0.95],
                                               0.90, 0.90,
                                               facecolor='none',
                                               edgecolor='white',
                                               linewidth=2.5, zorder=10)
                    ax.add_patch(sel_border)

        # Ejes
        ax.set_xlim(0, ncols)
        ax.set_ylim(0, nrows)
        ax.set_xticks(np.arange(ncols) + 0.5)
        ax.set_xticklabels([f"Δ{d}" for d in r_mat.columns],
                           fontsize=8, color=TD,
                           fontfamily='monospace')
        ax.set_yticks(np.arange(nrows) + 0.5)
        # Etiquetas Y: invertidas (fila 0 = primera fila del DataFrame = top)
        ylabels = list(reversed(r_mat.index))
        # Colorear etiquetas según tipo de mes
        ytick_colors = []
        for lbl in ylabels:
            if str(lbl).startswith('p'):
                ytick_colors.append(constantes.c('TEXT_DIM'))
            elif str(lbl).startswith('f'):
                ytick_colors.append('#5a8060')
            else:
                ytick_colors.append(constantes.c('TEXT'))

        ax.set_yticklabels(ylabels, fontsize=8, fontfamily='monospace',
                           color=TD)
        for tick, col in zip(ax.get_yticklabels(), ytick_colors):
            tick.set_color(col)

        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

        ax.set_xlabel("Agrupación (Delta)", fontsize=9, color=TD,
                      fontfamily='monospace', labelpad=8)
        ax.set_ylabel("Mes Final", fontsize=9, color=TD,
                      fontfamily='monospace', labelpad=8)

        # Título
        op        = res.get('op', '?')
        crono_lbl = self._crono_activa or ""
        ax.set_title(
            f"Función Respuesta  ·  Operación: {op}  ·  {crono_lbl}  ·  n={n} años",
            fontsize=10, color=TT, pad=12,
            fontfamily='monospace'
        )

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
        cbar.ax.tick_params(colors=TD, labelsize=8)
        cbar.outline.set_edgecolor(BO)
        cbar.set_label("r", color=TD, fontsize=9)

        # Leyenda de significancia — arriba a la derecha, texto blanco
        legend_items = [
            mpatches.Patch(color='none', label=f'* p<0.10  (|r|≥{R90:.3f})'),
            mpatches.Patch(color='none', label=f'** p<0.05  (|r|≥{R95:.3f})'),
            mpatches.Patch(color='none', label=f'*** p<0.01  (|r|≥{R99:.3f})'),
            mpatches.Patch(facecolor='none', edgecolor='#ffd84a',
                           linewidth=1.2, label='■ Top 5'),
        ]
        leg = ax.legend(handles=legend_items, loc='upper right',
                        fontsize=8, framealpha=0.55,
                        facecolor=BC, edgecolor=BO,
                        labelcolor=TT)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        self.result_panel.canvas.draw()
        self.result_panel.set_title(
            f"FUNCIÓN RESPUESTA  ·  Operación: {op}  ·  Δmax={self.cmb_delta.currentText()}  ·  n={n}"
        )

    # ── SELECCIÓN DE CELDA ────────────────────────────────────────────────────
    def _on_canvas_click(self, event):
        """Detecta qué celda del heatmap se clickeó."""
        if event.inaxes is None or self._res is None:
            return
        r_mat = self._res['r']
        nrows, ncols = r_mat.shape

        # Coordenadas en el espacio de la grilla
        col_idx = int(event.xdata)
        row_idx = int(event.ydata)

        if not (0 <= col_idx < ncols and 0 <= row_idx < nrows):
            return

        # Fila en el DataFrame (está invertida en el plot)
        df_row = nrows - row_idx - 1
        val = r_mat.iloc[df_row, col_idx]
        if pd.isna(val):
            return

        mes_label = r_mat.index[df_row]
        delta_val = r_mat.columns[col_idx]

        self._sel_mes   = mes_label
        self._sel_delta = delta_val

        # Actualizar etiqueta de selección
        self.lbl_sel.setText(f"Mes: {mes_label}  ·  Δ={delta_val}  ·  r={val:.3f}")
        self.lbl_sel.setStyleSheet(
            f"font-size:12px; color:{constantes.c('TEXT')};"
            f"background:{constantes.c('BG_CARD')};"
            f"border:1.5px solid {COLOR_RESPO};"
            f"border-radius:5px; padding:5px 10px;"
        )
        self.ext_btn.setEnabled(True)
        self.mov_btn.setEnabled(True)
        self.tend_btn.setEnabled(True)

        # Redibujar heatmap marcando la celda seleccionada
        self._draw_heatmap(self._res, sel=(df_row, col_idx))

    def _get_serie_extraida(self):
        """Extrae el DataFrame de la celda seleccionada usando dendro_respo."""
        if self._res is None or self._sel_mes is None:
            return None
        import dendro_respo as dr
        try:
            df = dr.extract_series(self._res, self._sel_mes, self._sel_delta)
            return df
        except Exception as e:
            QMessageBox.critical(self, "Error al extraer serie", str(e))
            return None

    def _extraer_serie(self):
        """Guarda la serie extraída como Excel."""
        df = self._get_serie_extraida()
        if df is None:
            return
        from PyQt6.QtWidgets import QFileDialog
        nombre_sugerido = f"serie_{self._sel_mes}_d{self._sel_delta}"
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar serie extraída", nombre_sugerido,
            "Excel (*.xlsx);;CSV (*.csv)",
            options=QFileDialog.Option.DontUseNativeDialog
        )
        if not path:
            return
        try:
            # Preparar df con columnas claras para exportar
            df_exp = df.copy()
            df_exp.index.name = "indice"
            # La primera columna es 'ano', la segunda 'valor' (cronología),
            # la tercera es la serie climática
            col_clima = [c for c in df_exp.columns if c not in ['ano', 'valor']][0]
            df_export = df_exp[['ano', 'valor', col_clima]].rename(columns={
                'ano':    'Año',
                'valor':  'Crono_Valor',
                col_clima: col_clima,
            })
            if path.endswith('.csv'):
                df_export.to_csv(path, index=False)
            else:
                df_export.to_excel(path, index=False)
            self.ext_btn.set_done()
        except Exception as e:
            QMessageBox.critical(self, "Error al guardar", str(e))
            self.ext_btn.set_error("Error")

    def _enviar_a_movil(self):
        """Envía la serie extraída a PanelMovil sin guardar archivo."""
        df = self._get_serie_extraida()
        if df is None:
            return
        win = self.window()
        panel_movil = None
        if hasattr(win, 'tabs'):
            for i in range(win.tabs.count()):
                w = win.tabs.widget(i)
                if w.__class__.__name__ == 'PanelMovil':
                    panel_movil = w
                    break
        if panel_movil is None:
            QMessageBox.warning(self, "No encontrado",
                                "No se encontró la pestaña Correlaciones Móviles.")
            return
        panel_movil.cargar_serie_directa(df, origen=f"{self._sel_mes} Δ{self._sel_delta}")
        win.tabs.setCurrentWidget(panel_movil)

    def _enviar_a_tendencias(self):
        """Envía la serie extraída a PanelTendencia sin guardar archivo."""
        df = self._get_serie_extraida()
        if df is None:
            return
        win = self.window()
        panel_tend = None
        if hasattr(win, 'tabs'):
            for i in range(win.tabs.count()):
                w = win.tabs.widget(i)
                if w.__class__.__name__ == 'PanelTendencia':
                    panel_tend = w
                    break
        if panel_tend is None:
            QMessageBox.warning(self, "No encontrado",
                                "No se encontró la pestaña Tendencias.")
            return
        panel_tend.cargar_serie_directa(df, origen=f"{self._sel_mes} Δ{self._sel_delta}")
        win.tabs.setCurrentWidget(panel_tend)

    # ── EXPORTAR ─────────────────────────────────────────────────────────────
    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        path, filt = QFileDialog.getSaveFileName(
            self, "Exportar mapa de correlaciones", "funcion_respuesta",
            "PNG alta resolución (*.png);;PDF vectorial (*.pdf);;SVG (*.svg)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if path and self._res:
            self.result_panel.fig.savefig(
                path, dpi=300, bbox_inches='tight',
                facecolor=COLOR_BG_RESULT
            )
