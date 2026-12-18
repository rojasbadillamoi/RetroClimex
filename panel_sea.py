# panel_sea.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QSpinBox, QMessageBox, QTabWidget, QLineEdit, QLabel, QPushButton, QComboBox
)
from PyQt6.QtCore import Qt

import constantes
from constantes import DATA
from constantes import (
    COLOR_BG, COLOR_BG_RESULT, COLOR_BORDER,
    COLOR_TEXT_DIM, COLOR_TEXT_TITLE, COLOR_SEA
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider
)
from workers import SEAWorker, leer_df


class PanelSEA(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._res    = None
        self._build_ui()


    def refresh_theme(self):
        """Refresca colores del panel al cambiar de tema."""
        if hasattr(self, '_splitter'):
            self._splitter.setStyleSheet(
                f"QSplitter::handle{{background:{constantes.c('BORDER')};}}"
            )
        if hasattr(self, '_ctrl_widget'):
            self._ctrl_widget.setStyleSheet(
                f"background:{constantes.c('BG')};"
            )
        # Refrescar canvas matplotlib si hay un gráfico dibujado
        if hasattr(self, 'result_panel'):
            self.result_panel.refresh_theme()
            if self._res is not None:
                self._draw(self._res)

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        self._splitter = splitter
        splitter.setStyleSheet(f"QSplitter::handle{{background:{constantes.c('BORDER')};}}") 
        splitter.addWidget(self._build_ctrl())
        splitter.addWidget(self._build_result())
        splitter.setSizes([290, 800])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter)

    def _build_ctrl(self):
        w = QWidget()
        w.setFixedWidth(290)
        self._ctrl_widget = w
        w.setStyleSheet(f"background:{constantes.c('BG')};")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        lay.addWidget(InfoButton(
            "Análisis de Época Superpuesta (SEA)",
            "El SEA promedia la cronología y el clima en una ventana temporal centrada "
            "en años de eventos específicos.\n\nLos intervalos de confianza al 95% se "
            "calculan por bootstrap. La línea vertical roja marca el año del evento (lag=0).\n\n"
            "Modo Automático: usa los N años de mayor/menor crecimiento de la cronología.\n"
            "Modo Manual: tú defines los años del evento (ej: erupciones, sequías, guerras).",
            accent=COLOR_SEA
        ))
        lay.addWidget(HDivider())

        # ── Selector de modo ─────────────────────────────────────────────────
        self._mode_tabs = QTabWidget()
        self._mode_tabs.setDocumentMode(True)
        self._mode_tabs.setStyleSheet(f"""
            QTabBar::tab {{
                background: {constantes.c("BG_PANEL")};
                color: {constantes.c("TEXT_DIM")};
                border: none;
                border-bottom: 2px solid transparent;
                padding: 6px 12px;
                font-size: 12px;
            }}
            QTabBar::tab:selected {{
                color: {COLOR_SEA};
                border-bottom: 2px solid {COLOR_SEA};
            }}
        """)

        # ── Tab 1: Automático (años extremos de cronología) ───────────────────
        tab_auto = QWidget()
        lay_auto = QVBoxLayout(tab_auto)
        lay_auto.setContentsMargins(0, 8, 0, 0)
        lay_auto.setSpacing(8)

        lay_auto.addWidget(SectionLabel("Serie extraída"))
        self.fz_serie = FileDropZone("Serie extraída",
                                     "Año + columnas · .csv",
                                     accent=COLOR_SEA)
        self.fz_serie.file_loaded.connect(self._on_serie_loaded)
        lay_auto.addWidget(self.fz_serie)

        # ── Selector columna evento ───────────────────────────────────
        ev_lay = QVBoxLayout(); ev_lay.setSpacing(4)
        ev_lay.addWidget(SectionLabel("Columna evento"))
        self.cmb_col_evento = QComboBox()
        self.cmb_col_evento.setToolTip(
            "Columna que define los años extremos.\n"
            "Los N valores más altos y más bajos de esta columna\n"
            "serán los años del evento."
        )
        self.cmb_col_evento.addItem("— cargar archivo —")
        ev_lay.addWidget(self.cmb_col_evento)
        lay_auto.addLayout(ev_lay)

        # ── Selector columna señal ────────────────────────────────────
        sig_lay = QVBoxLayout(); sig_lay.setSpacing(4)
        sig_lay.addWidget(SectionLabel("Columna señal"))
        self.cmb_col_senal = QComboBox()
        self.cmb_col_senal.setToolTip(
            "Columna cuyo comportamiento se analiza centrado\n"
            "en los años extremos de la columna evento."
        )
        self.cmb_col_senal.addItem("— cargar archivo —")
        sig_lay.addWidget(self.cmb_col_senal)
        lay_auto.addLayout(sig_lay)

        n_lay = QVBoxLayout(); n_lay.setSpacing(4)
        n_lay.addWidget(SectionLabel("N° años extremos"))
        self.spn_n = QSpinBox()
        self.spn_n.setRange(3, 20)
        self.spn_n.setValue(5)
        self.spn_n.setToolTip("Número de años con mayor y menor crecimiento a analizar.")
        n_lay.addWidget(self.spn_n)
        lay_auto.addLayout(n_lay)
        lay_auto.addStretch()
        self._mode_tabs.addTab(tab_auto, "Automático")

        # ── Tab 2: Manual (años ingresados por el usuario) ────────────────────
        tab_manual = QWidget()
        lay_manual = QVBoxLayout(tab_manual)
        lay_manual.setContentsMargins(0, 8, 0, 0)
        lay_manual.setSpacing(8)

        lay_manual.addWidget(SectionLabel("Serie climática"))
        self.fz_serie_m = FileDropZone("Clima",
                                        "Año + columna valor · .csv",
                                        accent=COLOR_SEA)
        lay_manual.addWidget(self.fz_serie_m)

        anos_lay = QVBoxLayout(); anos_lay.setSpacing(4)
        anos_lay.addWidget(SectionLabel("Años del evento"))
        self.txt_anos = QLineEdit()
        self.txt_anos.setPlaceholderText("Ej: 1950, 1965, 1980, 1991")
        self.txt_anos.setToolTip(
            "Ingresa los años de los eventos separados por coma.\n"
            "Ejemplo: erupciones volcánicas, sequías extremas, años de guerra, etc."
        )
        self.txt_anos.setStyleSheet(f"""
            QLineEdit {{
                background: {constantes.c("BG_CARD")};
                border: 1px solid {constantes.c("BORDER_SOFT")};
                border-radius: 6px;
                color: {constantes.c("TEXT")};
                padding: 7px 10px;
                font-size: 13px;
                font-family: "DM Mono", monospace;
            }}
            QLineEdit:focus {{
                border-color: {COLOR_SEA};
            }}
        """)
        anos_lay.addWidget(self.txt_anos)

        # Fila: hint + botón cargar desde archivo
        hint_row = QHBoxLayout()
        hint = QLabel("Separa con comas o carga un archivo")
        hint.setStyleSheet(f"font-size:11px; color:{constantes.c('TEXT_DIM')}; background:transparent;")
        hint_row.addWidget(hint)
        hint_row.addStretch()
        self._btn_load_anos = QPushButton("📂")
        self._btn_load_anos.setFixedSize(28, 28)
        self._btn_load_anos.setToolTip(
            "Cargar años desde archivo .txt o .csv\n"
            "El archivo debe tener un año por línea o separados por coma."
        )
        self._btn_load_anos.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1px solid {COLOR_SEA};
                border-radius: 5px;
                color: {COLOR_SEA};
                font-size: 14px;
            }}
            QPushButton:hover {{ background: {COLOR_SEA}22; }}
        """)
        self._btn_load_anos.clicked.connect(self._cargar_anos_archivo)
        hint_row.addWidget(self._btn_load_anos)
        anos_lay.addLayout(hint_row)
        lay_manual.addLayout(anos_lay)

        col_lay = QVBoxLayout(); col_lay.setSpacing(4)
        col_lay.addWidget(SectionLabel("Columna de variable"))
        self.txt_col = QLineEdit()
        self.txt_col.setPlaceholderText("Nombre de columna (vacío = auto)")
        self.txt_col.setStyleSheet(f"""
            QLineEdit {{
                background: {constantes.c("BG_CARD")};
                border: 1px solid {constantes.c("BORDER_SOFT")};
                border-radius: 6px;
                color: {constantes.c("TEXT")};
                padding: 7px 10px;
                font-size: 13px;
                font-family: "DM Mono", monospace;
            }}
            QLineEdit:focus {{ border-color: {COLOR_SEA}; }}
        """)
        col_lay.addWidget(self.txt_col)
        lay_manual.addLayout(col_lay)
        lay_manual.addStretch()
        self._mode_tabs.addTab(tab_manual, "Manual")

        lay.addWidget(self._mode_tabs)
        lay.addWidget(HDivider())

        # ── Parámetros comunes ────────────────────────────────────────────────
        lay.addWidget(SectionLabel("Parámetros"))

        for lbl, attr, rng, val in [
            ("Ventana SEA (±años)", "spn_ventana", (2, 15), 5),
            ("Iteraciones bootstrap", "spn_iter",   (100, 5000), 1000),
        ]:
            sl = QVBoxLayout(); sl.setSpacing(4)
            sl.addWidget(SectionLabel(lbl))
            spn = QSpinBox()
            spn.setRange(*rng)
            spn.setValue(val)
            sl.addWidget(spn)
            setattr(self, attr, spn)
            lay.addLayout(sl)

        lay.addWidget(HDivider())
        self.progress = ProgressBar(COLOR_SEA)
        lay.addWidget(self.progress)
        self.run_btn = RunButton("Calcular SEA", COLOR_SEA)
        self.run_btn.clicked.connect(self._run)
        lay.addWidget(self.run_btn)
        self.exp_btn = SecButton("Exportar")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self._export)
        lay.addWidget(self.exp_btn)
        lay.addStretch()
        return w



    def _cargar_anos_archivo(self):
        """Carga lista de años desde un .txt o .csv y los pone en txt_anos."""
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            self, "Cargar años de eventos", "",
            "Archivos de texto (*.txt *.csv);;Todos (*)",
            options=QFileDialog.Option.DontUseNativeDialog
        )
        if not path:
            return
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                contenido = f.read()
            # Extraer todos los números enteros del contenido
            import re
            anos = re.findall(r"\b(\d{4})\b", contenido)
            if not anos:
                QMessageBox.warning(self, "Sin años",
                    "No se encontraron años de 4 dígitos en el archivo.")
                return
            self.txt_anos.setText(", ".join(anos))
        except Exception as e:
            QMessageBox.critical(self, "Error al leer", str(e))


    def _on_serie_loaded(self, path):
        """Al cargar un archivo, leer sus columnas y poblar los combos."""
        try:
            df = leer_df(path)
            self._poblar_cols_desde_df(df)
        except Exception:
            pass

    def _poblar_cols_desde_df(self, df):
        """Puebla los QComboBox con los nombres reales de columnas del DataFrame."""
        # Detectar columna de año (primera columna o la que se llame 'ano'/'yr'/'year')
        posibles_ano = {'ano', 'year', 'yr', 'año', 'anio'}
        col_ano = None
        for c in df.columns:
            if str(c).lower() in posibles_ano:
                col_ano = c
                break
        if col_ano is None:
            col_ano = df.columns[0]  # asumir primera columna

        cols_datos = [str(c) for c in df.columns if c != col_ano]

        for cmb in [self.cmb_col_evento, self.cmb_col_senal]:
            actual = cmb.currentText()
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItems(cols_datos)
            # Restaurar selección previa si sigue disponible
            if actual in cols_datos:
                cmb.setCurrentText(actual)
            cmb.blockSignals(False)

        # Por defecto: evento = primera columna, señal = segunda
        if len(cols_datos) >= 2:
            self.cmb_col_evento.setCurrentIndex(0)
            self.cmb_col_senal.setCurrentIndex(1)

    def _build_result(self):
        self.result_panel = ResultPanel("SEA CON BOOTSTRAP")
        return self.result_panel

    def _run(self):
        modo_manual = self._mode_tabs.currentIndex() == 1

        if modo_manual:
            # ── Modo manual: años ingresados por el usuario ────────────────
            if not self.fz_serie_m.is_loaded:
                QMessageBox.warning(self, "Datos faltantes",
                                    "Carga el archivo de clima en el modo Manual.")
                return
            texto = self.txt_anos.text().strip()
            if not texto:
                QMessageBox.warning(self, "Años vacíos",
                                    "Ingresa al menos 2 años del evento separados por coma.")
                return
            try:
                anos_evento = [int(a.strip()) for a in texto.split(',') if a.strip()]
            except ValueError:
                QMessageBox.critical(self, "Error", "Los años deben ser números enteros.")
                return
            if len(anos_evento) < 2:
                QMessageBox.warning(self, "Pocos años",
                                    "Ingresa al menos 2 años para el análisis.")
                return
            try:
                df = leer_df(self.fz_serie_m.path)
            except Exception as e:
                QMessageBox.critical(self, "Error al leer archivo", str(e))
                return
            col_clima = self.txt_col.text().strip() or None
        else:
            # ── Modo automático: años extremos de la cronología ───────────
            if not self.fz_serie.is_loaded:
                QMessageBox.warning(self, "Datos faltantes", "Carga la serie extraída.")
                return
            try:
                df = leer_df(self.fz_serie.path)
            except Exception as e:
                QMessageBox.critical(self, "Error al leer archivo", str(e))
                return
            anos_evento = None
            # Usar nombres reales de columnas de los combos
            col_evento = self.cmb_col_evento.currentText()
            col_senal  = self.cmb_col_senal.currentText()
            # Si los combos aún no tienen datos reales, dejar None (auto-detect)
            col_crono_sea = col_evento if col_evento != '— cargar archivo —' else None
            col_clima     = col_senal  if col_senal  != '— cargar archivo —' else None

        self.run_btn.set_running()
        self.progress.start()
        self._worker = SEAWorker(
            df_crono_completa=df,
            df_serie_extraida=df,
            n_extremos=self.spn_n.value() if not modo_manual else None,
            anos_evento_manual=anos_evento,
            ventana_sea=self.spn_ventana.value(),
            n_iter=self.spn_iter.value(),
            col_crono=col_crono_sea if not modo_manual else 'valor',
            col_clima=col_clima,
        )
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

    def _draw(self, res):
        x           = np.array(res['x'])
        ven         = res['ventana']
        n_it        = res['n_iter']
        col_c       = res['col_clima']
        modo_manual = res.get('modo_manual', False)
        anos_evento = res.get('anos_evento')

        fig = self.result_panel.fig
        fig.clear()
        fig.patch.set_facecolor(constantes.c("BG_RESULT"))

        def _plot_panel(ax, media, ci, color, title):
            ci_low, ci_hi = ci
            ax.set_facecolor(constantes.c("BG_RESULT"))
            ax.fill_between(x, ci_low, ci_hi,
                            color=color, alpha=0.15, label='95% CI')
            ax.plot(x, media, color=color, linewidth=1.8,
                    marker='.', markersize=4)
            ax.axvline(0, color='#e74c3c', linestyle=':', linewidth=1.2)
            ax.axhline(np.nanmean(media), color=constantes.c("TEXT_DIM"),
                       linestyle='--', linewidth=0.7, alpha=0.5)
            ax.set_title(title, fontsize=8, color=color,
                         loc='left', fontfamily='monospace')
            ax.tick_params(colors=constantes.c("TEXT_DIM"), labelsize=7)
            ax.set_xticks(x[::2])
            ax.set_xlabel('Lag (años)', fontsize=8, color=constantes.c("TEXT_DIM"),
                          fontfamily='monospace')
            for sp in ax.spines.values():
                sp.set_edgecolor(constantes.c("BORDER"))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        if modo_manual:
            # Modo manual: 2 paneles — cronología y clima centrados en el evento
            axes = fig.subplots(1, 2)
            _plot_panel(axes[0], res['media_bc'],  res['ci_bc'],
                        '#e0e0e0', f'Cronología · {len(anos_evento or [])} eventos')
            _plot_panel(axes[1], res['media_bcl'], res['ci_bcl'],
                        COLOR_SEA,  f'{col_c} · {len(anos_evento or [])} eventos')
            anos_str = ', '.join(map(str, anos_evento)) if anos_evento else ''
            titulo = (f'SEA Manual  ·  ±{ven}a  ·  {n_it} iter.'
                      f'\nEventos: {anos_str}')
        else:
            # Modo automático: 4 paneles — bajo/alto × crono/clima
            axes = fig.subplots(2, 2)
            _plot_panel(axes[0,0], res['media_bc'],  res['ci_bc'],
                        '#e0e0e0', 'Cronología · Años BAJO crecimiento')
            _plot_panel(axes[0,1], res['media_bcl'], res['ci_bcl'],
                        '#4a90d9', f'{col_c} · Años BAJO crecimiento')
            _plot_panel(axes[1,0], res['media_ac'],  res['ci_ac'],
                        '#e0e0e0', 'Cronología · Años ALTO crecimiento')
            _plot_panel(axes[1,1], res['media_acl'], res['ci_acl'],
                        '#27ae60', f'{col_c} · Años ALTO crecimiento')
            titulo = f'SEA Automático  ·  ±{ven}a  ·  {n_it} iter.'

        fig.suptitle(titulo, fontsize=9.5, color=constantes.c("TEXT_TITLE"),
                     fontfamily='monospace')
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        self.result_panel.canvas.draw()
        modo_str = "Manual" if modo_manual else "Auto"
        self.result_panel.set_title(
            f"SEA {modo_str}  ·  ±{ven}a  ·  {n_it} iter."
        )

    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar", "sea_bootstrap",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            self.result_panel.fig.savefig(path, dpi=300, bbox_inches='tight',
                                           facecolor=constantes.c("BG_RESULT"))
