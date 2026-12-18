# panel_extremos.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QSpinBox, QComboBox, QMessageBox
)
from PyQt6.QtCore import Qt

import constantes
from constantes import DATA
from constantes import (
    COLOR_BG, COLOR_BG_RESULT, COLOR_BORDER,
    COLOR_TEXT_DIM, COLOR_TEXT_TITLE, COLOR_EXTREMOS, COLOR_CLIMA,
    MESES_ABREV
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider
)
from workers import ExtremosWorker, leer_df


class PanelExtemos(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._res    = None
        self._build_ui()
        DATA.add_listener(self._on_data_updated)



    def _on_data_updated(self):
        """Actualiza las FileDropZones cuando cambia el DataStore."""
        if DATA.has_crono and hasattr(self, 'fz_crono') and not self.fz_crono.is_loaded:
            import os
            self.fz_crono._set_file(DATA.crono_path)
        if DATA.has_clima and hasattr(self, 'fz_clima') and not self.fz_clima.is_loaded:
            import os
            self.fz_clima._set_file(DATA.clima_path)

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

        # ── Datos ──────────────────────────────────────────────────────────────
        lay.addWidget(InfoButton(
            "Análisis de Años Extremos",
            "Identifica los N años de mayor y menor crecimiento y calcula las anomalías climáticas mensuales promedio en Z-score.\n\nBarras rojas = anomalías positivas, azules = negativas.\n\nSoporta la convención Schulman (1956) para hemisferio sur: año X abarca de junio de X a mayo de X+1.",
            accent=COLOR_EXTREMOS
        ))
        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Datos de entrada"))
        self.fz_crono = FileDropZone("Cronología", "Año + Valor · .csv / .xlsx",
                                     accent=COLOR_EXTREMOS)
        self.fz_clima = FileDropZone("Clima", "Año + 12 meses · .csv / .xlsx",
                                     accent=COLOR_CLIMA)
        lay.addWidget(self.fz_crono)
        lay.addWidget(self.fz_clima)
        lay.addWidget(HDivider())

        # ── Hemisferio ─────────────────────────────────────────────────────────
        lay.addWidget(SectionLabel("Hemisferio"))
        self.cmb_hemisferio = QComboBox()
        self.cmb_hemisferio.addItems(["Norte", "Sur (conv. Schulman 1956)"])
        self.cmb_hemisferio.setToolTip(
            "Norte: año climático Ene–Dic del mismo año.\n"
            "Sur (Schulman 1956): el año dendrocronológico se asigna al año\n"
            "en que comienza el solsticio de invierno austral (junio).\n"
            "El año climático va de Abr(año-1) a Mar(año) y se etiqueta\n"
            "con el año en que ocurrió el solsticio, es decir el año-1."
        )
        self.cmb_hemisferio.currentIndexChanged.connect(self._on_hemisferio_changed)
        lay.addWidget(self.cmb_hemisferio)
        lay.addWidget(HDivider())

        # ── Período de análisis ────────────────────────────────────────────────
        lay.addWidget(SectionLabel("Período de análisis"))

        mes_ini_lay = QVBoxLayout(); mes_ini_lay.setSpacing(4)
        mes_ini_lay.addWidget(SectionLabel("Mes inicio"))
        self.cmb_mes_ini = QComboBox()
        mes_ini_lay.addWidget(self.cmb_mes_ini)
        lay.addLayout(mes_ini_lay)

        mes_fin_lay = QVBoxLayout(); mes_fin_lay.setSpacing(4)
        mes_fin_lay.addWidget(SectionLabel("Mes fin"))
        self.cmb_mes_fin = QComboBox()
        mes_fin_lay.addWidget(self.cmb_mes_fin)
        lay.addLayout(mes_fin_lay)

        # Poblar meses según hemisferio inicial (Norte)
        self._poblar_meses()
        lay.addWidget(HDivider())

        # ── N° extremos ────────────────────────────────────────────────────────
        n_lay = QVBoxLayout(); n_lay.setSpacing(4)
        n_lay.addWidget(SectionLabel("N° años extremos"))
        self.spn_n = QSpinBox()
        self.spn_n.setRange(3, 20)
        self.spn_n.setValue(5)
        self.spn_n.setToolTip(
            "Número de años con mayor y menor crecimiento\n"
            "para calcular las anomalías climáticas promedio."
        )
        n_lay.addWidget(self.spn_n)
        lay.addLayout(n_lay)

        lay.addWidget(HDivider())
        self.progress = ProgressBar(COLOR_EXTREMOS)
        lay.addWidget(self.progress)
        self.run_btn = RunButton("Analizar extremos", COLOR_EXTREMOS)
        self.run_btn.clicked.connect(self._run)
        lay.addWidget(self.run_btn)
        self.exp_btn = SecButton("Exportar")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self._export)
        lay.addWidget(self.exp_btn)
        lay.addStretch()
        return w

    # ── Lógica de hemisferio ──────────────────────────────────────────────────
    def _poblar_meses(self):
        """Rellena los QComboBox de mes según el hemisferio seleccionado."""
        es_sur = self.cmb_hemisferio.currentIndex() == 1
        if es_sur:
            # Año climático Sur (Schulman 1956): Jun(año) → May(año+1)
            # El orden refleja el año climático austral completo
            meses_ord = ['Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic',
                         'Ene', 'Feb', 'Mar', 'Abr', 'May']
            ini_def, fin_def = 'Jun', 'May'
        else:
            meses_ord = MESES_ABREV[:]
            ini_def, fin_def = 'Ene', 'Dic'

        self.cmb_mes_ini.blockSignals(True)
        self.cmb_mes_fin.blockSignals(True)
        self.cmb_mes_ini.clear()
        self.cmb_mes_fin.clear()
        self.cmb_mes_ini.addItems(meses_ord)
        self.cmb_mes_fin.addItems(meses_ord)
        self.cmb_mes_ini.setCurrentText(ini_def)
        self.cmb_mes_fin.setCurrentText(fin_def)
        self.cmb_mes_ini.blockSignals(False)
        self.cmb_mes_fin.blockSignals(False)

    def _on_hemisferio_changed(self):
        self._poblar_meses()

    def _build_result(self):
        self.result_panel = ResultPanel("AÑOS EXTREMOS")
        return self.result_panel

    def _run(self):
        if not self.fz_crono.is_loaded or not self.fz_clima.is_loaded:
            QMessageBox.warning(self, "Datos faltantes",
                                "Carga la cronología y el clima antes de calcular.")
            return
        mes_ini = self.cmb_mes_ini.currentText()
        mes_fin = self.cmb_mes_fin.currentText()
        es_sur  = self.cmb_hemisferio.currentIndex() == 1
        try:
            df_crono = leer_df(self.fz_crono.path)
            df_clima = leer_df(self.fz_clima.path)
        except Exception as e:
            QMessageBox.critical(self, "Error al leer archivo", str(e))
            return

        self.run_btn.set_running()
        self.progress.start()
        self._worker = ExtremosWorker(
            df_crono, df_clima, self.spn_n.value(),
            mes_ini=mes_ini, mes_fin=mes_fin, hemisferio_sur=es_sur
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
        df_anom    = res['df_anom']
        anos_bajos = sorted(res['anos_bajos'])
        anos_altos = sorted(res['anos_altos'])
        meses_usados = res.get('meses_usados', MESES_ABREV)
        hemisferio   = res.get('hemisferio', 'Norte')

        fig = self.result_panel.fig
        fig.clear()
        axes = fig.subplots(2, 1, sharex=True)
        fig.patch.set_facecolor(constantes.c("BG_RESULT"))

        x = np.arange(len(meses_usados))

        for ax, col, anos, title_color in [
            (axes[0], 'Anomalia Z (Años Bajos)', anos_bajos, COLOR_EXTREMOS),
            (axes[1], 'Anomalia Z (Años Altos)', anos_altos, '#27ae60'),
        ]:
            ax.set_facecolor(constantes.c("BG_RESULT"))
            vals = df_anom[col].values
            colors = ['#c0392b' if v > 0 else '#2980b9' for v in vals]
            ax.bar(x, vals, color=colors, alpha=0.8, width=0.7)
            ax.axhline(0, color=constantes.c("TEXT_DIM"), linewidth=0.75, linestyle='--')
            ax.set_ylabel('Anomalía (Z-score)', fontsize=9,
                          color=constantes.c("TEXT_DIM"), fontfamily='monospace')
            años_str = ', '.join(map(str, anos))
            ax.set_title(
                f"{'Crecimiento BAJO' if 'Bajos' in col else 'Crecimiento ALTO'}"
                f"  (n={len(anos)})  ·  {años_str}",
                fontsize=8.5, color=title_color, loc='left',
                fontfamily='monospace'
            )
            ax.tick_params(colors=constantes.c("TEXT_DIM"), labelsize=8)
            for sp in ax.spines.values():
                sp.set_edgecolor(constantes.c("BORDER"))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        axes[1].set_xticks(x)
        # Marcar con '*' los meses del año anterior (hemisferio sur)
        etiquetas = []
        for m in meses_usados:
            if isinstance(m, str) and m.startswith('next_'):
                etiquetas.append(m.replace('next_', '') + '†')
            else:
                etiquetas.append(str(m))
        axes[1].set_xticklabels(etiquetas, fontsize=8, color=constantes.c("TEXT_DIM"),
                                 fontfamily='monospace')

        hem_str = f"  ·  Hemisferio {hemisferio}"
        fig.suptitle(
            f'Años Extremos · Anomalías Climáticas{hem_str}',
            fontsize=10, color=constantes.c("TEXT_TITLE"),
            fontfamily='monospace'
        )
        # Nota al pie si hemisferio sur
        if hemisferio == 'Sur':
            fig.text(0.01, 0.01,
                     "† meses del año siguiente (conv. Schulman 1956: año X = Jun(X)→May(X+1))",
                     fontsize=7.5, color=constantes.c("TEXT_DIM"),
                     fontfamily='monospace')
        fig.tight_layout(rect=[0, 0.04 if hemisferio == 'Sur' else 0, 1, 0.95])
        self.result_panel.canvas.draw()
        self.result_panel.set_title(
            f"AÑOS EXTREMOS  ·  n_bajos={len(anos_bajos)}  ·  n_altos={len(anos_altos)}"
            f"  ·  Hem. {hemisferio}"
        )

    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar", "anos_extremos",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            self.result_panel.fig.savefig(path, dpi=300, bbox_inches='tight',
                                           facecolor=constantes.c("BG_RESULT"))
