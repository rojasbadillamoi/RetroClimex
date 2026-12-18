# panel_tendencia.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QMessageBox
)
from PyQt6.QtCore import Qt

import constantes
from constantes import DATA
from constantes import (
    COLOR_BG, COLOR_BG_RESULT, COLOR_BORDER,
    COLOR_TEXT_DIM, COLOR_TEXT_TITLE, COLOR_TENDENCIA
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider
)
from workers import TendenciaWorker, leer_df


class PanelTendencia(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker     = None
        self._res        = None
        self._df_directo = None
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


    def cargar_serie_directa(self, df, origen: str = ""):
        """Recibe un DataFrame desde PanelRespo y lanza el análisis directamente."""
        self._df_directo = df
        nombre = f"Serie de {origen}" if origen else "Serie desde Función Respuesta"
        self.fz_serie.sub_lbl.setText(f"{nombre}  ·  {len(df)} filas")
        self.fz_serie.name_lbl.setStyleSheet(
            f"font-size:14px; font-weight:600; color:{self.fz_serie.accent};"
            "background:transparent;"
        )
        self.fz_serie.icon_lbl.setText("✓")
        from constantes import COLOR_TENDENCIA
        self.fz_serie.icon_lbl.setStyleSheet(f"""
            QLabel {{
                background: {COLOR_TENDENCIA};
                border: 1px solid {COLOR_TENDENCIA};
                border-radius: 6px;
                font-size: 16px;
                color: white;
            }}
        """)
        self.fz_serie.setStyleSheet(f"""
            FileDropZone {{
                border: 1.5px solid {COLOR_TENDENCIA};
                border-radius: 8px;
                background: transparent;
            }}
        """)
        self.fz_serie._loaded = True
        self._run_con_df(df)

    def _run_con_df(self, df):
        """Ejecuta el worker con un DataFrame ya en memoria."""
        self.run_btn.set_running()
        self.progress.start()
        self._worker = TendenciaWorker(df)
        self._worker.resultado.connect(self._on_result)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _build_ctrl(self):
        w = QWidget()
        w.setFixedWidth(290)
        self._ctrl_widget = w
        w.setStyleSheet(f"background:{constantes.c('BG')};") 
        lay = QVBoxLayout(w)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        lay.addWidget(InfoButton(
            "Análisis de Tendencias",
            "Ajusta regresiones lineales (mínimos cuadrados ordinarios) tanto a la cronología como a la serie climática extraída.\n\nMuestra la pendiente de la tendencia, el p-valor de significancia estadística y la recta ajustada sobre cada serie. Útil para detectar cambios seculares en el crecimiento o en la variable climática.",
            accent=COLOR_TENDENCIA
        ))
        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Serie extraída"))
        self.fz_serie = FileDropZone("Serie extraída",
                                     "Cronología + clima · .csv",
                                     accent=COLOR_TENDENCIA)
        lay.addWidget(self.fz_serie)
        lay.addWidget(HDivider())

        self.progress = ProgressBar(COLOR_TENDENCIA)
        lay.addWidget(self.progress)
        self.run_btn = RunButton("Calcular tendencias", COLOR_TENDENCIA)
        self.run_btn.clicked.connect(self._run)
        lay.addWidget(self.run_btn)
        self.exp_btn = SecButton("Exportar")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self._export)
        lay.addWidget(self.exp_btn)
        lay.addStretch()
        return w

    def _build_result(self):
        self.result_panel = ResultPanel("TENDENCIAS LINEALES")
        return self.result_panel

    def _run(self):
        if not self.fz_serie.is_loaded:
            QMessageBox.warning(self, "Datos faltantes",
                                "Carga la serie extraída antes de calcular.")
            return
        # Usar DataFrame en memoria si viene de Función Respuesta
        if self._df_directo is not None:
            self._run_con_df(self._df_directo)
            return
        try:
            df = leer_df(self.fz_serie.path)
        except Exception as e:
            QMessageBox.critical(self, "Error al leer archivo", str(e))
            return
        self._run_con_df(df)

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
        import pandas as pd
        stats     = res['stats']
        df_valid  = res['df_valid']
        col_crono = res['col_crono']
        col_clima = res['col_clima']

        anos = df_valid['ano']

        fig = self.result_panel.fig
        fig.clear()
        axes = fig.subplots(2, 1, sharex=True)
        fig.patch.set_facecolor(constantes.c("BG_RESULT"))

        sc = stats['crono']
        scl= stats['clima']
        n  = stats['n_anos']

        for ax, col, s, color, ylabel in [
            (axes[0], col_crono, sc,  '#e0e0e0', 'Índice de Ancho de Anillos'),
            (axes[1], col_clima, scl, '#4a90d9', col_clima or 'Clima'),
        ]:
            ax.set_facecolor(constantes.c("BG_RESULT"))
            tend = s['pendiente'] * anos + s['intercepto']
            p_str = f"p = {s['valor_p']:.3f}" if s['valor_p'] >= 0.001 else "p < 0.001"
            ax.plot(anos, df_valid[col], color=color, linewidth=1.4, alpha=0.85)
            ax.plot(anos, tend, color='#e74c3c', linestyle='--',
                    linewidth=1.8, label=f"Tendencia ({p_str})")
            ax.set_ylabel(ylabel, fontsize=9, color=constantes.c("TEXT_DIM"),
                          fontfamily='monospace')
            ax.tick_params(colors=constantes.c("TEXT_DIM"), labelsize=8)
            ax.legend(frameon=False, fontsize=8, labelcolor=constantes.c("TEXT_DIM"))
            for sp in ax.spines.values():
                sp.set_edgecolor(constantes.c("BORDER"))
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        axes[1].set_xlabel('Año', fontsize=9, color=constantes.c("TEXT_DIM"),
                           fontfamily='monospace')
        fig.suptitle(f'Análisis de Tendencias Lineales  ·  n={n} años',
                     fontsize=10, color=constantes.c("TEXT_TITLE"),
                     fontfamily='monospace')
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        self.result_panel.canvas.draw()
        self.result_panel.set_title("TENDENCIAS LINEALES")

    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar", "tendencias",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            self.result_panel.fig.savefig(path, dpi=300, bbox_inches='tight',
                                           facecolor=constantes.c("BG_RESULT"))
