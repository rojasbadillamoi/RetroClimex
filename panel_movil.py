# panel_movil.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later
# Panel "Correlaciones Móviles"

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QComboBox, QLabel, QMessageBox, QSpinBox
)
from PyQt6.QtCore import Qt

import constantes
from constantes import DATA
from constantes import (
    COLOR_BG, COLOR_BG_RESULT, COLOR_BORDER, COLOR_TEXT_DIM,
    COLOR_TEXT_TITLE, COLOR_MOVIL
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider
)
from workers import MovilWorker, leer_df


class PanelMovil(QWidget):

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


    def cargar_serie_directa(self, df, origen: str = ""):
        """Recibe un DataFrame directamente desde PanelRespo sin necesidad de archivo."""
        self._df_directo = df
        # Actualizar la FileDropZone visualmente
        nombre = f"Serie de {origen}" if origen else "Serie desde Función Respuesta"
        self.fz_serie.sub_lbl.setText(f"{nombre}  ·  {len(df)} filas")
        self.fz_serie.name_lbl.setStyleSheet(
            f"font-size:14px; font-weight:600; color:{self.fz_serie.accent};"
            f"background:transparent;"
        )
        self.fz_serie.icon_lbl.setText("✓")
        from constantes import COLOR_MOVIL
        self.fz_serie.icon_lbl.setStyleSheet(f"""
            QLabel {{
                background: {COLOR_MOVIL};
                border: 1px solid {COLOR_MOVIL};
                border-radius: 6px;
                font-size: 16px;
                color: white;
            }}
        """)
        self.fz_serie.setStyleSheet(f"""
            FileDropZone {{
                border: 1.5px solid {COLOR_MOVIL};
                border-radius: 8px;
                background: transparent;
            }}
        """)
        self.fz_serie._loaded = True
        # Ejecutar directamente el análisis
        self._run_con_df(df)

    def _run_con_df(self, df):
        """Ejecuta el worker con un DataFrame ya en memoria."""
        self.run_btn.set_running()
        self.progress.start()
        self._worker = MovilWorker(df,
                                   ventana=self.spn_ventana.value(),
                                   paso=self.spn_paso.value())
        self._worker.resultado.connect(self._on_result)
        self._worker.error.connect(self._on_error)
        self._worker.start()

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
            "Correlaciones Móviles",
            "Calcula la correlación de Pearson entre la cronología y el clima en ventanas deslizantes de N años, avanzando de a 'paso' años.\n\nPermite detectar si la relación clima–crecimiento ha sido estable o ha cambiado a lo largo del tiempo, lo que puede indicar divergencia, cambio climático o variación en la sensibilidad del árbol.\n\nLa serie puede cargarse desde un archivo o enviarse directamente desde la pestaña Función Respuesta seleccionando una celda del mapa.",
            accent=COLOR_MOVIL
        ))
        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Serie extraída"))
        self.fz_serie = FileDropZone("Serie extraída",
                                     "Cronología + clima · .csv",
                                     accent=COLOR_MOVIL)
        lay.addWidget(self.fz_serie)
        lay.addWidget(HDivider())

        lay.addWidget(SectionLabel("Parámetros"))

        v_lay = QVBoxLayout(); v_lay.setSpacing(4)
        v_lay.addWidget(SectionLabel("Ventana (años)"))
        self.spn_ventana = QSpinBox()
        self.spn_ventana.setRange(10, 100)
        self.spn_ventana.setValue(30)
        v_lay.addWidget(self.spn_ventana)
        lay.addLayout(v_lay)

        p_lay = QVBoxLayout(); p_lay.setSpacing(4)
        p_lay.addWidget(SectionLabel("Paso (años)"))
        self.spn_paso = QSpinBox()
        self.spn_paso.setRange(1, 10)
        self.spn_paso.setValue(1)
        p_lay.addWidget(self.spn_paso)
        lay.addLayout(p_lay)

        lay.addWidget(HDivider())
        self.progress = ProgressBar(COLOR_MOVIL)
        lay.addWidget(self.progress)
        self.run_btn = RunButton("Calcular", COLOR_MOVIL)
        self.run_btn.clicked.connect(self._run)
        lay.addWidget(self.run_btn)
        self.exp_btn = SecButton("Exportar")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self._export)
        lay.addWidget(self.exp_btn)
        lay.addStretch()
        return w

    def _build_result(self):
        self.result_panel = ResultPanel("CORRELACIONES MÓVILES")
        return self.result_panel

    def _run(self):
        if not self.fz_serie.is_loaded:
            QMessageBox.warning(self, "Datos faltantes",
                                "Carga la serie extraída antes de calcular.")
            return
        # Si hay un DataFrame cargado directamente (desde PanelRespo), usarlo
        if hasattr(self, '_df_directo') and self._df_directo is not None:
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
        import numpy as np
        import constantes as _c
        anos      = res['anos']
        r         = res['r']
        ven       = res['ventana']
        paso      = res['paso']
        df        = res.get('df')
        col_crono = res.get('col_crono')  # nombre real detectado por el worker
        col_clima = res.get('col_clima')  # nombre real detectado por el worker

        fig = self.result_panel.fig
        fig.clear()

        BR = _c.c("BG_RESULT"); BO = _c.c("BORDER")
        TD = _c.c("TEXT_DIM");  TT = _c.c("TEXT_TITLE")

        # Mostrar series originales solo si tenemos df y columnas conocidas
        tiene_series = (
            df is not None
            and col_crono is not None
            and col_clima is not None
            and 'ano' in df.columns
            and col_crono in df.columns
            and col_clima in df.columns
        )

        if tiene_series:
            gs  = fig.add_gridspec(3, 1, height_ratios=[1, 1, 2.5], hspace=0.08)
            ax_crono = fig.add_subplot(gs[0])
            ax_clima = fig.add_subplot(gs[1], sharex=None)
            ax_r     = fig.add_subplot(gs[2])
            axes_series = [ax_crono, ax_clima]
        else:
            tiene_series = False
            ax_r = fig.add_subplot(111)
            axes_series = []

        fig.patch.set_facecolor(BR)

        # ── Series originales (tenues) ────────────────────────────────────────
        if tiene_series:
            df_idx = df.set_index('ano') if 'ano' in df.columns else df
            for ax, col, color, label in [
                (ax_crono, col_crono, '#8aaac8', col_crono),
                (ax_clima, col_clima, '#c08858', col_clima),
            ]:
                ax.set_facecolor(BR)
                if col in df_idx.columns:
                    ax.plot(df_idx.index, df_idx[col],
                            color=color, linewidth=0.9, alpha=0.55)
                    ax.set_ylabel(label, fontsize=7.5, color=TD,
                                  fontfamily='monospace', labelpad=4)
                ax.tick_params(colors=TD, labelsize=7, labelbottom=False)
                ax.set_xlim(df_idx.index.min(), df_idx.index.max())
                for sp in ax.spines.values():
                    sp.set_edgecolor(BO)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)

        # ── Correlaciones móviles ─────────────────────────────────────────────
        ax_r.set_facecolor(BR)

        pos = [rv if rv > 0 else 0 for rv in r]
        neg = [rv if rv < 0 else 0 for rv in r]
        ax_r.fill_between(anos, pos, alpha=0.25, color='#e07a40', linewidth=0)
        ax_r.fill_between(anos, neg, alpha=0.25, color='#4a90d9', linewidth=0)
        l_r, = ax_r.plot(anos, r, color='#e0e0e0', linewidth=1.6, label='r móvil')
        ax_r.axhline(0, color=TD, linewidth=0.75, linestyle='--')

        ax_r.set_xlabel('Año', fontsize=9, color=TD, fontfamily='monospace')
        ax_r.set_ylabel('Correlación (r)', fontsize=9, color=TD,
                        fontfamily='monospace')
        ax_r.set_xlim(min(anos), max(anos))
        ax_r.tick_params(colors=TD, labelsize=8)
        for sp in ax_r.spines.values():
            sp.set_edgecolor(BO)
        ax_r.spines['top'].set_visible(False)
        ax_r.spines['right'].set_visible(False)

        # ── Título + leyenda horizontal bajo el título ────────────────────────
        # Truncar nombres largos para la leyenda
        def _trunc(s, n=18): return s if len(s) <= n else s[:n-1] + '…'
        titulo = (
            f'Correlaciones Móviles  ·  {_trunc(col_crono or "",14)} vs '
            f'{_trunc(col_clima or "",14)}  ·  ventana={ven}a  ·  paso={paso}a'
            if tiene_series else
            f'Correlaciones Móviles  ·  ventana={ven}a  ·  paso={paso}a'
        )
        if tiene_series:
            import matplotlib.lines as mlines
            l_crono = mlines.Line2D([], [], color='#8aaac8', linewidth=1.2,
                                    alpha=0.7, label=_trunc(col_crono))
            l_clima = mlines.Line2D([], [], color='#c08858', linewidth=1.2,
                                    alpha=0.7, label=_trunc(col_clima))
            l_corr  = mlines.Line2D([], [], color='#e0e0e0', linewidth=1.6,
                                    label='r móvil')
            fig.legend(handles=[l_crono, l_clima, l_corr],
                       loc='upper center', ncol=3,
                       fontsize=8, framealpha=0.2,
                       facecolor=_c.c("BG_CARD"),
                       edgecolor=BO,
                       labelcolor='white',
                       bbox_to_anchor=(0.5, 0.97))
            fig.suptitle(titulo, fontsize=10, color=TT,
                         fontfamily='monospace')
        else:
            ax_r.set_title(titulo, fontsize=10, color=TT,
                           fontfamily='monospace', pad=10)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        self.result_panel.canvas.draw()
        self.result_panel.set_title(
            f"CORRELACIONES MÓVILES  ·  ventana={ven}a  ·  paso={paso}a"
        )

    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar", "correlaciones_moviles",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            self.result_panel.fig.savefig(path, dpi=300, bbox_inches='tight',
                                           facecolor=constantes.c("BG_RESULT"))
