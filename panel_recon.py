# panel_recon.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QComboBox, QCheckBox, QMessageBox, QLabel, QFrame
)
from PyQt6.QtCore import Qt

import constantes
from constantes import DATA
from constantes import (
    COLOR_BG, COLOR_BG_CARD, COLOR_BG_RESULT, COLOR_BORDER, COLOR_BORDER_SOFT,
    COLOR_TEXT, COLOR_TEXT_DIM, COLOR_TEXT_TITLE, COLOR_RECON, COLOR_CLIMA,
    MESES_ABREV, VENTANA_24
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider,
    PreblanqueoBox, AYUDA_PREBLANQUEO
)
from workers import ReconWorker, leer_df

# Etiqueta visible -> valor que espera analisis.calcular_reconstruccion
VALIDACION_OPCIONES = {
    "Ambas":            "ambos",
    "Leave-one-out":    "loocv",
    "Mitades (50/50)":  "mitades",
}


class PanelRecon(QWidget):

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
        if hasattr(self, 'box_pw'):
            self.box_pw.refresh_theme()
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
            "Reconstrucción Climática Univariada",
            "Calibra un modelo de regresión lineal simple entre la cronología y la variable climática seleccionada, y lo aplica al período completo de la cronología para extender la serie más allá del registro instrumental.\n\n"
            "VALIDACIÓN\n"
            "• Leave-one-out: reajusta la recta dejando un año fuera cada vez y predice ese año. Usa los n años completos. Es el esquema de geosa11.m (Meko) y del script de Jeff.\n"
            "• Mitades: calibra en una mitad del período instrumental y verifica en la otra. Detecta pérdida de habilidad por no-estacionariedad, pero con sólo n/2 años los estadísticos son más ruidosos.\n"
            "• Ambas: reporta las dos. Recomendado.\n\n"
            "ESTADÍSTICOS\n"
            "RE y CE comparten el error pero difieren en el modelo nulo: RE se mide contra la media de calibración y CE contra la del propio período de verificación. CE es el más exigente. En leave-one-out coinciden, porque ambos períodos son el mismo.\n"
            "Positivos indican habilidad predictiva.\n\n"
            "DW (Durbin-Watson) cerca de 2 indica residuos sin autocorrelación; muy por debajo sugiere que falta estructura temporal en el modelo.\n\n"
            "La banda sombreada es el intervalo de predicción, que se ensancha en los años cuyo valor de cronología se aleja del rango calibrado. Los puntos marcan años en extrapolación: fuera del rango del predictor usado para calibrar, donde el modelo es menos confiable.\n\n"
            + AYUDA_PREBLANQUEO,
            accent=COLOR_RECON
        ))
        lay.addWidget(HDivider())
        lay.addWidget(SectionLabel("Datos de entrada"))
        self.fz_crono = FileDropZone("Cronología completa",
                                     "Serie completa · .csv / .xlsx",
                                     accent=COLOR_RECON)
        self.fz_clima = FileDropZone("Clima",
                                     "Año + 12 meses · .csv / .xlsx",
                                     accent=COLOR_CLIMA)
        lay.addWidget(self.fz_crono)
        lay.addWidget(self.fz_clima)
        lay.addWidget(HDivider())

        lay.addWidget(SectionLabel("Parámetros"))

        for lbl, attr, items, sel in [
            ("Mes objetivo",  "cmb_mes",   VENTANA_24, "Sep"),
            ("Delta (meses)", "cmb_delta", [str(i) for i in range(12)], "2"),
            ("Operación",     "cmb_op",    ["mean", "sum"], "mean"),
            ("Validación",    "cmb_valid", list(VALIDACION_OPCIONES), "Ambas"),
        ]:
            sl = QVBoxLayout(); sl.setSpacing(4)
            sl.addWidget(SectionLabel(lbl))
            cmb = QComboBox()
            cmb.addItems(items)
            cmb.setCurrentText(sel)
            sl.addWidget(cmb)
            setattr(self, attr, cmb)
            lay.addLayout(sl)

        self.cmb_mes.currentTextChanged.connect(self._sync_delta)
        self._sync_delta(self.cmb_mes.currentText())

        self.box_pw = PreblanqueoBox(accent=COLOR_RECON)
        lay.addWidget(self.box_pw)

        lay.addWidget(HDivider())
        self.progress = ProgressBar(COLOR_RECON)
        lay.addWidget(self.progress)
        self.run_btn = RunButton("Reconstruir", COLOR_RECON)
        self.run_btn.clicked.connect(self._run)
        lay.addWidget(self.run_btn)
        self.exp_btn = SecButton("Exportar CSV + gráfico")
        self.exp_btn.setEnabled(False)
        self.exp_btn.clicked.connect(self._export)
        lay.addWidget(self.exp_btn)
        lay.addStretch()
        return w

    def _sync_delta(self, mes: str):
        """Limita el delta a las ventanas que caben dentro de los 24 meses."""
        if mes not in VENTANA_24:
            return
        max_delta = VENTANA_24.index(mes)
        previo = self.cmb_delta.currentText()
        self.cmb_delta.blockSignals(True)
        self.cmb_delta.clear()
        self.cmb_delta.addItems([str(i) for i in range(min(max_delta, 11) + 1)])
        if previo and int(previo) <= max_delta:
            self.cmb_delta.setCurrentText(previo)
        self.cmb_delta.blockSignals(False)

    def _build_result(self):
        self.result_panel = ResultPanel("RECONSTRUCCIÓN UNIVARIADA")
        return self.result_panel

    def _run(self):
        if not self.fz_crono.is_loaded or not self.fz_clima.is_loaded:
            QMessageBox.warning(self, "Datos faltantes",
                                "Carga la cronología y el clima antes de reconstruir.")
            return
        try:
            df_crono = leer_df(self.fz_crono.path)
            df_clima = leer_df(self.fz_clima.path)
        except Exception as e:
            QMessageBox.critical(self, "Error al leer archivo", str(e))
            return

        self.run_btn.set_running()
        self.progress.start()
        self._worker = ReconWorker(
            df_crono, df_clima,
            mes=self.cmb_mes.currentText(),
            delta=int(self.cmb_delta.currentText()),
            op=self.cmb_op.currentText(),
            preblanqueo=self.box_pw.activo,
            validacion=VALIDACION_OPCIONES[self.cmb_valid.currentText()],
            criterio_arma=self.box_pw.criterio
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
        stats     = res['stats']
        df_recon  = res['df_recon']
        col_clima = res['col_clima']

        fig = self.result_panel.fig
        fig.clear()

        # Layout: gráfico arriba (70%), tabla de estadísticos abajo (30%)
        gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.35)
        ax_plot = fig.add_subplot(gs[0])
        ax_tbl  = fig.add_subplot(gs[1])

        fig.patch.set_facecolor(constantes.c("BG_RESULT"))
        ax_plot.set_facecolor(constantes.c("BG_RESULT"))
        ax_tbl.set_facecolor(constantes.c("BG_RESULT"))
        ax_tbl.axis('off')

        # Gráfico
        idx = df_recon.index
        if 'IC_inferior' in df_recon.columns:
            nivel = stats.get('Nivel_IC', 0.95)
            ax_plot.fill_between(idx, df_recon['IC_inferior'], df_recon['IC_superior'],
                                 color='#e0e0e0', alpha=0.18, linewidth=0,
                                 label=f'IC {nivel*100:.0f}%', zorder=1)
        ax_plot.plot(idx, df_recon['Clima_Reconstruido'],
                     color='#e0e0e0', linewidth=1.5, label='Reconstrucción', zorder=3)
        if 'Extrapolacion' in df_recon.columns:
            ex = df_recon['Extrapolacion'].fillna(False).astype(bool)
            if ex.any():
                ax_plot.plot(idx[ex], df_recon['Clima_Reconstruido'][ex],
                             linestyle='none', marker='.', markersize=4,
                             color='#d96ad9',
                             label=f'Extrapolación ({int(ex.sum())} años)', zorder=5)
        if 'Clima_Real' in df_recon.columns:
            ax_plot.plot(idx, df_recon['Clima_Real'],
                         color=COLOR_RECON, linewidth=1.8,
                         label='Datos instrumentales', zorder=4)

        r2 = stats.get('R2_Calibracion_Total', 0)
        txt_r2 = f"R² calibración = {r2:.3f}"
        if 'RE_LOOCV' in stats:
            txt_r2 += f"\nRE leave-one-out = {stats['RE_LOOCV']:.3f}"
        ax_plot.text(0.02, 0.97, txt_r2,
                     transform=ax_plot.transAxes, fontsize=9,
                     color=COLOR_RECON, va='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor=constantes.c("BG_CARD"),
                               edgecolor=constantes.c("BORDER"), alpha=0.9))
        ax_plot.set_title(f'Reconstrucción de {col_clima}',
                          fontsize=10, color=constantes.c("TEXT_TITLE"),
                          fontfamily='monospace', pad=8)
        ax_plot.set_ylabel(col_clima, fontsize=9, color=constantes.c("TEXT_DIM"),
                           fontfamily='monospace')
        ax_plot.legend(frameon=False, fontsize=8, labelcolor=constantes.c("TEXT_DIM"))
        ax_plot.tick_params(colors=constantes.c("TEXT_DIM"), labelsize=8)
        for sp in ax_plot.spines.values():
            sp.set_edgecolor(constantes.c("BORDER"))
        ax_plot.spines['top'].set_visible(False)
        ax_plot.spines['right'].set_visible(False)

        # Tabla de estadísticos de verificación
        # La tabla se arma según el método de validación que se haya corrido
        def _f(clave, fmt="{:.3f}", defecto="—"):
            v = stats.get(clave)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                return defecto
            return fmt.format(v)

        stat_items = [('R² Cal.', _f('R2_Calibracion_Total')),
                      ('R² aj.',  _f('R2_Ajustado'))]
        if 'RE_LOOCV' in stats:
            stat_items += [
                ('R² LOO',   _f('R2_LOOCV')),
                ('RE LOO',   _f('RE_LOOCV')),
                ('CE LOO',   _f('CE_LOOCV')),
                ('RMSEv',    _f('RMSE_Validacion', "{:.2f}")),
            ]
        if 'RE_Verif_2' in stats:
            stat_items += [
                ('RE mit. 2', _f('RE_Verif_2')),
                ('CE mit. 2', _f('CE_Verif_2')),
                ('RE mit. 1', _f('RE_Verif_1')),
                ('CE mit. 1', _f('CE_Verif_1')),
            ]
        stat_items += [
            ('DW',      _f('Durbin_Watson', "{:.2f}")),
            ('Extrap.', _f('N_Extrapolados', "{:d}")),
        ]
        # Con las dos validaciones activas son 12 estadísticos: en una sola fila
        # quedan ilegibles, así que se reparten en dos bloques etiqueta/valor.
        if len(stat_items) > 7:
            mitad = (len(stat_items) + 1) // 2
            bloques = [stat_items[:mitad], stat_items[mitad:]]
        else:
            bloques = [stat_items]
        ancho = max(len(b) for b in bloques)

        cell_text = []
        for b in bloques:
            relleno = [''] * (ancho - len(b))
            cell_text.append([s[0] for s in b] + relleno)
            cell_text.append([s[1] for s in b] + relleno)

        tbl = ax_tbl.table(cellText=cell_text, loc='center', cellLoc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        alto = 0.5 / len(bloques)
        for (row, col), cell in tbl.get_celld().items():
            es_valor = row % 2 == 1          # filas impares llevan los números
            cell.set_facecolor(constantes.c("BG_CARD") if es_valor else '#0a1520')
            cell.set_edgecolor(constantes.c("BORDER"))
            cell.set_text_props(color=COLOR_RECON if es_valor else constantes.c("TEXT_DIM"),
                                fontfamily='monospace')
            cell.set_height(alto)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        self.result_panel.canvas.draw()
        self.result_panel.set_title(
            f"RECONSTRUCCIÓN UNIVARIADA  ·  {col_clima}  ·  R²={r2:.3f}"
        )

    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        import os
        path, filt = QFileDialog.getSaveFileName(
            self, "Exportar", "reconstruccion",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;CSV de datos (*.csv)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if not path or not self._res:
            return
        if path.endswith('.csv'):
            self._res['df_recon'].to_csv(path)
        else:
            self.result_panel.fig.savefig(path, dpi=300, bbox_inches='tight',
                                           facecolor=constantes.c("BG_RESULT"))
