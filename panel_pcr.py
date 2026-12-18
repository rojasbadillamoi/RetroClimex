# panel_pcr.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QComboBox, QCheckBox, QListWidget, QListWidgetItem,
    QPushButton, QMessageBox, QAbstractItemView, QLabel
)
from PyQt6.QtCore import Qt

import constantes
from constantes import (
    COLOR_BG, COLOR_BG_CARD, COLOR_BG_RESULT, COLOR_BORDER, COLOR_BORDER_SOFT,
    COLOR_TEXT, COLOR_TEXT_DIM, COLOR_TEXT_TITLE, COLOR_PCR, COLOR_CLIMA,
    MESES_ABREV, VENTANA_24
)
from widgets import (
    FileDropZone, ResultPanel, RunButton, SecButton,
    SectionLabel, InfoButton, ProgressBar, HDivider,
    PreblanqueoBox, AYUDA_PREBLANQUEO
)
from workers import PCRWorker, leer_df


class PanelPCR(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker  = None
        self._res     = None
        self._cronos  = []   # lista de rutas cargadas
        self._build_ui()



    def _style_crono_list(self):
        BC = constantes.c("BG_CARD"); BO = constantes.c("BORDER")
        BS = constantes.c("BORDER_SOFT"); TD = constantes.c("TEXT_DIM"); TX = constantes.c("TEXT")
        from constantes import COLOR_PCR
        self.crono_list.setStyleSheet(f"""
            QListWidget {{
                background: {BC};
                border: 1px solid {BO};
                border-radius: 6px;
                color: {TX};
                font-size: 14px;
                font-family: 'DM Mono', monospace;
            }}
            QListWidget::item:selected {{
                background: {BS};
                color: {COLOR_PCR};
            }}
        """)

    def _style_add_btn(self):
        from constantes import COLOR_PCR
        self._add_btn.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1.5px dashed {COLOR_PCR};
                border-radius: 5px;
                color: {COLOR_PCR};
                font-size: 13px;
                font-weight: 600;
                padding: 4px 8px;
            }}
            QPushButton:hover {{
                background: {COLOR_PCR}22;
                border-style: solid;
            }}
        """)

    def _style_del_btn(self):
        self._del_btn.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1.5px solid #c0392b;
                border-radius: 5px;
                color: #e07070;
                font-size: 13px;
                font-weight: 600;
                padding: 4px 8px;
            }}
            QPushButton:hover {{
                background: #c0392b22;
                color: #ff9090;
            }}
        """)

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
        self._style_crono_list()
        if hasattr(self, '_add_btn'): self._style_add_btn()
        if hasattr(self, '_del_btn'): self._style_del_btn()
        if hasattr(self, 'box_pw'): self.box_pw.refresh_theme()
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
            "Reconstrucción por Componentes Principales (PCR)",
            "Combina múltiples cronologías con PCA y calibra una regresión múltiple sobre los N primeros componentes.\n\nCaptura la varianza climática común entre sitios, reduciendo ruido local. Verificación cruzada con estadísticos RE y CE.\n\nRequiere al menos 2 cronologías. Los componentes no pueden superar el número de cronologías.\n\n"
            "ELECCIÓN DE COMPONENTES\n"
            "El R² de calibración nunca baja al agregar componentes: es aritmética, no evidencia, así que no sirve para elegir N. El RE de leave-one-out sí baja cuando el modelo empieza a sobreajustar. La curva del panel muestra los dos: línea punteada el R² de calibración, línea sólida el RE validado, línea vertical el óptimo y un cuadrado tu selección actual. Si el cuadrado no cae sobre el máximo de la línea sólida, estás sobreajustando.\n\n"
            + AYUDA_PREBLANQUEO,
            accent=COLOR_PCR
        ))
        lay.addWidget(HDivider())
        # ── Lista de cronologías predictoras ──
        lay.addWidget(SectionLabel("Cronologías predictoras"))

        self.crono_list = QListWidget()
        self.crono_list.setFixedHeight(110)
        self.crono_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self._style_crono_list()
        lay.addWidget(self.crono_list)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+ Agregar")
        add_btn.setFixedHeight(28)
        self._add_btn = add_btn
        self._style_add_btn()
        add_btn.clicked.connect(self._add_crono)

        del_btn = QPushButton("✕ Quitar")
        del_btn.setFixedHeight(28)
        self._del_btn = del_btn
        self._style_del_btn()
        del_btn.clicked.connect(self._remove_crono)

        btn_row.addWidget(add_btn)
        btn_row.addWidget(del_btn)
        lay.addLayout(btn_row)

        # ── Clima ──
        self.fz_clima = FileDropZone("Clima",
                                     "Año + 12 meses · .csv / .xlsx",
                                     accent=COLOR_CLIMA)
        lay.addWidget(self.fz_clima)
        lay.addWidget(HDivider())

        lay.addWidget(SectionLabel("Parámetros"))

        for lbl, attr, items, sel in [
            ("N° componentes PCA", "cmb_ncomp", [str(i) for i in range(1, 8)], "3"),
            ("Mes objetivo",       "cmb_mes",   VENTANA_24, "Sep"),
            ("Delta (meses)",      "cmb_delta", [str(i) for i in range(12)], "2"),
            ("Operación",          "cmb_op",    ["mean", "sum"], "mean"),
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

        self.box_pw = PreblanqueoBox(accent=COLOR_PCR)
        lay.addWidget(self.box_pw)

        lay.addWidget(HDivider())
        self.progress = ProgressBar(COLOR_PCR)
        lay.addWidget(self.progress)
        self.run_btn = RunButton("Reconstruir PCR", COLOR_PCR)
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
        self.result_panel = ResultPanel("RECONSTRUCCIÓN PCR")
        return self.result_panel

    def _add_crono(self):
        from PyQt6.QtWidgets import QFileDialog
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Agregar cronologías predictoras", "",
            "Archivos de datos (*.csv *.xlsx *.xls)",
            options=QFileDialog.Option.DontUseNativeDialog)
        for p in paths:
            if p not in self._cronos:
                self._cronos.append(p)
                item = QListWidgetItem(os.path.basename(p))
                item.setData(Qt.ItemDataRole.UserRole, p)
                self.crono_list.addItem(item)

    def _remove_crono(self):
        for item in self.crono_list.selectedItems():
            path = item.data(Qt.ItemDataRole.UserRole)
            if path in self._cronos:
                self._cronos.remove(path)
            self.crono_list.takeItem(self.crono_list.row(item))

    def _run(self):
        if len(self._cronos) < 2:
            QMessageBox.warning(self, "Datos insuficientes",
                                "Agrega al menos 2 cronologías predictoras para PCR.")
            return
        if not self.fz_clima.is_loaded:
            QMessageBox.warning(self, "Datos faltantes", "Carga el archivo de clima.")
            return
        try:
            lista_dfs    = [leer_df(p) for p in self._cronos]
            lista_nombres= [os.path.basename(p) for p in self._cronos]
            df_clima     = leer_df(self.fz_clima.path)
        except Exception as e:
            QMessageBox.critical(self, "Error al leer archivo", str(e))
            return

        n_comp = int(self.cmb_ncomp.currentText())
        if n_comp > len(self._cronos):
            QMessageBox.warning(
                self, "N° componentes inválido",
                f"No puedes usar más componentes ({n_comp}) que cronologías ({len(self._cronos)})."
            )
            return

        self.run_btn.set_running()
        self.progress.start()
        self._worker = PCRWorker(
            lista_dfs, lista_nombres, df_clima,
            mes=self.cmb_mes.currentText(),
            delta=int(self.cmb_delta.currentText()),
            op=self.cmb_op.currentText(),
            n_comp=n_comp,
            preblanqueo=self.box_pw.activo,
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
        r2        = stats.get('R2_Calibracion_Total', 0)

        fig = self.result_panel.fig
        fig.clear()
        curva = stats.get('Curva_LOOCV')
        if curva:
            # con curva: serie arriba, curva y tabla compartiendo la fila de abajo
            gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1],
                                  width_ratios=[1.6, 1], hspace=0.4, wspace=0.25)
            ax_plot = fig.add_subplot(gs[0, :])
            ax_tbl  = fig.add_subplot(gs[1, 0])
            ax_cur  = fig.add_subplot(gs[1, 1])
        else:
            gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.35)
            ax_plot = fig.add_subplot(gs[0])
            ax_tbl  = fig.add_subplot(gs[1])
            ax_cur  = None

        fig.patch.set_facecolor(constantes.c("BG_RESULT"))
        ax_plot.set_facecolor(constantes.c("BG_RESULT"))
        ax_tbl.set_facecolor(constantes.c("BG_RESULT"))
        ax_tbl.axis('off')

        idx = df_recon.index
        if 'IC_inferior' in df_recon.columns:
            nivel = stats.get('Nivel_IC', 0.95)
            ax_plot.fill_between(idx, df_recon['IC_inferior'], df_recon['IC_superior'],
                                 color='#e0e0e0', alpha=0.18, linewidth=0,
                                 label=f'IC {nivel*100:.0f}%', zorder=1)
        ax_plot.plot(idx, df_recon['Clima_Reconstruido'],
                     color='#e0e0e0', linewidth=1.5, label='Reconstrucción PCR', zorder=3)
        if 'Extrapolacion' in df_recon.columns:
            ex = df_recon['Extrapolacion'].fillna(False).astype(bool)
            if ex.any():
                ax_plot.plot(idx[ex], df_recon['Clima_Reconstruido'][ex],
                             linestyle='none', marker='.', markersize=4,
                             color='#d96ad9',
                             label=f'Extrapolación ({int(ex.sum())} años)', zorder=5)
        if 'Clima_Real' in df_recon.columns:
            ax_plot.plot(idx, df_recon['Clima_Real'],
                         color=COLOR_PCR, linewidth=1.8,
                         label='Datos instrumentales', zorder=4)

        n_comp = int(self.cmb_ncomp.currentText())
        ax_plot.text(0.02, 0.97,
                     f"R² calibración = {r2:.3f}  ·  {n_comp} componentes  ·  {len(self._cronos)} cronologías",
                     transform=ax_plot.transAxes, fontsize=8.5,
                     color=COLOR_PCR, va='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor=constantes.c("BG_CARD"),
                               edgecolor=constantes.c("BORDER"), alpha=0.9))
        ax_plot.set_title(f'Reconstrucción PCR  ·  {col_clima}',
                          fontsize=10, color=constantes.c("TEXT_TITLE"),
                          fontfamily='monospace', pad=8)
        ax_plot.set_ylabel(col_clima, fontsize=9, color=constantes.c("TEXT_DIM"),
                           fontfamily='monospace')
        ax_plot.legend(frameon=False, fontsize=8, labelcolor=constantes.c("TEXT_DIM"),
                       loc='upper right')
        ax_plot.tick_params(colors=constantes.c("TEXT_DIM"), labelsize=8)
        for sp in ax_plot.spines.values():
            sp.set_edgecolor(constantes.c("BORDER"))
        ax_plot.spines['top'].set_visible(False)
        ax_plot.spines['right'].set_visible(False)

        # Curva de selección del número de componentes
        if ax_cur is not None:
            ax_cur.set_facecolor(constantes.c("BG_RESULT"))
            ks   = [c['n_componentes'] for c in curva]
            res  = [c['RE'] for c in curva]
            r2s  = [c['R2_Calibracion'] for c in curva]
            opt  = stats.get('N_Componentes_Optimo')
            ax_cur.plot(ks, r2s, color=constantes.c("TEXT_DIM"), linewidth=1,
                        linestyle='--', marker='o', markersize=3, label='R² calib.')
            ax_cur.plot(ks, res, color=COLOR_PCR, linewidth=1.6,
                        marker='o', markersize=4, label='RE leave-one-out')
            if opt is not None:
                ax_cur.axvline(opt, color='#d96ad9', linewidth=1, linestyle=':')
                ax_cur.annotate(f'óptimo: {opt}', xy=(opt, max(res)),
                                xytext=(3, 5), textcoords='offset points',
                                fontsize=7, color='#d96ad9', fontfamily='monospace')
            ax_cur.axhline(0, color=constantes.c("BORDER"), linewidth=0.8)
            if n_comp in ks:
                ax_cur.plot([n_comp], [res[ks.index(n_comp)]], marker='s',
                            markersize=6, markerfacecolor='none',
                            markeredgecolor='#e0e0e0', linestyle='none',
                            label='seleccionado')
            ax_cur.set_xlabel('n componentes', fontsize=7.5,
                              color=constantes.c("TEXT_DIM"), fontfamily='monospace')
            ax_cur.set_title('Selección de componentes', fontsize=8,
                             color=constantes.c("TEXT_TITLE"), fontfamily='monospace')
            ax_cur.tick_params(colors=constantes.c("TEXT_DIM"), labelsize=7)
            ax_cur.legend(frameon=False, fontsize=6.5,
                          labelcolor=constantes.c("TEXT_DIM"), loc='lower right')
            ax_cur.set_xticks(ks)
            for sp in ax_cur.spines.values():
                sp.set_edgecolor(constantes.c("BORDER"))
            ax_cur.spines['top'].set_visible(False)
            ax_cur.spines['right'].set_visible(False)

        # Tabla de estadísticos
        stat_items = [
            ('R² Cal.',      f"{r2:.3f}"),
            ('R² aj.',       f"{stats.get('R2_Ajustado', float('nan')):.3f}"),
            ('RE LOO',       f"{stats.get('RE_LOOCV', float('nan')):.3f}"),
            ('RE (v.2)',     f"{stats.get('RE_Verif_2', 0):.3f}"),
            ('CE (v.2)',     f"{stats.get('CE_Verif_2', 0):.3f}"),
            ('DW',           f"{stats.get('Durbin_Watson', float('nan')):.2f}"),
            ('Extrap.',      f"{stats.get('N_Extrapolados', 0)}"),
            ('Período 1',    str(stats.get('Periodo 1 (Entrena)', '—'))),
            ('Período 2',    str(stats.get('Periodo 2 (Verifica)', '—'))),
        ]
        # Al compartir la fila con la curva el ancho es la mitad: se reparte en
        # dos bloques etiqueta/valor para que siga siendo legible.
        corte = 5 if ax_cur is not None else 7
        if len(stat_items) > corte:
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
        tbl.set_fontsize(7.5 if ax_cur is not None else 8)
        alto = 0.5 / len(bloques)
        for (row, col), cell in tbl.get_celld().items():
            cell.set_height(alto)
            cell.set_facecolor(constantes.c("BG_CARD") if row % 2 else '#0a1520')
            cell.set_edgecolor(constantes.c("BORDER"))
            cell.set_text_props(color=COLOR_PCR if row % 2 else constantes.c("TEXT_DIM"),
                                fontfamily='monospace')

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        self.result_panel.canvas.draw()
        self.result_panel.set_title(
            f"RECONSTRUCCIÓN PCR  ·  {col_clima}  ·  {n_comp} comp.  ·  R²={r2:.3f}"
        )

    def _export(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar", "reconstruccion_pcr",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;CSV de datos (*.csv)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if not path or not self._res:
            return
        if path.endswith('.csv'):
            self._res['df_recon'].to_csv(path)
        else:
            self.result_panel.fig.savefig(path, dpi=300, bbox_inches='tight',
                                           facecolor=constantes.c("BG_RESULT"))
