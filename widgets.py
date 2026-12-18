# widgets.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import constantes
from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QSizePolicy, QFrame, QProgressBar, QDialog, QToolButton,
    QCheckBox, QComboBox
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QDragEnterEvent, QDropEvent

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# Acento fijo (no cambia con el tema)
from constantes import COLOR_RESPO, COLOR_CLIMA

# ── helpers dinámicos ─────────────────────────────────────────────────────────
def _c(key):       return constantes.c(key)
def _BG():         return constantes.c("BG")
def _BP():         return constantes.c("BG_PANEL")
def _BC():         return constantes.c("BG_CARD")
def _BR():         return constantes.c("BG_RESULT")
def _BO():         return constantes.c("BORDER")
def _BS():         return constantes.c("BORDER_SOFT")
def _TX():         return constantes.c("TEXT")
def _TD():         return constantes.c("TEXT_DIM")
def _TT():         return constantes.c("TEXT_TITLE")

# ── Tooltips descriptivos ─────────────────────────────────────────────────────
TOOLTIPS = {
    "Operación": (
        "Forma de agregar los meses en la ventana:\n"
        "  mean → promedio  |  sum → acumulado\n"
        "  max → máximo     |  min → mínimo"
    ),
    "Delta máximo (meses)": (
        "Máximo de meses en la agrupación estacional.\n"
        "Delta=0: un solo mes.  Delta=5: ventanas de 1–6 meses."
    ),
    "Significancia": (
        "Nivel para resaltar celdas:\n"
        "  * p<0.10  ** p<0.05  *** p<0.01"
    ),
    "Pre-blanqueo ARMA": (
        "Elimina autocorrelación antes de correlacionar.\n"
        "Útil cuando las series tienen tendencia o ciclos."
    ),
    "Ventana (años)": (
        "Años en cada ventana de correlación móvil.\n"
        "Recomendado ≥ 20 años."
    ),
    "Paso (años)": (
        "Desplazamiento entre ventanas consecutivas.\n"
        "Paso=1: máxima resolución."
    ),
    "N° años extremos": (
        "Años de mayor y menor crecimiento a analizar.\n"
        "Valor típico: 5–10."
    ),
    "Ventana SEA (±años)": (
        "Años antes/después del evento extremo.\n"
        "±5 → ventana de 11 años centrada en el evento."
    ),
    "Iteraciones bootstrap": (
        "Remuestreos para calcular intervalos de confianza.\n"
        "Más iteraciones = más precisión, más tiempo."
    ),
    "Mes objetivo": (
        "Mes final de la ventana climática a reconstruir.\n"
        "Ej: Sep + Delta=2 → promedio Jul–Ago–Sep."
    ),
    "Delta (meses)": (
        "Meses adicionales hacia atrás desde el mes objetivo.\n"
        "Delta=0: solo el mes objetivo."
    ),
    "N° componentes PCA": (
        "Componentes principales a usar como predictores.\n"
        "Recomendado: 2–4. No puede superar nº de cronologías."
    ),
}

# ── Último directorio recordado ───────────────────────────────────────────────
_last_dir = ""
def _last_dir_get():
    return _last_dir if _last_dir else os.path.expanduser("~")
def _last_dir_set(path):
    global _last_dir
    _last_dir = path


# ══════════════════════════════════════════════════════════════════════════════
# FILE DROP ZONE
# ══════════════════════════════════════════════════════════════════════════════
class FileDropZone(QWidget):
    file_loaded  = pyqtSignal(str)
    file_cleared = pyqtSignal()

    def __init__(self, label, subtitle, accent=None, parent=None):
        super().__init__(parent)
        self.accent    = accent or COLOR_RESPO
        self._label    = label
        self._subtitle = subtitle
        self._loaded   = False
        self._path     = None
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(68)
        self.setToolTip(
            f"Clic para buscar un archivo de {label.lower()}, "
            "o arrastra un .csv / .xlsx aquí.\n"
            "Clic de nuevo para quitarlo."
        )
        self._build_ui()
        self._apply_style(False)

    def _build_ui(self):
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 14, 0)
        lay.setSpacing(12)
        self.icon_lbl = QLabel("↑")
        self.icon_lbl.setFixedSize(36, 36)
        self.icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text_col = QVBoxLayout()
        text_col.setSpacing(3)
        self.name_lbl = QLabel(self._label)
        self.sub_lbl  = QLabel(self._subtitle)
        text_col.addWidget(self.name_lbl)
        text_col.addWidget(self.sub_lbl)
        lay.addWidget(self.icon_lbl)
        lay.addLayout(text_col)
        lay.addStretch()

    def _apply_style(self, loaded):
        BR = _BR(); BO = _BO(); BS = _BS(); TX = _TX(); TD = _TD()
        if loaded:
            self.setStyleSheet(f"""
                FileDropZone {{
                    border: 1.5px solid {self.accent};
                    border-radius: 8px;
                    background: transparent;
                }}
            """)
            self.icon_lbl.setStyleSheet(f"""
                QLabel {{
                    background: {self.accent};
                    border: 1px solid {self.accent};
                    border-radius: 6px;
                    font-size: 16px;
                    color: white;
                }}
            """)
            self.icon_lbl.setText("✓")
            self.name_lbl.setStyleSheet(f"font-size:14px;font-weight:600;color:{self.accent};background:transparent;")
            self.sub_lbl.setStyleSheet(f"font-size:12px;color:{TD};background:transparent;")
        else:
            self.setStyleSheet(f"""
                FileDropZone {{
                    border: 1.5px dashed {BS};
                    border-radius: 8px;
                    background: transparent;
                }}
                FileDropZone:hover {{
                    border-color: {BO};
                }}
            """)
            self.icon_lbl.setStyleSheet(f"""
                QLabel {{
                    background: transparent;
                    border: 1px solid {BS};
                    border-radius: 6px;
                    font-size: 16px;
                    color: {TD};
                }}
            """)
            self.icon_lbl.setText("↑")
            self.name_lbl.setStyleSheet(f"font-size:14px;font-weight:600;color:{TD};background:transparent;")
            self.sub_lbl.setStyleSheet(f"font-size:12px;color:{BS};background:transparent;")

    def refresh_theme(self):
        self._apply_style(self._loaded)

    def mousePressEvent(self, event):
        self._clear() if self._loaded else self._open_dialog()

    def _open_dialog(self):
        from PyQt6.QtWidgets import QFileDialog, QApplication
        dlg = QFileDialog(self, f"Cargar {self._label}", _last_dir_get())
        dlg.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dlg.setNameFilters([
            "Archivos de datos (*.csv *.xlsx *.xls)",
            "Todos los archivos (*)"
        ])
        dlg.setFileMode(QFileDialog.FileMode.ExistingFile)
        # Aplicar el stylesheet actual de la app al diálogo
        dlg.setStyleSheet(QApplication.instance().styleSheet())
        # Forzar que los botones internos (toolbar) hereden el color de texto
        for btn in dlg.findChildren(__import__('PyQt6').QtWidgets.QToolButton):
            btn.setStyleSheet(
                f"color: {constantes.c('TEXT')};"
                f"background: {constantes.c('BG_CARD')};"
                "border: none;"
            )
        if dlg.exec():
            paths = dlg.selectedFiles()
            if paths:
                path = paths[0]
                _last_dir_set(os.path.dirname(path))
                self._set_file(path)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            url = event.mimeData().urls()[0].toLocalFile()
            if url.lower().endswith(('.csv', '.xlsx', '.xls')):
                event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        path = event.mimeData().urls()[0].toLocalFile()
        _last_dir_set(os.path.dirname(path))
        self._set_file(path)

    def _set_file(self, path):
        self._path   = path
        self._loaded = True
        fname = os.path.basename(path)
        try:
            import pandas as pd
            df = pd.read_excel(path) if path.lower().endswith(('.xlsx','.xls')) \
                 else pd.read_csv(path, sep=None, engine='python')
            self.sub_lbl.setText(f"{fname}  ·  {len(df)} filas")
        except Exception:
            self.sub_lbl.setText(fname)
        self._apply_style(True)
        self.file_loaded.emit(path)

    def _clear(self):
        self._path   = None
        self._loaded = False
        self.sub_lbl.setText(self._subtitle)
        self._apply_style(False)
        self.file_cleared.emit()

    @property
    def path(self):     return self._path
    @property
    def is_loaded(self): return self._loaded


# ══════════════════════════════════════════════════════════════════════════════
# MATPLOTLIB CANVAS
# ══════════════════════════════════════════════════════════════════════════════
class MplCanvas(FigureCanvas):
    def __init__(self, width=6, height=4, dpi=100, parent=None):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.fig.patch.set_facecolor(_BR())
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: transparent; border: none;")

    def refresh_bg(self):
        """Actualiza el fondo del canvas cuando cambia el tema."""
        self.fig.patch.set_facecolor(_BR())
        self.setStyleSheet("background: transparent; border: none;")
        for ax in self.fig.get_axes():
            ax.set_facecolor(_BR())
        self.draw()

    def clear(self):
        self.fig.clear()
        self.draw()

    def get_ax(self, **kwargs):
        ax = self.fig.add_subplot(111, **kwargs)
        ax.set_facecolor(_BR())
        ax.tick_params(colors=_TD(), labelsize=11)
        ax.xaxis.label.set_color(_TD())
        ax.yaxis.label.set_color(_TD())
        ax.title.set_color(_TT())
        for sp in ax.spines.values():
            sp.set_edgecolor(_BO())
        return ax


# ══════════════════════════════════════════════════════════════════════════════
# RESULT PANEL
# ══════════════════════════════════════════════════════════════════════════════
class ResultPanel(QWidget):
    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self._title = title
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Barra superior
        self._bar = QWidget()
        self._bar.setFixedHeight(40)
        bar_lay = QHBoxLayout(self._bar)
        bar_lay.setContentsMargins(16, 0, 10, 0)

        self.title_lbl = QLabel(self._title)

        self.expand_btn = QToolButton()
        self.expand_btn.setText("⤢")
        self.expand_btn.setToolTip("Abrir gráfico en ventana grande (maximizable)")
        self.expand_btn.setFixedSize(30, 30)
        self.expand_btn.clicked.connect(self._open_expanded)

        bar_lay.addWidget(self.title_lbl)
        bar_lay.addStretch()
        bar_lay.addWidget(self.expand_btn)

        self.canvas = MplCanvas()

        self._container = QWidget()
        c_lay = QVBoxLayout(self._container)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)
        c_lay.addWidget(self._bar)
        c_lay.addWidget(self.canvas)
        lay.addWidget(self._container)

        self._apply_style()

    def _apply_style(self):
        BR = _BR(); BO = _BO(); BS = _BS(); TD = _TD(); TT = _TT(); TX = _TX()
        self._bar.setStyleSheet(
            f"background:{BR}; border-bottom:1px solid {BO}; border-radius:10px 10px 0 0;"
        )
        self.title_lbl.setStyleSheet(
            f"font-size:13px; color:{TD}; background:transparent; border:none;"
        )
        self.expand_btn.setStyleSheet(f"""
            QToolButton {{
                background: transparent;
                border: 1px solid {BO};
                border-radius: 5px;
                color: {TD};
                font-size: 15px;
            }}
            QToolButton:hover {{
                background: {BS};
                color: {TT};
            }}
        """)
        self._container.setStyleSheet(f"""
            QWidget {{
                background: {BR};
                border: 1px solid {BO};
                border-radius: 10px;
            }}
        """)

    def refresh_theme(self):
        """Llamar desde ventana_principal al cambiar de tema."""
        self._apply_style()
        self.canvas.refresh_bg()

    def set_title(self, title):
        self._title = title
        self.title_lbl.setText(title)

    def _open_expanded(self):
        dlg = _ExpandedWindow(self.canvas.fig, self._title, self)
        dlg.show()

    @property
    def fig(self):
        return self.canvas.fig


# ══════════════════════════════════════════════════════════════════════════════
# VENTANA EXPANDIDA
# ══════════════════════════════════════════════════════════════════════════════
class _ExpandedWindow(QDialog):
    """
    Ventana expandida que muestra una COPIA de la figura sin robar el canvas
    original. La figura se renderiza en un buffer PNG y se recrea localmente.
    """
    def __init__(self, fig, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1200, 750)
        self._orig_fig = fig   # guardar referencia para exportar

        # Crear figura nueva del mismo tamaño y copiar el contenido via PNG
        import io
        from matplotlib.figure import Figure as MplFigure

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=120,
                    bbox_inches='tight', facecolor=fig.get_facecolor())
        buf.seek(0)

        # Mostrar el PNG en un nuevo canvas independiente
        import matplotlib.image as mpimg
        img = mpimg.imread(buf)
        fig_copy = MplFigure(figsize=(12, 7.5), facecolor=_BR())
        ax = fig_copy.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.axis('off')

        canvas = FigureCanvas(fig_copy)

        save_btn = QPushButton("↓  Guardar imagen")
        save_btn.setFixedWidth(180)
        save_btn.setToolTip("Guardar como PNG, PDF o SVG")
        save_btn.clicked.connect(self._save)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 8)
        lay.addWidget(canvas)
        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 8, 0)
        row.addStretch()
        row.addWidget(save_btn)
        lay.addLayout(row)

    def _save(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar imagen", "",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            self._orig_fig.savefig(path, dpi=300, bbox_inches='tight',
                                   facecolor=_BR())


# ══════════════════════════════════════════════════════════════════════════════
# BOTONES
# ══════════════════════════════════════════════════════════════════════════════
class RunButton(QPushButton):
    def __init__(self, label, color, parent=None):
        super().__init__(label, parent)
        self._label = label
        self._color = color
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._reset)
        self._apply_idle()

    def _apply_idle(self):
        self.setText(self._label)
        self.setEnabled(True)
        self.setStyleSheet(f"""
            QPushButton {{
                background: {self._color};
                border: none; border-radius: 8px;
                color: white;
                padding: 11px 24px;
                font-size: 14px; font-weight: 600;
            }}
            QPushButton:hover {{ background: {self._color}cc; }}
            QPushButton:disabled {{ background: #1a2a3a; color: #2a4050; }}
        """)

    def set_running(self):
        self.setText("Calculando…")
        self.setEnabled(False)
        self.setStyleSheet(f"""
            QPushButton {{
                background: {self._color}88;
                border: none; border-radius: 8px;
                color: white; padding: 11px 24px; font-size: 14px;
            }}
        """)

    def set_done(self):
        self.setText("✓  Listo")
        self.setEnabled(False)
        self.setStyleSheet("""
            QPushButton {
                background: #1e7a3a; border: none; border-radius: 8px;
                color: white; padding: 11px 24px; font-size: 14px;
            }
        """)
        self._timer.start(3000)

    def set_error(self, msg="Error"):
        self.setText(f"✗  {msg}")
        self.setEnabled(True)
        self.setStyleSheet("""
            QPushButton {
                background: #7a2020; border: none; border-radius: 8px;
                color: #ffbbbb; padding: 11px 24px; font-size: 14px;
            }
        """)
        self._timer.start(4000)

    def _reset(self):
        self._apply_idle()

    def refresh_theme(self):
        if self.isEnabled():
            self._apply_idle()


class SecButton(QPushButton):
    def __init__(self, label, parent=None):
        super().__init__(f"↓  {label}", parent)
        self.refresh_theme()

    def refresh_theme(self):
        BS = _BS(); BO = _BO(); TX = _TX(); TD = _TD()
        self.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1px solid {BS};
                border-radius: 8px;
                color: {TD};
                padding: 9px 14px; font-size: 13px;
            }}
            QPushButton:hover {{ border-color: {BO}; color: {TX}; }}
            QPushButton:disabled {{ border-color: {BS}; color: {BS}; }}
        """)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION LABEL, PROGRESS, DIVIDER
# ══════════════════════════════════════════════════════════════════════════════
class SectionLabel(QLabel):
    def __init__(self, text, parent=None):
        super().__init__(text.upper(), parent)
        self.refresh_theme()
        tip = TOOLTIPS.get(text)
        if tip:
            self.setToolTip(tip)

    def refresh_theme(self):
        TD = _TD()
        self.setStyleSheet(f"""
            font-size: 12px;
            color: {TD};
            letter-spacing: 0.08em;
            font-weight: 600;
            background: transparent;
        """)


class ProgressBar(QProgressBar):
    def __init__(self, color=None, parent=None):
        super().__init__(parent)
        self._color = color or COLOR_RESPO
        self.setRange(0, 0)
        self.setFixedHeight(4)
        self.setTextVisible(False)
        self._apply_style()
        self.hide()

    def _apply_style(self):
        BC = _BC()
        self.setStyleSheet(f"""
            QProgressBar {{ background: {BC}; border: none; border-radius: 2px; }}
            QProgressBar::chunk {{ background: {self._color}; border-radius: 2px; }}
        """)

    def start(self): self.show()
    def stop(self):  self.hide()
    def refresh_theme(self): self._apply_style()


class HDivider(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.HLine)
        self.setFixedHeight(1)
        self.refresh_theme()

    def refresh_theme(self):
        self.setStyleSheet(f"color: {_BO()}; background: {_BO()};")


# ══════════════════════════════════════════════════════════════════════════════
# DESC LABEL — descripción breve al tope de cada panel
# ══════════════════════════════════════════════════════════════════════════════
class DescLabel(QLabel):
    """Banda descriptiva con borde de acento al tope del panel de controles."""

    def __init__(self, text: str, accent: str = None, parent=None):
        super().__init__(text, parent)
        self._accent = accent
        self.setWordWrap(True)
        self.refresh_theme()

    def refresh_theme(self):
        BP  = _BP()
        BO  = _BO()
        TD  = _TD()
        acc = self._accent or COLOR_RESPO
        self.setStyleSheet(f"""
            QLabel {{
                background: {BP};
                border-left: 3px solid {acc};
                border-radius: 0px 4px 4px 0px;
                color: {TD};
                font-size: 11px;
                font-family: 'DM Mono', monospace;
                padding: 6px 10px 6px 10px;
            }}
        """)


# ══════════════════════════════════════════════════════════════════════════════
# PRE-BLANQUEO — casilla + criterio de orden + guía de cuándo usarlo
# ══════════════════════════════════════════════════════════════════════════════

# Texto largo, para el diálogo de Info de los paneles de reconstrucción.
AYUDA_PREBLANQUEO = (
    "PRE-BLANQUEO ARMA\n"
    "El ancho de anillo de un año depende del año anterior: reservas de carbohidratos, "
    "hojas y raíces formadas la temporada pasada. Esa persistencia es memoria biológica "
    "del árbol, no señal climática. El pre-blanqueo ajusta un modelo ARMA a la cronología "
    "y se queda con los residuos, que ya no arrastran esa memoria.\n\n"
    "Se aplica SÓLO a los predictores (las cronologías), igual que armawht1.m en "
    "geosa11.m de Meko. La variable climática no se toca: su persistencia -- acuíferos, "
    "nieve acumulada, lagos -- es física y real, y es parte de lo que se quiere reconstruir.\n\n"
    "CUÁNDO DEJARLO APAGADO\n"
    "• Caudal, precipitación acumulada, índices de sequía (PDSI, SPI) y cualquier "
    "reconstrucción cuyo objetivo sean sequías o períodos húmedos prolongados, "
    "variabilidad decadal o tendencias de largo plazo.\n"
    "• Razón: el ARMA que gana en una cronología estándar suele tener su raíz "
    "autorregresiva casi sobre el círculo unitario, es decir, lo que remueve es "
    "justamente la varianza de baja frecuencia. Medido con los datos de Patagonia Norte, "
    "la desviación estándar de la media móvil de 11 años cae de 44,7% a 31,2% de la "
    "desviación total. Esa es la banda donde viven las sequías multianuales: apagado "
    "la conservas.\n"
    "• La reconstrucción MATLAB publicada de Patagonia Norte se corrió así "
    "(kwhite=2, 'Non-whitened Predictors').\n\n"
    "CUÁNDO ENCENDERLO\n"
    "• Temperatura o precipitación de una estación corta, caudal de un mes puntual, "
    "y en general señal interanual: lo que te interesa es el año a año y la memoria "
    "biológica sólo agrega ruido correlacionado.\n"
    "• Cuando el Durbin-Watson de los residuos queda muy por debajo de 2, señal de que "
    "sobra estructura temporal en el predictor.\n"
    "• Mejora el ajuste anual: en Patagonia Norte el R² sube de 0,464 a 0,498 y el RE "
    "de leave-one-out de +0,429 a +0,466.\n\n"
    "Si tus cronologías ya son del tipo 'residual' (ARSTAN les quitó la "
    "autocorrelación), no lo enciendas: estarías pre-blanqueando dos veces. El "
    "criterio lo detecta y elige orden 0, pero es mejor no pedirlo.\n\n"
    "CRITERIO DE ORDEN\n"
    "• AIC penaliza 2 por parámetro. Es el equivalente al FPE de armawht1.m, así que "
    "es la opción fiel a MATLAB. Eficiente para predicción, pero elige un orden de más "
    "en cerca de 1 de cada 4 series.\n"
    "• BIC penaliza ln(n) por parámetro: con 900 años eso es 3,4 veces más duro. "
    "Identifica mejor el orden verdadero y deja el pre-blanqueo en orden 0 (o sea, "
    "apagado) más seguido.\n"
    "• En la práctica importa poco: cuando la cronología tiene persistencia fuerte los "
    "dos criterios eligen lo mismo, y la pérdida de baja frecuencia ocurre ya con el "
    "primer término autorregresivo, no por agregar el tercero.\n\n"
    "El orden que se eligió queda registrado en el campo Modelo_Preblanqueo de los "
    "estadísticos, para poder declararlo."
)

# Etiqueta visible -> valor que esperan las funciones de analisis
CRITERIO_ARMA_OPCIONES = {
    "AIC (como MATLAB)": "aic",
    "BIC (más estricto)": "bic",
}

_HINT_PW_OFF = (
    "APAGADO · conserva la varianza de baja frecuencia. Es lo adecuado para caudal, "
    "precipitación acumulada o índices de sequía, y para estudiar sequías prolongadas "
    "o variabilidad decadal. Así se corrió la reconstrucción MATLAB de Patagonia Norte."
)
_HINT_PW_ON = (
    "ENCENDIDO · quita la persistencia biológica del predictor. Mejora el ajuste año a "
    "año, pero remueve varianza de baja frecuencia (en Patagonia Norte, 44,7% → 31,2% "
    "de la señal en la media móvil de 11 años). No lo uses si el objetivo son sequías "
    "prolongadas, ni sobre cronologías ya residuales."
)


class PreblanqueoBox(QWidget):
    """
    Casilla de pre-blanqueo con selector de criterio y guía de uso visible.

    Vive en widgets.py para que el panel univariado y el de PCR muestren
    exactamente el mismo texto. Expone:
        .activo          -> bool
        .criterio        -> 'aic' | 'bic'
        .chk             -> el QCheckBox, para conectar señales
    """

    def __init__(self, accent: str = None, parent=None):
        super().__init__(parent)
        self._accent = accent or COLOR_RESPO

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.chk = QCheckBox("Pre-blanqueo ARMA (predictores)")
        lay.addWidget(self.chk)

        self.lbl_criterio = SectionLabel("Criterio de orden")
        lay.addWidget(self.lbl_criterio)
        self.cmb_criterio = QComboBox()
        self.cmb_criterio.addItems(list(CRITERIO_ARMA_OPCIONES))
        lay.addWidget(self.cmb_criterio)

        self.hint = DescLabel(_HINT_PW_OFF, accent=self._accent)
        lay.addWidget(self.hint)

        self.chk.toggled.connect(self._on_toggle)
        self._on_toggle(False)

    def _on_toggle(self, activo: bool):
        self.lbl_criterio.setVisible(activo)
        self.cmb_criterio.setVisible(activo)
        self.hint.setText(_HINT_PW_ON if activo else _HINT_PW_OFF)

    # ── API que usan los paneles ──────────────────────────────────────────────
    @property
    def activo(self) -> bool:
        return self.chk.isChecked()

    @property
    def criterio(self) -> str:
        return CRITERIO_ARMA_OPCIONES[self.cmb_criterio.currentText()]

    def refresh_theme(self):
        self.lbl_criterio.refresh_theme()
        self.hint.refresh_theme()


# ══════════════════════════════════════════════════════════════════════════════
# INFO BUTTON — botón que abre diálogo con descripción del análisis
# ══════════════════════════════════════════════════════════════════════════════
class InfoButton(QPushButton):
    """Botón pequeño '? Info' que abre un diálogo descriptivo con 'Saber más'."""

    def __init__(self, titulo: str, descripcion: str, accent: str = None,
                 url_saber_mas: str = "", parent=None):
        super().__init__("  ⓘ  Info", parent)
        self._titulo      = titulo
        self._descripcion = descripcion
        self._accent      = accent or COLOR_RESPO
        self._url         = url_saber_mas
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_theme()
        self.clicked.connect(self._mostrar_dialogo)

    def refresh_theme(self):
        acc = self._accent
        BG  = _BC()
        BO  = _BO()
        TX  = _TX()
        self.setStyleSheet(f"""
            QPushButton {{
                background: transparent;
                border: 1.5px solid {acc};
                border-radius: 6px;
                color: {acc};
                font-size: 12px;
                font-weight: 600;
                padding: 5px 12px;
                text-align: left;
            }}
            QPushButton:hover {{
                background: {acc}22;
            }}
        """)

    def _mostrar_dialogo(self):
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QLabel, QPushButton, QHBoxLayout
        import constantes as _c
        dlg = QDialog(self.window())
        dlg.setWindowTitle(f"Acerca de: {self._titulo}")
        dlg.setMinimumWidth(440)
        dlg.setMaximumWidth(520)

        acc = self._accent
        BG  = _c.c("BG_PANEL")
        BC  = _c.c("BG_CARD")
        BO  = _c.c("BORDER")
        TX  = _c.c("TEXT")
        TD  = _c.c("TEXT_DIM")

        dlg.setStyleSheet(f"""
            QDialog {{
                background: {BG};
            }}
            QLabel {{
                color: {TX};
                font-family: 'DM Mono', monospace;
                font-size: 13px;
                background: transparent;
            }}
            QPushButton {{
                border-radius: 6px;
                font-size: 13px;
                padding: 7px 16px;
            }}
        """)

        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)

        # Título con barra de color de acento
        title_lbl = QLabel(self._titulo)
        title_lbl.setStyleSheet(f"""
            font-size: 15px;
            font-weight: 700;
            color: {acc};
            border-left: 4px solid {acc};
            padding-left: 10px;
            background: transparent;
        """)
        lay.addWidget(title_lbl)

        # Separador
        sep = QLabel()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background: {BO}; border: none;")
        lay.addWidget(sep)

        # Descripción
        desc_lbl = QLabel(self._descripcion)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet(f"""
            color: {TX};
            font-size: 13px;
            line-height: 1.5;
            background: {BC};
            border: 1px solid {BO};
            border-radius: 6px;
            padding: 12px;
        """)
        lay.addWidget(desc_lbl)

        # Fila de botones
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        if self._url:
            saber_btn = QPushButton("  ↗  Saber más")
            saber_btn.setStyleSheet(f"""
                QPushButton {{
                    background: transparent;
                    border: 1.5px solid {acc};
                    color: {acc};
                    font-weight: 600;
                }}
                QPushButton:hover {{ background: {acc}22; }}
            """)
            saber_btn.clicked.connect(lambda: __import__('webbrowser').open(self._url))
            btn_row.addWidget(saber_btn)
        else:
            saber_btn = QPushButton("  ↗  Saber más")
            saber_btn.setStyleSheet(f"""
                QPushButton {{
                    background: transparent;
                    border: 1.5px solid {BO};
                    color: {TD};
                }}
                QPushButton:hover {{ background: {BO}22; }}
            """)
            saber_btn.setToolTip("Próximamente: documentación detallada")
            btn_row.addWidget(saber_btn)

        btn_row.addStretch()

        cerrar_btn = QPushButton("Cerrar")
        cerrar_btn.setStyleSheet(f"""
            QPushButton {{
                background: {acc};
                border: none;
                color: white;
                font-weight: 600;
            }}
            QPushButton:hover {{ background: {acc}cc; }}
        """)
        cerrar_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(cerrar_btn)

        lay.addLayout(btn_row)
        dlg.exec()
