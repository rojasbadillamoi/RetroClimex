# ventana_principal.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QStatusBar, QToolButton
)
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

import constantes
from constantes import APP_NAME, APP_VERSION, get_tema, set_tema, build_stylesheet
from panel_respo     import PanelRespo
from panel_movil     import PanelMovil
from panel_tendencia import PanelTendencia
from panel_extremos  import PanelExtemos
from panel_sea       import PanelSEA
from panel_recon     import PanelRecon
from panel_pcr       import PanelPCR
from panel_clima     import PanelClima


TAB_DEFS = [
    ("Funcion Respuesta",  PanelRespo,
     "Correlacion entre cronologia y clima en ventana de 24 meses.\nMapa de calor con coeficientes de Pearson y significancia."),
    ("Corr. Moviles",      PanelMovil,
     "Correlacion en ventanas deslizantes de N anos.\nDetecta cambios en la relacion clima-crecimiento a lo largo del tiempo."),
    ("Tendencias",         PanelTendencia,
     "Regresiones lineales sobre cronologia y clima.\nMuestra pendiente, p-valor e intervalo de confianza."),
    ("Anos Extremos",      PanelExtemos,
     "Identifica los N anos de mayor y menor crecimiento.\nCalcula anomalias climaticas mensuales promedio (Z-score)."),
    ("SEA",                PanelSEA,
     "Superposed Epoch Analysis: promedia cronologia y clima\ncentrado en anos extremos, con intervalos bootstrap al 95%."),
    ("Reconstruccion",     PanelRecon,
     "Reconstruccion univariada: calibra regresion, verifica\ncon RE/CE y extiende al periodo pre-instrumental."),
    ("PCR",                PanelPCR,
     "Reconstruccion multivariada: reduce cronologias con PCA\ny calibra regresion sobre los componentes principales."),
    ("Analisis Climatico",  PanelClima,
     "Explora series climaticas a escala diaria, mensual y anual.\nFiltros por año, mes, umbral y tendencia lineal."),
]

TAB_ICONS = [
    "◈  Funcion Respuesta",
    "⟿  Corr. Moviles",
    "↗  Tendencias",
    "⊞  Anos Extremos",
    "⊕  SEA",
    "⌁  Reconstruccion",
    "⊗  PCR",
    "☁  Análisis Climático",
]


class VentanaPrincipal(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}  ·  MoiCedrus")
        self.resize(1380, 860)
        self.setMinimumSize(1024, 700)
        self._paneles = []
        self._build_ui()
        self._apply_theme_to_app()

    # ── TEMA ──────────────────────────────────────────────────────────────────
    def _apply_theme_to_app(self):
        QApplication.instance().setStyleSheet(build_stylesheet())
        constantes.ESTILO_OSCURO = build_stylesheet()

    def _toggle_theme(self):
        nuevo = "light" if get_tema() == "dark" else "dark"
        set_tema(nuevo)
        self._apply_theme_to_app()
        # Refrescar widgets con estilos propios (no cubiertos por stylesheet global)
        self._refresh_all_custom_widgets()
        # Actualizar icono
        if nuevo == "light":
            self._theme_btn.setText("🌙")
            self._theme_btn.setToolTip("Cambiar a tema oscuro")
        else:
            self._theme_btn.setText("☀️")
            self._theme_btn.setToolTip("Cambiar a tema claro")

    def _refresh_all_custom_widgets(self):
        """Recorre todos los paneles y refresca sus widgets con estilos propios."""
        import widgets as W
        # Refrescar header y statusbar
        self._refresh_header()
        self._refresh_statusbar()
        # Recorrer recursivamente todos los hijos buscando widgets con refresh_theme
        self._recurse_refresh(self)

    def _recurse_refresh(self, widget):
        """Llama refresh_theme() en cualquier widget que lo implemente."""
        if hasattr(widget, 'refresh_theme') and widget is not self:
            try:
                widget.refresh_theme()
            except Exception:
                pass
        for child in widget.findChildren(__import__('PyQt6').QtWidgets.QWidget):
            if hasattr(child, 'refresh_theme'):
                try:
                    child.refresh_theme()
                except Exception:
                    pass

    # ── CONSTRUCCION ──────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())
        root.addWidget(self._build_tabs())
        self._build_statusbar()

    def _build_header(self):
        self._header = QWidget()
        self._header.setFixedHeight(54)
        lay = QHBoxLayout(self._header)
        lay.setContentsMargins(20, 0, 20, 0)
        lay.setSpacing(14)

        icon = QLabel("🌲")
        icon.setFixedSize(36, 36)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet("""
            background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                stop:0 #1a3a5a, stop:1 #2a5a8a);
            border: 1px solid #2a4a6a;
            border-radius: 8px;
            font-size: 18px;
        """)

        self._name_lbl = QLabel(APP_NAME)
        self._sub_lbl  = QLabel(
            f"MoiCedrus  ·  Funcion de Respuesta Climatica  ·  v{APP_VERSION}"
        )
        name_col = QVBoxLayout()
        name_col.setSpacing(2)
        name_col.addWidget(self._name_lbl)
        name_col.addWidget(self._sub_lbl)

        self._theme_btn = QToolButton()
        self._theme_btn.setText("☀️")
        self._theme_btn.setToolTip("Cambiar a tema claro")
        self._theme_btn.setFixedSize(34, 34)
        self._theme_btn.clicked.connect(self._toggle_theme)

        lay.addWidget(icon)
        lay.addLayout(name_col)
        lay.addStretch()
        lay.addWidget(self._theme_btn)

        self._refresh_header()
        return self._header

    def _refresh_header(self):
        t = constantes.DARK if get_tema() == "dark" else constantes.LIGHT
        BG = t["BG_PANEL"]; BO = t["BORDER"]
        TX = t["TEXT"]; TD = t["TEXT_DIM"]; TT = t["TEXT_TITLE"]
        self._header.setStyleSheet(
            f"QWidget {{ background: {BG}; border-bottom: 1px solid {BO}; }}"
        )
        self._name_lbl.setStyleSheet(
            f"font-size:16px; font-weight:600; color:{TT};"
            f"font-family:'Sora','Segoe UI',sans-serif;"
            f"background:transparent; border:none;"
        )
        self._sub_lbl.setStyleSheet(
            f"font-size:11px; color:{TD}; letter-spacing:0.08em;"
            f"background:transparent; border:none;"
        )
        self._theme_btn.setStyleSheet(f"""
            QToolButton {{
                background: transparent;
                border: 1px solid {BO};
                border-radius: 6px;
                color: {TD};
                font-size: 15px;
            }}
            QToolButton:hover {{ background: {BO}; color: {TX}; }}
        """)

    def _build_tabs(self):
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setTabPosition(QTabWidget.TabPosition.North)
        for (name, PanelClass, tooltip), icon_label in zip(TAB_DEFS, TAB_ICONS):
            panel = PanelClass()
            self._paneles.append(panel)
            self.tabs.addTab(panel, icon_label)
            idx = self.tabs.count() - 1
            self.tabs.setTabToolTip(idx, tooltip)
        return self.tabs

    def _build_statusbar(self):
        sb = QStatusBar()
        sb.setFixedHeight(30)
        self.setStatusBar(sb)

        self._sb_crono = QLabel("Cronologia: —")
        self._sb_clima = QLabel("Clima: —")
        self._sb_n     = QLabel("n: —")
        self._sb_last  = QLabel("Ultimo analisis: —")
        self._sb_seps  = []

        def sep():
            s = QLabel("|")
            self._sb_seps.append(s)
            return s

        for lbl in [self._sb_crono, self._sb_clima, self._sb_n, self._sb_last]:
            lbl.setStyleSheet("padding: 0 12px;")

        sb.addWidget(self._sb_crono); sb.addWidget(sep())
        sb.addWidget(self._sb_clima); sb.addWidget(sep())
        sb.addWidget(self._sb_n);     sb.addWidget(sep())
        sb.addWidget(self._sb_last)

        self._statusbar = sb
        self._refresh_statusbar()

    def _refresh_statusbar(self):
        t = constantes.DARK if get_tema() == "dark" else constantes.LIGHT
        BP = t["BG_PANEL"]; BO = t["BORDER"]; TD = t["TEXT_DIM"]
        self._statusbar.setStyleSheet(f"""
            QStatusBar {{
                background: {BP};
                border-top: 1px solid {BO};
                color: {TD};
                font-size: 12px;
                font-family: 'DM Mono', monospace;
            }}
        """)
        for lbl in [self._sb_crono, self._sb_clima, self._sb_n, self._sb_last]:
            lbl.setStyleSheet(f"color:{TD}; font-size:12px; padding:0 12px; background:transparent;")
        for s in self._sb_seps:
            s.setStyleSheet(f"color:{BO}; background:transparent;")

    # ── API publica ────────────────────────────────────────────────────────────
    def set_status(self, crono='—', clima='—', n='—', ultimo='—'):
        self._sb_crono.setText(f"Cronologia: {crono}")
        self._sb_clima.setText(f"Clima: {clima}")
        self._sb_n.setText(f"n: {n}")
        self._sb_last.setText(f"Ultimo: {ultimo}")
