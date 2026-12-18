# constantes.py — RetroClimex
# SPDX-License-Identifier: GPL-3.0-or-later

APP_NAME    = "RetroClimex"
APP_VERSION = "2.0.0"
APP_AUTHOR  = "Moisés E. Rojas-Badilla"
APP_EMAIL   = "moisese.rojasbadilla@gmail.com"

MESES_ABREV = ['Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Sep','Oct','Nov','Dic']
MESES_PREV  = [f'p{m}' for m in MESES_ABREV[4:]]
MESES_CURR  = MESES_ABREV[:]
MESES_FUT   = [f'f{m}' for m in MESES_ABREV[:4]]
VENTANA_24  = MESES_PREV + MESES_CURR + MESES_FUT

# ── COLORES DE ACENTO (fijos en ambos temas) ──────────────────────────────────
COLOR_RESPO     = "#2e7fd4"
COLOR_MOVIL     = "#8e44ad"
COLOR_TENDENCIA = "#1e9e55"
COLOR_EXTREMOS  = "#d63031"
COLOR_SEA       = "#d68910"
COLOR_RECON     = "#0e8a76"
COLOR_PCR       = "#7d3c98"
COLOR_CLIMA     = "#c0652a"

# ── PALETAS ───────────────────────────────────────────────────────────────────
DARK = {
    "BG":          "#060d14",
    "BG_PANEL":    "#08121a",
    "BG_CARD":     "#0d1e2e",
    "BG_RESULT":   "#080f17",
    "BORDER":      "#1e3448",
    "BORDER_SOFT": "#2e4e68",
    "TEXT":        "#d0e4f8",
    "TEXT_DIM":    "#8aaac8",
    "TEXT_TITLE":  "#eef6ff",
}

LIGHT = {
    "BG":          "#f0f4f8",
    "BG_PANEL":    "#e2eaf2",
    "BG_CARD":     "#ffffff",
    "BG_RESULT":   "#f7fafd",
    "BORDER":      "#b0c4d8",
    "BORDER_SOFT": "#90aec8",
    "TEXT":        "#1a2a3a",
    "TEXT_DIM":    "#3a5570",
    "TEXT_TITLE":  "#0d1e2e",
}

# ── ESTADO ACTIVO ─────────────────────────────────────────────────────────────
_tema_activo = "dark"

def get_tema() -> str:
    return _tema_activo

def c(key: str) -> str:
    """Acceso dinámico al color del tema actual. Usar en lugar de las variables."""
    palette = DARK if _tema_activo == "dark" else LIGHT
    return palette[key]

def set_tema(nombre: str):
    global _tema_activo, ESTILO_OSCURO
    _tema_activo = nombre
    # Actualizar también las variables legacy para compatibilidad
    _sync_legacy_vars()
    ESTILO_OSCURO = build_stylesheet()

def _sync_legacy_vars():
    """Sincroniza las variables globales legacy (COLOR_BG etc.) con el tema activo."""
    global COLOR_BG, COLOR_BG_PANEL, COLOR_BG_CARD, COLOR_BG_RESULT, \
           COLOR_BORDER, COLOR_BORDER_SOFT, COLOR_TEXT, COLOR_TEXT_DIM, COLOR_TEXT_TITLE
    t = DARK if _tema_activo == "dark" else LIGHT
    COLOR_BG          = t["BG"]
    COLOR_BG_PANEL    = t["BG_PANEL"]
    COLOR_BG_CARD     = t["BG_CARD"]
    COLOR_BG_RESULT   = t["BG_RESULT"]
    COLOR_BORDER      = t["BORDER"]
    COLOR_BORDER_SOFT = t["BORDER_SOFT"]
    COLOR_TEXT        = t["TEXT"]
    COLOR_TEXT_DIM    = t["TEXT_DIM"]
    COLOR_TEXT_TITLE  = t["TEXT_TITLE"]

# Inicializar variables legacy
_sync_legacy_vars()

# ── STYLESHEET ────────────────────────────────────────────────────────────────
def build_stylesheet() -> str:
    t   = DARK if _tema_activo == "dark" else LIGHT
    BG  = t["BG"];  BP = t["BG_PANEL"];  BC = t["BG_CARD"]
    BO  = t["BORDER"];  BS = t["BORDER_SOFT"]
    TX  = t["TEXT"];  TD = t["TEXT_DIM"];  TT = t["TEXT_TITLE"]

    return f"""
/* ── BASE ── */
QMainWindow, QDialog {{
    background-color: {BG};
    color: {TX};
    font-family: 'DM Mono', 'Courier New', monospace;
    font-size: 16px;
}}
QWidget {{
    background-color: {BG};
    color: {TX};
    font-family: 'DM Mono', 'Courier New', monospace;
    font-size: 16px;
}}
/* ── TABS ── */
QTabWidget::pane  {{ border: none; background: {BG}; }}
QTabWidget::tab-bar {{ alignment: left; }}
QTabBar::tab {{
    background: {BP};
    color: {TD};
    border: none;
    border-bottom: 2px solid transparent;
    padding: 11px 20px;
    font-size: 14px;
}}
QTabBar::tab:selected {{
    color: {TT};
    border-bottom: 2px solid {COLOR_RESPO};
    background: {BP};
}}
QTabBar::tab:hover:!selected {{ color: {TX}; }}
/* ── INPUTS ── */
QComboBox {{
    background: {BC};
    border: 1px solid {BS};
    border-radius: 6px;
    color: {TX};
    padding: 7px 12px;
    font-size: 14px;
    min-height: 30px;
}}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{
    background: {BC};
    border: 1px solid {BO};
    color: {TX};
    selection-background-color: {BS};
    font-size: 14px;
}}
QSpinBox {{
    background: {BC};
    border: 1px solid {BS};
    border-radius: 6px;
    color: {TX};
    padding: 7px 12px;
    font-size: 14px;
    min-height: 30px;
}}
QSpinBox::up-button, QSpinBox::down-button {{
    background: {BS};
    border: none;
    width: 18px;
}}
/* ── BUTTONS ── */
QPushButton {{
    background: {BS};
    border: none;
    border-radius: 8px;
    color: {TX};
    padding: 10px 18px;
    font-size: 14px;
}}
QPushButton:hover   {{ background: {BO}; }}
QPushButton:disabled {{ background: {BP}; color: {BS}; }}
/* ── LABELS ── */
QLabel {{
    color: {TX};
    font-family: 'DM Mono', monospace;
    font-size: 16px;
    background: transparent;
}}
/* ── SCROLLBARS ── */
QScrollBar:vertical   {{ background: {BP}; width: 7px; border: none; }}
QScrollBar::handle:vertical {{ background: {BS}; border-radius: 3px; min-height: 20px; }}
QScrollBar:horizontal {{ background: {BP}; height: 7px; border: none; }}
QScrollBar::handle:horizontal {{ background: {BS}; border-radius: 3px; min-width: 20px; }}
/* ── MISC ── */
QSplitter::handle {{ background: {BO}; }}
QProgressBar {{
    background: {BC}; border: 1px solid {BO};
    border-radius: 4px; color: transparent; height: 4px;
}}
QProgressBar::chunk {{ background: {COLOR_RESPO}; border-radius: 4px; }}
QCheckBox {{
    color: {TX}; font-size: 14px; spacing: 8px;
}}
QCheckBox::indicator {{
    width: 17px; height: 17px;
    border: 1.5px solid {BS};
    border-radius: 3px;
    background: {BC};
}}
QCheckBox::indicator:checked {{ background: {COLOR_RESPO}; border-color: {COLOR_RESPO}; }}
QFrame[frameShape="4"], QFrame[frameShape="5"] {{ color: {BO}; }}
QToolTip {{
    background: {BC};
    color: {TX};
    border: 1px solid {BS};
    border-radius: 5px;
    padding: 7px 11px;
    font-size: 13px;
}}
QListWidget {{
    background: {BC};
    border: 1px solid {BO};
    border-radius: 6px;
    color: {TX};
    font-size: 14px;
}}
QListWidget::item:selected {{ background: {BS}; color: {TT}; }}
"""

# Alias para compatibilidad con main_respo.py que importa ESTILO_OSCURO
ESTILO_OSCURO = build_stylesheet()

# ── DATASTORE — datos compartidos entre pestañas ─────────────────────────────
class _DataStore:
    """Almacena los DataFrames activos de cronología y clima para todas las pestañas."""
    def __init__(self):
        self._crono_path = None
        self._clima_path = None
        self._crono_df   = None
        self._clima_df   = None
        self._listeners  = []   # callbacks que se llaman al actualizar

    def set_crono(self, path: str, df):
        self._crono_path = path
        self._crono_df   = df
        self._notify()

    def set_clima(self, path: str, df):
        self._clima_path = path
        self._clima_df   = df
        self._notify()

    @property
    def crono_path(self):  return self._crono_path
    @property
    def clima_path(self):  return self._clima_path
    @property
    def crono_df(self):    return self._crono_df
    @property
    def clima_df(self):    return self._clima_df
    @property
    def has_crono(self):   return self._crono_df is not None
    @property
    def has_clima(self):   return self._clima_df is not None

    def add_listener(self, fn):
        """Registra un callback fn() que se llama cada vez que cambian los datos."""
        if fn not in self._listeners:
            self._listeners.append(fn)

    def _notify(self):
        for fn in self._listeners:
            try:
                fn()
            except Exception:
                pass

DATA = _DataStore()
