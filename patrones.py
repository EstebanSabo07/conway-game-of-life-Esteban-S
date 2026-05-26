"""
============================================================
Tarea 1: Juego de la Vida de Conway
============================================================
Estudiante  : Esteban Gutiérrez Saborío
Carrera     : Bachillerato en Ingeniería en Ciencia de Datos
Universidad : Lead University
Curso       : Computación Paralela y Distribuida (TTCT0017)
Profesor    : Johansell Villalobos Cubillo
Entrega     : miércoles 27 de mayo de 2026
============================================================

Módulo de patrones clásicos del Juego de la Vida de Conway.

Categorías implementadas:
    - Estructuras estáticas (Still lifes): Block, Beehive, Loaf
    - Osciladores: Blinker (T=2), Toad (T=2), Beacon (T=2), Pulsar (T=3)
    - Naves espaciales: Glider, LWSS (Light-Weight SpaceShip)
    - Generadores: Gosper Glider Gun

Cada función retorna un np.ndarray uint8 de dimensiones (rows, cols)
con el patrón centrado o en la posición indicada.
"""

import numpy as np
from typing import Tuple, Optional


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------

def _place(grid: np.ndarray, pattern: np.ndarray, offset: Tuple[int, int]) -> np.ndarray:
    """
    Coloca `pattern` sobre `grid` en la posición `offset` (fila, col).
    Recorta el patrón si excede los límites de la grilla.
    """
    r0, c0 = offset
    pr, pc = pattern.shape
    gr, gc = grid.shape

    r1 = min(r0 + pr, gr)
    c1 = min(c0 + pc, gc)
    pr_clip = r1 - r0
    pc_clip = c1 - c0

    if pr_clip > 0 and pc_clip > 0:
        grid[r0:r1, c0:c1] = pattern[:pr_clip, :pc_clip]
    return grid


def _center_offset(grid_shape: Tuple[int, int], pattern_shape: Tuple[int, int]) -> Tuple[int, int]:
    """Calcula el offset para centrar `pattern_shape` en `grid_shape`."""
    r_off = (grid_shape[0] - pattern_shape[0]) // 2
    c_off = (grid_shape[1] - pattern_shape[1]) // 2
    return max(r_off, 0), max(c_off, 0)


# ---------------------------------------------------------------------------
# Patrones base (matrices mínimas)
# ---------------------------------------------------------------------------

# Estructuras estáticas -------------------------------------------------------

_BLOCK = np.array([
    [1, 1],
    [1, 1],
], dtype=np.uint8)

_BEEHIVE = np.array([
    [0, 1, 1, 0],
    [1, 0, 0, 1],
    [0, 1, 1, 0],
], dtype=np.uint8)

_LOAF = np.array([
    [0, 1, 1, 0],
    [1, 0, 0, 1],
    [0, 1, 0, 1],
    [0, 0, 1, 0],
], dtype=np.uint8)

# Osciladores -----------------------------------------------------------------

_BLINKER_H = np.array([
    [1, 1, 1],
], dtype=np.uint8)  # Fase horizontal del Blinker

_TOAD = np.array([
    [0, 1, 1, 1],
    [1, 1, 1, 0],
], dtype=np.uint8)

_BEACON = np.array([
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [0, 0, 1, 1],
], dtype=np.uint8)

_PULSAR = np.array([
    [0,0,1,1,1,0,0,0,1,1,1,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,0,0,0,0,1,0,1,0,0,0,0,1],
    [1,0,0,0,0,1,0,1,0,0,0,0,1],
    [1,0,0,0,0,1,0,1,0,0,0,0,1],
    [0,0,1,1,1,0,0,0,1,1,1,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,1,1,1,0,0,0,1,1,1,0,0],
    [1,0,0,0,0,1,0,1,0,0,0,0,1],
    [1,0,0,0,0,1,0,1,0,0,0,0,1],
    [1,0,0,0,0,1,0,1,0,0,0,0,1],
    [0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,1,1,1,0,0,0,1,1,1,0,0],
], dtype=np.uint8)

# Naves espaciales ------------------------------------------------------------

_GLIDER = np.array([
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 1],
], dtype=np.uint8)

_LWSS = np.array([
    [0, 1, 0, 0, 1],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 1],
    [1, 1, 1, 1, 0],
], dtype=np.uint8)

# Generadores -----------------------------------------------------------------

_GOSPER_GUN = np.array([
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,1],
    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,1],
    [1,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [1,1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,1,1,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Funciones públicas — retornan grillas completas
# ---------------------------------------------------------------------------

def block(rows: int = 10, cols: int = 10, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Estructura estática 2×2 (Still Life).
    Permanece igual en cada generación: ninguna celda cambia de estado.
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _BLOCK.shape)
    return _place(grid, _BLOCK, off)


def beehive(rows: int = 10, cols: int = 12, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Estructura estática 3×4 en forma de panal (Still Life).
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _BEEHIVE.shape)
    return _place(grid, _BEEHIVE, off)


def loaf(rows: int = 12, cols: int = 12, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Estructura estática 4×4 (Still Life).
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _LOAF.shape)
    return _place(grid, _LOAF, off)


def blinker(rows: int = 10, cols: int = 10, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Oscilador de periodo 2: alterna entre orientación horizontal y vertical.
    Es el oscilador más pequeño del Juego de la Vida.
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _BLINKER_H.shape)
    return _place(grid, _BLINKER_H, off)


def toad(rows: int = 10, cols: int = 12, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Oscilador de periodo 2: dos filas de tres celdas se deslizan.
    En la siguiente generación el patrón rota 180 grados.
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _TOAD.shape)
    return _place(grid, _TOAD, off)


def beacon(rows: int = 12, cols: int = 12, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Oscilador de periodo 2: dos bloques 2×2 comparten una esquina.
    Las esquinas internas parpadean alternativamente.
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _BEACON.shape)
    return _place(grid, _BEACON, off)


def pulsar(rows: int = 20, cols: int = 20, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Oscilador de periodo 3: uno de los más conocidos y simétricos.
    Forma una estrella de 12 puntos que late cada 3 generaciones.
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _PULSAR.shape)
    return _place(grid, _PULSAR, off)


def glider(rows: int = 20, cols: int = 20, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Nave espacial más pequeña: se desplaza en diagonal.
    Regresa a su forma original cada 4 generaciones, habiendo avanzado
    1 celda en diagonal (velocidad c/4 en terminología de Conway).
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or (1, 1)
    return _place(grid, _GLIDER, off)


def lwss(rows: int = 20, cols: int = 20, offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    LWSS — Light-Weight SpaceShip: se desplaza horizontalmente.
    Vuelve a su forma cada 4 generaciones habiendo avanzado 2 celdas
    hacia la derecha (velocidad c/2).
    """
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or _center_offset((rows, cols), _LWSS.shape)
    return _place(grid, _LWSS, off)


def gosper_glider_gun(rows: int = 50, cols: int = 60,
                      offset: Optional[Tuple[int,int]] = None) -> np.ndarray:
    """
    Gosper Glider Gun: primera estructura descubierta que genera celdas
    de forma ilimitada. Emite un Glider cada 30 generaciones.
    Requiere al menos una grilla de ~12×40 para funcionar correctamente.
    """
    if rows < 12 or cols < 40:
        raise ValueError(
            "La Gosper Glider Gun requiere grilla >= 12 filas x 40 columnas."
        )
    grid = np.zeros((rows, cols), dtype=np.uint8)
    off = offset or (1, 1)
    return _place(grid, _GOSPER_GUN, off)


# ---------------------------------------------------------------------------
# Registro de todos los patrones disponibles
# ---------------------------------------------------------------------------

PATTERNS = {
    # nombre               : (funcion,    descripcion,              tipo)
    "block":               (block,       "Bloque 2x2 estatico",    "estatico"),
    "beehive":             (beehive,     "Panal de abejas",        "estatico"),
    "loaf":                (loaf,        "Hogaza de pan",          "estatico"),
    "blinker":             (blinker,     "Oscilador periodo 2",    "oscilador"),
    "toad":                (toad,        "Sapo, periodo 2",        "oscilador"),
    "beacon":              (beacon,      "Baliza, periodo 2",      "oscilador"),
    "pulsar":              (pulsar,      "Pulsar, periodo 3",      "oscilador"),
    "glider":              (glider,      "Nave diagonal c/4",      "nave"),
    "lwss":                (lwss,        "Nave horizontal c/2",    "nave"),
    "gosper_glider_gun":   (gosper_glider_gun, "Canon de gliders", "generador"),
}


def listar_patrones() -> None:
    """Imprime todos los patrones disponibles con su descripción."""
    print(f"\n{'Nombre':<22} {'Tipo':<12} Descripcion")
    print("-" * 55)
    for nombre, (_, desc, tipo) in PATTERNS.items():
        print(f"  {nombre:<20} {tipo:<12} {desc}")
    print()


def obtener_patron(nombre: str, rows: int = 30, cols: int = 30) -> np.ndarray:
    """
    Retorna la grilla para el patrón indicado.

    Parámetros
    ----------
    nombre : str
        Nombre del patrón (ver PATTERNS o listar_patrones()).
    rows, cols : int
        Dimensiones de la grilla de salida.
    """
    nombre = nombre.lower().replace(" ", "_").replace("-", "_")
    if nombre not in PATTERNS:
        disponibles = ", ".join(PATTERNS.keys())
        raise ValueError(
            f"Patron '{nombre}' no encontrado. Disponibles: {disponibles}"
        )
    func, _, _ = PATTERNS[nombre]
    return func(rows, cols)


# ---------------------------------------------------------------------------
# Bloque de prueba rápida
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    listar_patrones()

    from game_of_life import GameOfLife

    # Demostración del Glider
    g = GameOfLife(10, 10, initial_state=glider(10, 10))
    print("Glider generacion 0:")
    print(g)
    g.run(4)
    print(f"Glider generacion 4 (desplazado 1 celda en diagonal):")
    print(g)
