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

Módulo principal: implementación orientada a objetos del
Juego de la Vida de Conway usando NumPy para máxima eficiencia.

Complejidad temporal por paso : O(n)  donde n = filas × columnas
Complejidad espacial           : O(n)  (dos grillas de tamaño n)
"""

import numpy as np
from scipy.signal import convolve2d
import time
from typing import Optional, List, Union


# ---------------------------------------------------------------------------
# Kernel de vecindad de Moore (8 vecinos)
# ---------------------------------------------------------------------------
_KERNEL = np.array(
    [[1, 1, 1],
     [1, 0, 1],
     [1, 1, 1]],
    dtype=np.uint8,
)


class GameOfLife:
    """
    Autómata celular — Juego de la Vida de John Horton Conway (1970).

    Reglas de Conway:
        1. Superpoblación : celda viva con > 3 vecinos vivos → muere.
        2. Soledad        : celda viva con < 2 vecinos vivos → muere.
        3. Supervivencia  : celda viva con 2 ó 3 vecinos vivos → sobrevive.
        4. Reproducción   : celda muerta con exactamente 3 vecinos vivos → nace.

    La frontera de la grilla es toroidal (periódica), lo que evita artefactos
    de borde y permite que patrones como el Glider no desaparezcan al llegar
    al límite.

    Parámetros
    ----------
    rows : int
        Número de filas de la grilla.
    cols : int
        Número de columnas de la grilla.
    initial_state : array-like, opcional
        Estado inicial (0 = muerta, 1 = viva). Si se omite se genera
        aleatoriamente con la densidad indicada.
    density : float
        Fracción de celdas vivas en la inicialización aleatoria [0, 1].
        Valor predeterminado: 0.3.
    seed : int, opcional
        Semilla del generador de números aleatorios (reproducibilidad).

    Atributos
    ---------
    grid       : np.ndarray uint8 (rows × cols) — estado actual
    generation : int — contador de generaciones transcurridas
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        initial_state: Optional[Union[np.ndarray, List]] = None,
        density: float = 0.3,
        seed: Optional[int] = None,
    ) -> None:
        if rows < 1 or cols < 1:
            raise ValueError("Las dimensiones de la grilla deben ser >= 1.")
        if not (0.0 <= density <= 1.0):
            raise ValueError("La densidad debe estar en el rango [0, 1].")

        self.rows: int = rows
        self.cols: int = cols
        self.generation: int = 0

        if initial_state is not None:
            arr = np.asarray(initial_state, dtype=np.uint8)
            if arr.shape != (rows, cols):
                raise ValueError(
                    f"initial_state debe tener forma ({rows}, {cols}), "
                    f"se recibio {arr.shape}."
                )
            self.grid: np.ndarray = arr.copy()
        else:
            rng = np.random.default_rng(seed)
            self.grid = rng.choice(
                [0, 1],
                size=(rows, cols),
                p=[1.0 - density, density],
            ).astype(np.uint8)

    # ------------------------------------------------------------------
    # Método principal de evolución
    # ------------------------------------------------------------------
    def step(self) -> np.ndarray:
        """
        Avanza una generación aplicando las reglas de Conway.

        Implementación vectorizada con scipy.signal.convolve2d y
        condiciones de frontera periódicas ('wrap') para contar
        vecinos en una sola operación matricial O(n).

        Returns
        -------
        np.ndarray
            El nuevo estado de la grilla.
        """
        # Conteo de vecinos vivos mediante convolución (borde toroidal)
        neighbors: np.ndarray = convolve2d(
            self.grid, _KERNEL, mode="same", boundary="wrap"
        )

        alive = self.grid.astype(bool)
        new_grid = np.zeros((self.rows, self.cols), dtype=np.uint8)

        # Regla 3 — Supervivencia: viva con 2 ó 3 vecinos
        new_grid[alive & ((neighbors == 2) | (neighbors == 3))] = 1
        # Regla 4 — Reproducción: muerta con exactamente 3 vecinos
        new_grid[~alive & (neighbors == 3)] = 1

        self.grid = new_grid
        self.generation += 1
        return self.grid

    # ------------------------------------------------------------------
    # Ejecución de múltiples pasos
    # ------------------------------------------------------------------
    def run(
        self,
        steps: int,
        record_history: bool = False,
    ) -> Optional[List[np.ndarray]]:
        """
        Ejecuta `steps` generaciones del Juego de la Vida.

        Parámetros
        ----------
        steps : int
            Número de iteraciones a ejecutar (>= 0).
        record_history : bool
            Si True, retorna la lista completa de estados incluyendo
            el estado inicial. Advertencia: consume O(steps × n) memoria.

        Returns
        -------
        list[np.ndarray] o None
            Historial de estados si record_history=True, de lo contrario None.
        """
        if steps < 0:
            raise ValueError("El número de pasos debe ser >= 0.")

        history: Optional[List[np.ndarray]] = None
        if record_history:
            history = [self.grid.copy()]

        for _ in range(steps):
            self.step()
            if record_history:
                history.append(self.grid.copy())  # type: ignore[union-attr]

        return history

    # ------------------------------------------------------------------
    # Consulta de estado
    # ------------------------------------------------------------------
    def get_state(self) -> np.ndarray:
        """
        Devuelve una copia inmutable del estado actual de la grilla.

        Returns
        -------
        np.ndarray uint8 (rows × cols)
            Copia del estado actual (0 = celda muerta, 1 = celda viva).
        """
        return self.grid.copy()

    # ------------------------------------------------------------------
    # Métodos auxiliares
    # ------------------------------------------------------------------
    def reset(
        self,
        initial_state: Optional[Union[np.ndarray, List]] = None,
        density: float = 0.3,
        seed: Optional[int] = None,
    ) -> None:
        """Restablece el juego preservando las dimensiones de la grilla."""
        self.__init__(
            self.rows,
            self.cols,
            initial_state=initial_state,
            density=density,
            seed=seed,
        )

    def count_alive(self) -> int:
        """Retorna el número de celdas vivas en la generación actual."""
        return int(self.grid.sum())

    def population_density(self) -> float:
        """Fracción de celdas vivas respecto al total de celdas."""
        return float(self.grid.mean())

    def memory_bytes(self) -> int:
        """Bytes de memoria ocupados por la grilla actual."""
        return self.grid.nbytes

    def is_stable(self, prev_state: np.ndarray) -> bool:
        """True si la grilla no cambió respecto al estado `prev_state`."""
        return bool(np.array_equal(self.grid, prev_state))

    # ------------------------------------------------------------------
    # Representación textual
    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"GameOfLife(rows={self.rows}, cols={self.cols}, "
            f"generation={self.generation}, "
            f"alive={self.count_alive()}, "
            f"memory={self.memory_bytes()} B)"
        )

    def __str__(self) -> str:
        """Representación ASCII (solo para grillas <= 40x40)."""
        if self.rows > 40 or self.cols > 40:
            return repr(self)
        rows_str = [
            "".join("■" if c else "·" for c in row)
            for row in self.grid
        ]
        header = f"Generacion {self.generation} | Vivas: {self.count_alive()}"
        return header + "\n" + "\n".join(rows_str)


# ---------------------------------------------------------------------------
# Función de benchmarking
# ---------------------------------------------------------------------------
def benchmark_step(
    rows: int,
    cols: int,
    steps: int = 10,
    repetitions: int = 5,
    seed: int = 42,
) -> float:
    """
    Mide el tiempo promedio por paso (step) para una grilla rows × cols.

    Parámetros
    ----------
    rows, cols   : int   — dimensiones de la grilla
    steps        : int   — iteraciones por repetición
    repetitions  : int   — experimentos independientes (se usa la mediana)
    seed         : int   — semilla base

    Returns
    -------
    float
        Tiempo mediano por paso en segundos.
    """
    times: List[float] = []
    for rep in range(repetitions):
        game = GameOfLife(rows, cols, seed=seed + rep)
        t0 = time.perf_counter()
        game.run(steps)
        t1 = time.perf_counter()
        times.append((t1 - t0) / steps)
    return float(np.median(times))


# ---------------------------------------------------------------------------
# Bloque de prueba rápida
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 50)
    print("Prueba rapida de GameOfLife")
    print("=" * 50)

    # Estado aleatorio
    g = GameOfLife(10, 10, seed=0)
    print("\nEstado inicial (aleatorio, seed=0):")
    print(g)

    g.run(5)
    print(f"\nDespues de 5 pasos:")
    print(g)

    # Estado manual — Blinker (oscilador de periodo 2)
    blinker = np.zeros((7, 7), dtype=np.uint8)
    blinker[3, 2:5] = 1
    g2 = GameOfLife(7, 7, initial_state=blinker)
    print("\nBlinker — generacion 0 (horizontal):")
    print(g2)
    g2.step()
    print("\nBlinker — generacion 1 (vertical):")
    print(g2)
    g2.step()
    print("\nBlinker — generacion 2 (vuelve a horizontal):")
    print(g2)

    print(f"\nInformacion del objeto: {repr(g)}")
    print(f"Memoria de grilla 1024x1024: "
          f"{GameOfLife(1024, 1024).memory_bytes() / 1024:.1f} KB")
