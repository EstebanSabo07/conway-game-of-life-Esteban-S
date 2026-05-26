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

Módulo de medición empírica de rendimiento y complejidad.

Metodología:
    - Se varía el tamaño de la grilla: 32, 64, 128, 256, 512, 1024.
    - Para cada tamaño se mide el tiempo mediano de un paso (step)
      tomando la mediana de `REPETICIONES` experimentos independientes.
    - Los resultados se comparan con curvas teóricas O(n), O(n log n),
      O(n^2) ajustadas al punto de referencia 32×32.
    - Se generan dos gráficas: escala lineal y escala log-log.

Nota sobre la complejidad teórica:
    La implementación usa convolución 2-D con scipy (FFT-based para
    grillas grandes), lo que da O(n log n) por paso en el caso general.
    La variante directa (sin FFT) sería O(n) al ser el kernel de tamaño
    fijo (3×3). En la práctica observaremos un comportamiento cercano
    a O(n) para los tamaños evaluados.
"""

import os
import time
import sys
import tracemalloc
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

matplotlib.use("Agg")

from game_of_life import GameOfLife, benchmark_step


# ---------------------------------------------------------------------------
# Parámetros del experimento
# ---------------------------------------------------------------------------

TAMANOS = [32, 64, 128, 256, 512, 1024]    # Lado de la grilla cuadrada
PASOS_POR_TEST = 10                         # Pasos por repetición
REPETICIONES = 5                            # Experimentos independientes
SEED_BASE = 42                              # Semilla base para reproducibilidad

STYLE = {
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#636e72",
    "text.color":       "#dfe6e9",
    "font.family":      "monospace",
    "xtick.color":      "#b2bec3",
    "ytick.color":      "#b2bec3",
    "grid.color":       "#2d3436",
}


# ---------------------------------------------------------------------------
# Benchmark principal
# ---------------------------------------------------------------------------

def ejecutar_benchmark(
    tamanos: List[int] = TAMANOS,
    pasos: int = PASOS_POR_TEST,
    repeticiones: int = REPETICIONES,
    seed: int = SEED_BASE,
    verbose: bool = True,
) -> Dict[int, float]:
    """
    Mide el tiempo mediano por paso para cada tamaño de grilla.

    Parámetros
    ----------
    tamanos     : list[int]  — lados de las grillas cuadradas
    pasos       : int        — pasos por experimento
    repeticiones: int        — repeticiones para calcular la mediana
    seed        : int        — semilla base
    verbose     : bool       — imprimir progreso en consola

    Returns
    -------
    dict {tamaño: tiempo_mediano_en_segundos}
    """
    if verbose:
        print("\n" + "=" * 60)
        print("  Benchmark de Rendimiento — Juego de la Vida de Conway")
        print("=" * 60)
        print(f"  {'Tamano':>8}  {'Celdas':>10}  {'t/paso (ms)':>12}  {'MB/grilla':>10}")
        print("  " + "-" * 48)

    resultados: Dict[int, float] = {}

    for n in tamanos:
        t_median = benchmark_step(
            n, n,
            steps=pasos,
            repetitions=repeticiones,
            seed=seed,
        )
        resultados[n] = t_median

        if verbose:
            celdas = n * n
            mb = (celdas * 1) / (1024 ** 2)   # uint8 = 1 byte por celda
            print(f"  {n:>4}x{n:<4}  {celdas:>10,}  "
                  f"{t_median * 1000:>11.3f}  {mb:>9.2f}")

    if verbose:
        print("  " + "-" * 48)
        print("  Benchmark completado.\n")

    return resultados


# ---------------------------------------------------------------------------
# Medición de memoria
# ---------------------------------------------------------------------------

def medir_memoria(
    tamanos: List[int] = TAMANOS,
) -> Dict[int, float]:
    """
    Mide el uso de memoria pico (en MB) al ejecutar un paso para cada
    tamaño de grilla, usando tracemalloc.

    Returns
    -------
    dict {tamaño: memoria_pico_en_MB}
    """
    memoria: Dict[int, float] = {}
    for n in tamanos:
        tracemalloc.start()
        game = GameOfLife(n, n, seed=0)
        game.run(5)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        memoria[n] = peak / (1024 ** 2)   # bytes → MB
    return memoria


# ---------------------------------------------------------------------------
# Curvas teóricas de referencia
# ---------------------------------------------------------------------------

def curvas_teoricas(
    x: np.ndarray,
    t_ref: float,
    n_ref: int,
) -> Dict[str, np.ndarray]:
    """
    Genera curvas teóricas O(n), O(n log n) y O(n²) normalizadas al punto
    de referencia (n_ref, t_ref).

    Parámetros
    ----------
    x     : np.ndarray  — valores de n (número de celdas)
    t_ref : float       — tiempo medido en n_ref
    n_ref : int         — número de celdas del punto de referencia

    Returns
    -------
    dict con curvas normalizadas para cada clase de complejidad
    """
    k_lin     = t_ref / n_ref
    k_nlogn   = t_ref / (n_ref * np.log(n_ref))
    k_n2      = t_ref / (n_ref ** 2)

    return {
        r"$O(n)$":         k_lin   * x,
        r"$O(n \log n)$":  k_nlogn * x * np.log(x),
        r"$O(n^2)$":       k_n2    * x ** 2,
    }


# ---------------------------------------------------------------------------
# Gráfica 1: Tiempo vs Tamaño (escala lineal)
# ---------------------------------------------------------------------------

def grafica_lineal(
    resultados: Dict[int, float],
    carpeta_salida: str = "graficas",
) -> str:
    """
    Genera la gráfica de tiempo de ejecución vs número de celdas
    en escala lineal-lineal con curvas teóricas superpuestas.

    Returns
    -------
    str  — ruta del PNG generado
    """
    os.makedirs(carpeta_salida, exist_ok=True)

    tamanos  = sorted(resultados.keys())
    celdas   = np.array([n * n for n in tamanos], dtype=float)
    tiempos  = np.array([resultados[n] * 1000 for n in tamanos])  # ms

    x_continuo = np.linspace(celdas[0], celdas[-1], 400)
    # Normalizar en el punto más pequeño
    t_ref = tiempos[0] / 1000  # segundos
    n_ref = int(celdas[0])
    curvas = curvas_teoricas(x_continuo, t_ref, n_ref)

    colores_curvas = {
        r"$O(n)$":         "#00b894",
        r"$O(n \log n)$":  "#fdcb6e",
        r"$O(n^2)$":       "#d63031",
    }

    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        # Curvas teóricas
        for label, y in curvas.items():
            ax.plot(
                x_continuo / 1e6, y * 1000,
                "--", linewidth=1.5,
                color=colores_curvas[label],
                label=f"Teórica {label}",
                alpha=0.7,
            )

        # Mediciones reales
        ax.plot(
            celdas / 1e6, tiempos,
            "o-", color="#74b9ff", linewidth=2.5,
            markersize=8, markerfacecolor="#ffffff",
            markeredgewidth=2, markeredgecolor="#74b9ff",
            label="Medición empírica (mediana)",
            zorder=5,
        )

        # Anotaciones
        for n_lado, cx, t in zip(tamanos, celdas, tiempos):
            ax.annotate(
                f"{n_lado}×{n_lado}",
                xy=(cx / 1e6, t),
                xytext=(4, 6), textcoords="offset points",
                fontsize=7.5, color="#dfe6e9",
            )

        ax.set_xlabel("Número de celdas (millones)", color="#b2bec3", fontsize=11)
        ax.set_ylabel("Tiempo por paso (ms)", color="#b2bec3", fontsize=11)
        ax.set_title(
            "Rendimiento Empírico vs Complejidad Teórica\n"
            "Juego de la Vida de Conway — Escala Lineal",
            color="#dfe6e9", fontsize=12, pad=10,
        )
        ax.legend(
            fontsize=9, framealpha=0.2,
            facecolor="#2d3436", edgecolor="#636e72",
            labelcolor="#dfe6e9",
        )
        ax.tick_params(colors="#b2bec3")
        ax.spines[:].set_color("#636e72")
        ax.grid(True, alpha=0.15, color="#636e72")
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f M"))

        plt.tight_layout()
        ruta = os.path.join(carpeta_salida, "tiempo_vs_tamano_lineal.png")
        plt.savefig(ruta, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  [OK] Grafica lineal guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Gráfica 2: Tiempo vs Tamaño (escala log-log)
# ---------------------------------------------------------------------------

def grafica_loglog(
    resultados: Dict[int, float],
    carpeta_salida: str = "graficas",
) -> str:
    """
    Genera la gráfica log-log de tiempo por paso vs número de celdas.
    En esta escala, una complejidad O(n^k) aparece como una recta de
    pendiente k, lo que permite identificar visualmente la clase de
    complejidad del algoritmo.

    Returns
    -------
    str  — ruta del PNG generado
    """
    os.makedirs(carpeta_salida, exist_ok=True)

    tamanos  = sorted(resultados.keys())
    celdas   = np.array([n * n for n in tamanos], dtype=float)
    tiempos  = np.array([resultados[n] * 1000 for n in tamanos])  # ms

    x_continuo = np.geomspace(celdas[0], celdas[-1], 300)
    t_ref = tiempos[0] / 1000
    n_ref = int(celdas[0])
    curvas = curvas_teoricas(x_continuo, t_ref, n_ref)

    colores_curvas = {
        r"$O(n)$":         "#00b894",
        r"$O(n \log n)$":  "#fdcb6e",
        r"$O(n^2)$":       "#d63031",
    }

    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        # Curvas teóricas
        for label, y in curvas.items():
            ax.loglog(
                x_continuo, y * 1000,
                "--", linewidth=1.5,
                color=colores_curvas[label],
                label=f"Teórica {label}",
                alpha=0.7,
            )

        # Mediciones reales
        ax.loglog(
            celdas, tiempos,
            "o-", color="#74b9ff", linewidth=2.5,
            markersize=8, markerfacecolor="#ffffff",
            markeredgewidth=2, markeredgecolor="#74b9ff",
            label="Medición empírica (mediana)",
            zorder=5,
        )

        # Anotaciones de pendiente empírica entre primero y último punto
        pend = np.polyfit(np.log(celdas), np.log(tiempos / 1000), 1)[0]
        ax.text(
            0.04, 0.92,
            f"Pendiente empírica ≈ {pend:.2f}",
            transform=ax.transAxes,
            fontsize=9, color="#fd79a8",
            bbox=dict(facecolor="#2d3436", alpha=0.5, edgecolor="#636e72"),
        )

        # Etiquetas de tamaño
        for n_lado, cx, t in zip(tamanos, celdas, tiempos):
            ax.annotate(
                f"{n_lado}²",
                xy=(cx, t),
                xytext=(5, 5), textcoords="offset points",
                fontsize=7.5, color="#dfe6e9",
            )

        ax.set_xlabel("Número de celdas n (escala log)", color="#b2bec3", fontsize=11)
        ax.set_ylabel("Tiempo por paso (ms, escala log)", color="#b2bec3", fontsize=11)
        ax.set_title(
            "Complejidad Empírica — Visualización Log-Log\n"
            "Juego de la Vida de Conway",
            color="#dfe6e9", fontsize=12, pad=10,
        )
        ax.legend(
            fontsize=9, framealpha=0.2,
            facecolor="#2d3436", edgecolor="#636e72",
            labelcolor="#dfe6e9",
        )
        ax.tick_params(colors="#b2bec3")
        ax.spines[:].set_color("#636e72")
        ax.grid(True, which="both", alpha=0.12, color="#636e72")

        plt.tight_layout()
        ruta = os.path.join(carpeta_salida, "tiempo_vs_tamano_loglog.png")
        plt.savefig(ruta, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  [OK] Grafica log-log guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Gráfica 3: Uso de memoria vs tamaño
# ---------------------------------------------------------------------------

def grafica_memoria(
    memoria: Dict[int, float],
    carpeta_salida: str = "graficas",
) -> str:
    """
    Grafica el uso de memoria pico (MB) en función del número de celdas.
    Compara con la memoria teórica de la grilla (1 byte/celda con uint8).

    Returns
    -------
    str  — ruta del PNG generado
    """
    os.makedirs(carpeta_salida, exist_ok=True)

    tamanos  = sorted(memoria.keys())
    celdas   = np.array([n * n for n in tamanos], dtype=float)
    mem_pico = np.array([memoria[n] for n in tamanos])
    mem_teo  = celdas / (1024 ** 2)   # 1 byte por celda → MB

    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 5), facecolor="#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        ax.plot(
            celdas / 1e6, mem_teo,
            "--", color="#00b894", linewidth=1.8,
            label="Teórica: 1 byte/celda (uint8)",
        )
        ax.plot(
            celdas / 1e6, mem_pico,
            "s-", color="#fd79a8", linewidth=2.2,
            markersize=7, markerfacecolor="#ffffff",
            markeredgewidth=2, markeredgecolor="#fd79a8",
            label="Medición pico (tracemalloc)",
        )

        for n_lado, cx, m in zip(tamanos, celdas, mem_pico):
            ax.annotate(
                f"{n_lado}²\n{m:.1f} MB",
                xy=(cx / 1e6, m),
                xytext=(5, 5), textcoords="offset points",
                fontsize=7, color="#dfe6e9",
            )

        ax.set_xlabel("Número de celdas (millones)", color="#b2bec3", fontsize=11)
        ax.set_ylabel("Memoria pico (MB)", color="#b2bec3", fontsize=11)
        ax.set_title(
            "Uso de Memoria vs Tamaño de Grilla\n"
            "Juego de la Vida de Conway",
            color="#dfe6e9", fontsize=12, pad=10,
        )
        ax.legend(
            fontsize=9, framealpha=0.2,
            facecolor="#2d3436", edgecolor="#636e72",
            labelcolor="#dfe6e9",
        )
        ax.tick_params(colors="#b2bec3")
        ax.spines[:].set_color("#636e72")
        ax.grid(True, alpha=0.15, color="#636e72")
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f M"))

        plt.tight_layout()
        ruta = os.path.join(carpeta_salida, "memoria_vs_tamano.png")
        plt.savefig(ruta, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  [OK] Grafica de memoria guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Pipeline completo de rendimiento
# ---------------------------------------------------------------------------

def ejecutar_todo(carpeta_graficas: str = "graficas") -> Dict[int, float]:
    """
    Ejecuta el benchmark completo, mide memoria y genera todas las gráficas.
    Retorna el diccionario de resultados de rendimiento.
    """
    print("\n[Rendimiento] Iniciando benchmark completo...")

    resultados = ejecutar_benchmark(verbose=True)

    print("[Rendimiento] Midiendo uso de memoria...")
    memoria = medir_memoria()

    print("[Rendimiento] Generando graficas...")
    grafica_lineal(resultados, carpeta_graficas)
    grafica_loglog(resultados, carpeta_graficas)
    grafica_memoria(memoria, carpeta_graficas)

    # Resumen en texto
    print("\n  Resumen de resultados:")
    print(f"  {'Tamano':<12} {'t/paso (ms)':<14} {'Memoria pico (MB)'}")
    print("  " + "-" * 44)
    for n in sorted(resultados.keys()):
        print(f"  {n}x{n:<8} "
              f"{resultados[n]*1000:<14.3f} "
              f"{memoria[n]:.2f}")

    print("\n[Rendimiento] Completado.\n")
    return resultados


# ---------------------------------------------------------------------------
# Bloque de prueba rápida
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ejecutar_todo()
