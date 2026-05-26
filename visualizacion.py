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

Módulo de visualización y animación del Juego de la Vida.

Funciones principales:
    - animar_patron()        : crea y guarda una animación GIF de un patrón
    - captura_evolucion()    : guarda una secuencia de capturas PNG lado a lado
    - mostrar_en_vivo()      : muestra la animación en una ventana interactiva
    - galeria_patrones()     : crea una galería PNG comparando múltiples patrones
    - grafica_poblacion()    : grafica la densidad de población a lo largo del tiempo
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap
from typing import List, Optional, Tuple

# Usar backend no-interactivo por defecto para guardar archivos sin ventana
matplotlib.use("Agg")

from game_of_life import GameOfLife
from patrones import PATTERNS, obtener_patron


# ---------------------------------------------------------------------------
# Configuración visual global
# ---------------------------------------------------------------------------

# Paleta de colores: negro = muerta, verde oscuro = viva
_CMAP_VIDA = ListedColormap(["#1a1a2e", "#00b894"])  # oscuro / verde esmeralda
_CMAP_BLANCO = ListedColormap(["#FFFFFF", "#2d3436"])  # blanco / gris oscuro

STYLE_CONFIG = {
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": "#636e72",
    "text.color": "#dfe6e9",
    "font.family": "monospace",
}


# ---------------------------------------------------------------------------
# Función de dibujo de grilla
# ---------------------------------------------------------------------------

def _dibujar_grilla(
    ax: plt.Axes,
    estado: np.ndarray,
    titulo: str = "",
    cmap: Optional[ListedColormap] = None,
    mostrar_grid: bool = True,
) -> None:
    """Dibuja el estado de la grilla en el eje `ax`."""
    cmap = cmap or _CMAP_VIDA
    rows, cols = estado.shape

    ax.imshow(
        estado,
        cmap=cmap,
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )
    ax.set_title(titulo, fontsize=9, pad=4, color="#dfe6e9")
    ax.set_xticks([])
    ax.set_yticks([])

    # Líneas de grilla sutiles (solo para grillas pequeñas)
    if mostrar_grid and max(rows, cols) <= 64:
        ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
        ax.grid(which="minor", color="#2d3436", linewidth=0.3)
        ax.tick_params(which="minor", length=0)


# ---------------------------------------------------------------------------
# Animación GIF
# ---------------------------------------------------------------------------

def animar_patron(
    nombre_patron: str,
    rows: int = 40,
    cols: int = 40,
    pasos: int = 60,
    intervalo_ms: int = 120,
    carpeta_salida: str = "animaciones",
    fps_gif: int = 8,
) -> str:
    """
    Genera y guarda una animación GIF de la evolución de un patrón clásico.

    Parámetros
    ----------
    nombre_patron  : str  — nombre del patrón (ver patrones.PATTERNS)
    rows, cols     : int  — tamaño de la grilla
    pasos          : int  — número de generaciones a animar
    intervalo_ms   : int  — milisegundos entre cuadros
    carpeta_salida : str  — directorio donde guardar el GIF
    fps_gif        : int  — cuadros por segundo del GIF

    Returns
    -------
    str  — ruta del archivo GIF generado
    """
    os.makedirs(carpeta_salida, exist_ok=True)
    estado_inicial = obtener_patron(nombre_patron, rows, cols)
    game = GameOfLife(rows, cols, initial_state=estado_inicial)

    with plt.style.context(STYLE_CONFIG):
        fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
        fig.patch.set_facecolor("#1a1a2e")

        im = ax.imshow(
            game.get_state(),
            cmap=_CMAP_VIDA,
            interpolation="nearest",
            vmin=0, vmax=1,
        )

        # Grilla visual para tamaños pequeños
        if max(rows, cols) <= 64:
            ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
            ax.grid(which="minor", color="#2d3436", linewidth=0.25)
            ax.tick_params(which="minor", length=0)

        ax.set_xticks([])
        ax.set_yticks([])

        _, desc, tipo = PATTERNS[nombre_patron]
        titulo_base = f"{nombre_patron.upper()} — {desc} ({tipo})"
        info_text = ax.text(
            0.02, 0.98, "",
            transform=ax.transAxes,
            fontsize=8, color="#00b894",
            va="top", ha="left",
            fontfamily="monospace",
        )
        ax.set_title(titulo_base, fontsize=10, color="#dfe6e9", pad=6)
        fig.tight_layout(pad=0.5)

        def update(frame: int):
            if frame > 0:
                game.step()
            estado = game.get_state()
            im.set_data(estado)
            vivas = estado.sum()
            densidad = estado.mean() * 100
            info_text.set_text(
                f"Gen: {game.generation:3d} | "
                f"Vivas: {vivas:5d} | "
                f"Densidad: {densidad:.1f}%"
            )
            return [im, info_text]

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=pasos,
            interval=intervalo_ms,
            blit=True,
        )

        ruta = os.path.join(carpeta_salida, f"{nombre_patron}.gif")
        ani.save(ruta, writer="pillow", fps=fps_gif)
        plt.close(fig)

    print(f"  [OK] Animacion guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Captura de evolución (secuencia de fotogramas)
# ---------------------------------------------------------------------------

def captura_evolucion(
    nombre_patron: str,
    rows: int = 20,
    cols: int = 20,
    generaciones: List[int] = None,
    carpeta_salida: str = "animaciones",
) -> str:
    """
    Guarda una imagen PNG con el estado de la grilla en generaciones clave,
    presentados en fila para mostrar la evolución del patrón.

    Parámetros
    ----------
    nombre_patron  : str        — nombre del patrón
    rows, cols     : int        — dimensiones de la grilla
    generaciones   : list[int]  — generaciones a capturar
    carpeta_salida : str        — directorio de salida

    Returns
    -------
    str  — ruta del PNG generado
    """
    if generaciones is None:
        generaciones = [0, 1, 2, 3, 4, 5, 10, 20]

    os.makedirs(carpeta_salida, exist_ok=True)
    estado_inicial = obtener_patron(nombre_patron, rows, cols)
    game = GameOfLife(rows, cols, initial_state=estado_inicial)

    # Recolectar estados en las generaciones indicadas
    estados: List[Tuple[int, np.ndarray]] = []
    gen_max = max(generaciones)
    capturas_set = set(generaciones)
    gen_actual = 0

    if 0 in capturas_set:
        estados.append((0, game.get_state()))

    while gen_actual < gen_max:
        game.step()
        gen_actual = game.generation
        if gen_actual in capturas_set:
            estados.append((gen_actual, game.get_state()))

    n = len(estados)
    with plt.style.context(STYLE_CONFIG):
        fig, axes = plt.subplots(
            1, n,
            figsize=(2.5 * n, 3.2),
            facecolor="#1a1a2e",
        )
        if n == 1:
            axes = [axes]

        _, desc, tipo = PATTERNS[nombre_patron]
        fig.suptitle(
            f"{nombre_patron.upper()} — {desc}\n"
            f"Grilla {rows}×{cols} | Tipo: {tipo}",
            fontsize=10, color="#dfe6e9", y=1.01,
        )

        for ax, (gen, estado) in zip(axes, estados):
            _dibujar_grilla(
                ax, estado,
                titulo=f"Gen {gen}\nVivas: {estado.sum()}",
                mostrar_grid=(max(rows, cols) <= 32),
            )

        plt.tight_layout(pad=0.8)
        ruta = os.path.join(carpeta_salida, f"{nombre_patron}_evolucion.png")
        plt.savefig(ruta, dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  [OK] Captura guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Galería de patrones
# ---------------------------------------------------------------------------

def galeria_patrones(
    carpeta_salida: str = "animaciones",
    rows: int = 24,
    cols: int = 24,
    generaciones_mostrar: int = 5,
) -> str:
    """
    Crea una galería PNG que muestra el estado inicial y final de todos
    los patrones clásicos, organizados por categoría.

    Returns
    -------
    str  — ruta del PNG generado
    """
    os.makedirs(carpeta_salida, exist_ok=True)

    categorias = {
        "estatico":  ["block", "beehive", "loaf"],
        "oscilador": ["blinker", "toad", "beacon", "pulsar"],
        "nave":      ["glider", "lwss"],
    }

    total = sum(len(v) for v in categorias.values())
    filas_plot = len(categorias)
    max_cols_plot = max(len(v) for v in categorias.values())

    with plt.style.context(STYLE_CONFIG):
        fig = plt.figure(figsize=(max_cols_plot * 3, filas_plot * 3.5),
                         facecolor="#1a1a2e")
        fig.suptitle(
            "Galería de Patrones Clásicos — Juego de la Vida de Conway\n"
            f"Estado inicial vs. generación {generaciones_mostrar}",
            fontsize=13, color="#dfe6e9", y=1.01,
        )

        gs = gridspec.GridSpec(
            filas_plot, max_cols_plot * 2,
            figure=fig,
            hspace=0.55, wspace=0.12,
        )

        colores_cat = {
            "estatico":  "#fdcb6e",
            "oscilador": "#00b894",
            "nave":      "#74b9ff",
        }

        row_idx = 0
        for categoria, nombres in categorias.items():
            for col_idx, nombre in enumerate(nombres):
                g_rows = max(rows, 15)
                g_cols = max(cols, 15)
                if nombre == "pulsar":
                    g_rows = g_cols = 20
                if nombre == "lwss":
                    g_cols = 30

                estado_inicial = obtener_patron(nombre, g_rows, g_cols)
                game = GameOfLife(g_rows, g_cols, initial_state=estado_inicial)
                est0 = game.get_state()
                game.run(generaciones_mostrar)
                estN = game.get_state()

                # Columna 0: estado inicial
                ax0 = fig.add_subplot(gs[row_idx, col_idx * 2])
                _dibujar_grilla(ax0, est0,
                                titulo=f"{nombre}\nGen 0",
                                mostrar_grid=False)
                ax0.set_title(
                    f"{nombre}\nGen 0",
                    fontsize=8, color=colores_cat[categoria], pad=3,
                )

                # Columna 1: estado en generacion N
                ax1 = fig.add_subplot(gs[row_idx, col_idx * 2 + 1])
                _dibujar_grilla(ax1, estN,
                                titulo=f"Gen {generaciones_mostrar}",
                                mostrar_grid=False)
                ax1.set_title(
                    f"Gen {generaciones_mostrar}",
                    fontsize=8, color="#b2bec3", pad=3,
                )

            # Etiqueta de categoría
            ax_cat = fig.add_subplot(gs[row_idx, :])
            ax_cat.set_visible(False)
            fig.text(
                0.01, 1 - (row_idx / filas_plot) - 0.02,
                f"▶  {categoria.upper()}",
                fontsize=9, color=colores_cat[categoria],
                transform=fig.transFigure, va="top",
            )
            row_idx += 1

        ruta = os.path.join(carpeta_salida, "galeria_patrones.png")
        plt.savefig(ruta, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  [OK] Galeria guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Gráfica de evolución de población
# ---------------------------------------------------------------------------

def grafica_poblacion(
    patrones_nombres: List[str] = None,
    rows: int = 30,
    cols: int = 30,
    pasos: int = 100,
    carpeta_salida: str = "animaciones",
) -> str:
    """
    Grafica la densidad de población a lo largo de las generaciones
    para varios patrones simultáneamente.

    Returns
    -------
    str  — ruta del PNG generado
    """
    if patrones_nombres is None:
        patrones_nombres = ["blinker", "glider", "pulsar", "toad"]

    os.makedirs(carpeta_salida, exist_ok=True)
    colores = ["#00b894", "#74b9ff", "#fd79a8", "#fdcb6e", "#a29bfe"]

    with plt.style.context(STYLE_CONFIG):
        fig, ax = plt.subplots(figsize=(10, 5), facecolor="#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        for i, nombre in enumerate(patrones_nombres):
            g_rows, g_cols = max(rows, 20), max(cols, 20)
            estado_ini = obtener_patron(nombre, g_rows, g_cols)
            game = GameOfLife(g_rows, g_cols, initial_state=estado_ini)

            densidades = [game.population_density() * 100]
            for _ in range(pasos):
                game.step()
                densidades.append(game.population_density() * 100)

            color = colores[i % len(colores)]
            ax.plot(
                densidades,
                label=nombre,
                color=color,
                linewidth=1.8,
                alpha=0.9,
            )

        ax.set_xlabel("Generación", color="#b2bec3", fontsize=11)
        ax.set_ylabel("Densidad de población (%)", color="#b2bec3", fontsize=11)
        ax.set_title(
            "Evolución de la Densidad de Población\nJuego de la Vida de Conway",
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

        plt.tight_layout()
        ruta = os.path.join(carpeta_salida, "evolucion_poblacion.png")
        plt.savefig(ruta, dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  [OK] Grafica de poblacion guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Generación de todas las animaciones y capturas
# ---------------------------------------------------------------------------

def generar_todas(carpeta_animaciones: str = "animaciones") -> None:
    """
    Genera todas las animaciones GIF, capturas PNG y la galería completa.
    Esta función es invocada por main.py en modo completo.
    """
    print("\n[Visualizacion] Generando animaciones y capturas...")

    patrones_gif = [
        ("blinker",   30,  30,  20),
        ("glider",    40,  40,  60),
        ("toad",      20,  20,  20),
        ("beacon",    20,  20,  20),
        ("pulsar",    30,  30,  30),
        ("lwss",      30,  60,  60),
        ("gosper_glider_gun", 50, 70, 150),
    ]

    for nombre, r, c, pasos in patrones_gif:
        try:
            animar_patron(nombre, rows=r, cols=c, pasos=pasos,
                          carpeta_salida=carpeta_animaciones)
        except Exception as e:
            print(f"  [!] Error en animacion {nombre}: {e}")

    # Capturas de evolución para patrones clave
    capturas = [
        ("glider",   20, 20, [0, 1, 2, 3, 4]),
        ("blinker",  12, 12, [0, 1, 2, 3, 4]),
        ("pulsar",   20, 20, [0, 1, 2, 3]),
    ]
    for nombre, r, c, gens in capturas:
        try:
            captura_evolucion(nombre, rows=r, cols=c,
                              generaciones=gens,
                              carpeta_salida=carpeta_animaciones)
        except Exception as e:
            print(f"  [!] Error en captura {nombre}: {e}")

    # Galería general
    try:
        galeria_patrones(carpeta_salida=carpeta_animaciones)
    except Exception as e:
        print(f"  [!] Error en galeria: {e}")

    # Gráfica de población
    try:
        grafica_poblacion(carpeta_salida=carpeta_animaciones)
    except Exception as e:
        print(f"  [!] Error en grafica de poblacion: {e}")

    print("[Visualizacion] Completado.\n")


# ---------------------------------------------------------------------------
# Bloque de prueba rápida
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generando visualizaciones de ejemplo...")
    generar_todas()
    print("Listo. Revisa la carpeta 'animaciones/'.")
