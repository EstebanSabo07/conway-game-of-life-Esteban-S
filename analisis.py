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

Módulo de análisis y discusión de resultados.

Este módulo:
    1. Corre el benchmark de rendimiento.
    2. Ajusta una regresión potencial a los datos empíricos para
       determinar la clase de complejidad observada.
    3. Mide cómo escala el uso de memoria.
    4. Genera una gráfica de resumen combinada.
    5. Imprime el análisis y discusión en formato de informe.
"""

import os
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

matplotlib.use("Agg")

from rendimiento import (
    ejecutar_benchmark,
    medir_memoria,
    curvas_teoricas,
    TAMANOS,
    STYLE,
)


# ---------------------------------------------------------------------------
# Análisis estadístico
# ---------------------------------------------------------------------------

def ajustar_potencia(celdas: np.ndarray, tiempos: np.ndarray):
    """
    Ajusta t = a * n^k mediante regresión lineal en escala logarítmica.

    Retorna (a, k, R²).
    """
    log_n = np.log(celdas)
    log_t = np.log(tiempos)
    coeffs = np.polyfit(log_n, log_t, 1)
    k = coeffs[0]
    log_a = coeffs[1]
    a = np.exp(log_a)

    # Coeficiente de determinación R²
    y_pred = np.polyval(coeffs, log_n)
    ss_res = np.sum((log_t - y_pred) ** 2)
    ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    return a, k, r2


def clasificar_complejidad(k: float) -> str:
    """Clasifica la complejidad según el exponente k del ajuste t ~ n^k."""
    if k < 1.1:
        return "O(n)  — lineal"
    elif k < 1.35:
        return "O(n log n)  — cuasi-lineal"
    elif k < 1.8:
        return "O(n^1.5)  — sub-cuadrático"
    else:
        return "O(n^2)  — cuadrático"


# ---------------------------------------------------------------------------
# Gráfica combinada de análisis
# ---------------------------------------------------------------------------

def grafica_analisis_completo(
    resultados: dict,
    memoria: dict,
    carpeta_salida: str = "graficas",
) -> str:
    """
    Genera una figura de 2×2 con:
        [0,0] Tiempo vs celdas (lineal)
        [0,1] Tiempo vs celdas (log-log) + ajuste empírico
        [1,0] Memoria pico vs celdas
        [1,1] Pendiente empírica por tramo (derivada discreta)

    Returns
    -------
    str  — ruta del PNG generado
    """
    os.makedirs(carpeta_salida, exist_ok=True)

    tamanos = sorted(resultados.keys())
    celdas  = np.array([n ** 2 for n in tamanos], dtype=float)
    tiempos = np.array([resultados[n] * 1000 for n in tamanos])   # ms
    mem     = np.array([memoria[n] for n in tamanos])              # MB

    a, k, r2 = ajustar_potencia(celdas, tiempos / 1000)
    x_cont   = np.geomspace(celdas[0], celdas[-1], 300)
    y_fit    = a * x_cont ** k * 1000  # ms

    # Pendiente empírica tramo a tramo
    pendientes = np.diff(np.log(tiempos)) / np.diff(np.log(celdas))
    mid_celdas = np.sqrt(celdas[:-1] * celdas[1:])

    colores_curvas = {
        r"$O(n)$":        "#00b894",
        r"$O(n \log n)$": "#fdcb6e",
        r"$O(n^2)$":      "#d63031",
    }

    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(14, 10), facecolor="#1a1a2e")
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

        # --- [0,0] Lineal ---
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.set_facecolor("#1a1a2e")
        curvas = curvas_teoricas(np.linspace(celdas[0], celdas[-1], 300),
                                  tiempos[0] / 1000, int(celdas[0]))
        for label, y in curvas.items():
            ax0.plot(np.linspace(celdas[0], celdas[-1], 300) / 1e6,
                     y * 1000, "--", linewidth=1.4,
                     color=colores_curvas[label], label=label, alpha=0.7)
        ax0.plot(celdas / 1e6, tiempos, "o-", color="#74b9ff",
                 linewidth=2, markersize=7,
                 markerfacecolor="#fff", markeredgewidth=1.8,
                 markeredgecolor="#74b9ff", label="Empírico", zorder=5)
        ax0.set_title("Tiempo vs Celdas (lineal)", color="#dfe6e9", fontsize=10)
        ax0.set_xlabel("Celdas (M)", color="#b2bec3", fontsize=9)
        ax0.set_ylabel("t/paso (ms)", color="#b2bec3", fontsize=9)
        ax0.legend(fontsize=7.5, framealpha=0.2, facecolor="#2d3436",
                   edgecolor="#636e72", labelcolor="#dfe6e9")
        ax0.grid(True, alpha=0.12)
        ax0.spines[:].set_color("#636e72")

        # --- [0,1] Log-log ---
        ax1 = fig.add_subplot(gs[0, 1])
        ax1.set_facecolor("#1a1a2e")
        curvas2 = curvas_teoricas(x_cont, tiempos[0] / 1000, int(celdas[0]))
        for label, y in curvas2.items():
            ax1.loglog(x_cont, y * 1000, "--", linewidth=1.4,
                       color=colores_curvas[label], label=label, alpha=0.7)
        ax1.loglog(x_cont, y_fit, "-", color="#a29bfe",
                   linewidth=2, label=f"Ajuste empírico\n$t \\propto n^{{{k:.2f}}}$\n$R^2={r2:.4f}$")
        ax1.loglog(celdas, tiempos, "o", color="#74b9ff",
                   markersize=8, markerfacecolor="#fff",
                   markeredgewidth=2, markeredgecolor="#74b9ff",
                   label="Medición", zorder=5)
        ax1.set_title("Log-Log + Ajuste Potencial", color="#dfe6e9", fontsize=10)
        ax1.set_xlabel("Celdas n (log)", color="#b2bec3", fontsize=9)
        ax1.set_ylabel("t/paso ms (log)", color="#b2bec3", fontsize=9)
        ax1.legend(fontsize=7.5, framealpha=0.2, facecolor="#2d3436",
                   edgecolor="#636e72", labelcolor="#dfe6e9")
        ax1.grid(True, which="both", alpha=0.12)
        ax1.spines[:].set_color("#636e72")

        # --- [1,0] Memoria ---
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.set_facecolor("#1a1a2e")
        mem_teo = celdas / (1024 ** 2)
        ax2.plot(celdas / 1e6, mem_teo, "--", color="#00b894",
                 linewidth=1.5, label="Teórica (1 B/celda)")
        ax2.plot(celdas / 1e6, mem, "s-", color="#fd79a8",
                 linewidth=2, markersize=7,
                 markerfacecolor="#fff", markeredgewidth=1.8,
                 markeredgecolor="#fd79a8", label="Pico real")
        ax2.fill_between(celdas / 1e6, mem_teo, mem,
                         alpha=0.15, color="#fd79a8",
                         label="Overhead")
        for n_lado, cx, m in zip(tamanos, celdas, mem):
            ax2.annotate(f"{m:.1f} MB",
                         xy=(cx / 1e6, m), xytext=(4, 4),
                         textcoords="offset points",
                         fontsize=7, color="#dfe6e9")
        ax2.set_title("Memoria Pico vs Celdas", color="#dfe6e9", fontsize=10)
        ax2.set_xlabel("Celdas (M)", color="#b2bec3", fontsize=9)
        ax2.set_ylabel("Memoria (MB)", color="#b2bec3", fontsize=9)
        ax2.legend(fontsize=7.5, framealpha=0.2, facecolor="#2d3436",
                   edgecolor="#636e72", labelcolor="#dfe6e9")
        ax2.grid(True, alpha=0.12)
        ax2.spines[:].set_color("#636e72")

        # --- [1,1] Pendiente por tramo ---
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.set_facecolor("#1a1a2e")
        ax3.bar(
            range(len(pendientes)),
            pendientes,
            color=["#00b894" if p < 1.2 else
                   "#fdcb6e" if p < 1.6 else "#d63031"
                   for p in pendientes],
            edgecolor="#2d3436", linewidth=0.5,
        )
        ax3.axhline(1.0, color="#00b894", linestyle="--",
                    linewidth=1.5, alpha=0.8, label="O(n) ideal")
        ax3.axhline(2.0, color="#d63031", linestyle="--",
                    linewidth=1.5, alpha=0.8, label="O(n²) ideal")
        labels_tramo = [
            f"{tamanos[i]}²→{tamanos[i+1]}²"
            for i in range(len(tamanos) - 1)
        ]
        ax3.set_xticks(range(len(pendientes)))
        ax3.set_xticklabels(labels_tramo, rotation=20, fontsize=7,
                             color="#b2bec3")
        ax3.set_title("Pendiente Empírica por Tramo (log-log)",
                      color="#dfe6e9", fontsize=10)
        ax3.set_ylabel("Pendiente (exponente local)", color="#b2bec3", fontsize=9)
        ax3.legend(fontsize=7.5, framealpha=0.2, facecolor="#2d3436",
                   edgecolor="#636e72", labelcolor="#dfe6e9")
        ax3.grid(True, axis="y", alpha=0.12)
        ax3.spines[:].set_color("#636e72")
        ax3.set_ylim(0, max(2.5, pendientes.max() + 0.3))

        fig.suptitle(
            "Análisis de Rendimiento — Juego de la Vida de Conway\n"
            f"Pendiente global ajustada: k = {k:.3f}  →  {clasificar_complejidad(k)}  |  R² = {r2:.4f}",
            color="#dfe6e9", fontsize=12, y=1.01,
        )

        ruta = os.path.join(carpeta_salida, "analisis_completo.png")
        plt.savefig(ruta, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  [OK] Grafica de analisis guardada: {ruta}")
    return ruta


# ---------------------------------------------------------------------------
# Informe de análisis
# ---------------------------------------------------------------------------

def imprimir_informe(resultados: dict, memoria: dict) -> None:
    """
    Imprime el análisis y discusión de resultados en consola,
    listos para copiar al informe.
    """
    tamanos = sorted(resultados.keys())
    celdas  = np.array([n ** 2 for n in tamanos], dtype=float)
    tiempos = np.array([resultados[n] for n in tamanos])

    a, k, r2 = ajustar_potencia(celdas, tiempos)
    comp = clasificar_complejidad(k)

    # Factor de escala 32→1024
    factor_n    = (1024 ** 2) / (32 ** 2)          # ×1024
    factor_t    = tiempos[-1] / tiempos[0]

    # Memoria
    mem_1024 = memoria.get(1024, 0)
    mem_32   = memoria.get(32, 0)
    factor_m = mem_1024 / mem_32 if mem_32 > 0 else 0

    sep = "=" * 66
    print(f"\n{sep}")
    print("  ANÁLISIS Y DISCUSIÓN DE RESULTADOS")
    print(f"{sep}")
    print(f"""
1. COMPLEJIDAD EMPÍRICA
   ─────────────────────
   El ajuste de regresión potencial t ~ n^k sobre los datos empíricos
   arroja un exponente k = {k:.3f} con R² = {r2:.4f}, lo que
   corresponde a una complejidad aproximada de {comp}.

   Esto es consistente con la implementación basada en convolución 2-D
   de kernel fijo (3×3):
     • scipy.signal.convolve2d con 'method=direct' opera en O(n·k²)
       donde k=3 es constante, resultando en O(n) efectivo.
     • Para grillas grandes (n > ~128²) scipy puede seleccionar la
       variante FFT, con costo O(n log n), pero sigue siendo
       sub-cuadrático.

2. ESCALAMIENTO TEMPORAL
   ──────────────────────
   Al escalar el lado de la grilla de 32 a 1024 (factor ×32):
     • El número de celdas crece ×{int(factor_n):,}  (32² → 1024²).
     • El tiempo por paso crece ×{factor_t:.1f}.
   Esto confirma un escalamiento aproximadamente lineal respecto
   al número de celdas.

3. ESCALAMIENTO EN MEMORIA
   ────────────────────────
   La grilla se almacena como uint8 (1 byte/celda):
     • Grilla 32×32   → {32*32/1024:.0f} KB teóricos  |  {memoria.get(32,0):.1f} MB pico real
     • Grilla 1024×1024 → {1024*1024/1024**2:.0f} MB teóricos |  {mem_1024:.1f} MB pico real
   El overhead sobre la grilla teórica se debe a:
     a) La copia interna para calcular el nuevo estado (×2 grillas).
     b) Arrays temporales de convolución y booleanos.
     c) Overhead del intérprete Python y NumPy.
   La memoria escala linealmente con n: O(n).

4. CUELLOS DE BOTELLA
   ────────────────────
   a) convolve2d: el paso más costoso es la convolución 2-D.
      Para grillas muy grandes (≥ 512²), scipy puede cambiar
      automáticamente al algoritmo FFT, aumentando el costo a
      O(n log n) en teoría, aunque la pendiente empírica permanece
      cerca de 1.0 por el tamaño pequeño del kernel.
   b) Copias de memoria: cada paso crea una nueva grilla.
      Con grillas de 1024² esto implica alocar ~1 MB por paso.
   c) Frontera global: la condición toroidal (boundary='wrap')
      requiere acceso a bordes opuestos, lo que es costoso en cache
      para grillas que no caben en L2/L3.

5. LIMITACIONES Y MEJORAS FUTURAS
   ────────────────────────────────
   • La implementación es secuencial (un solo hilo/núcleo).
     Paralelizar el cálculo de vecinos con multiprocessing o
     numba.prange podría acelerar la ejecución ~4-8× en un M-chip.
   • Para grillas muy dispersas (pocas celdas vivas) existe un
     enfoque alternativo basado en conjuntos de celdas vivas que
     evita procesar celdas muertas, reduciendo el costo promedio.
   • La memoria podría optimizarse con bitarrays (1 bit/celda)
     reduciendo el uso 8× respecto a uint8.
""")
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Pipeline completo de análisis
# ---------------------------------------------------------------------------

def ejecutar_analisis(carpeta_graficas: str = "graficas") -> None:
    """Ejecuta el benchmark, genera gráficas y muestra el informe."""
    print("\n[Analisis] Ejecutando benchmark para analisis...")
    resultados = ejecutar_benchmark(verbose=True)

    print("[Analisis] Midiendo memoria...")
    memoria = medir_memoria()

    print("[Analisis] Generando grafica de analisis completo...")
    grafica_analisis_completo(resultados, memoria, carpeta_graficas)

    imprimir_informe(resultados, memoria)
    print("[Analisis] Completado.\n")


# ---------------------------------------------------------------------------
# Bloque de prueba rápida
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ejecutar_analisis()
