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

Punto de entrada principal del proyecto.

Modos de ejecución
------------------
    python main.py                → menú interactivo
    python main.py --todo         → ejecuta todo en modo batch
    python main.py --visualizar   → solo genera animaciones/capturas
    python main.py --benchmark    → solo ejecuta benchmark
    python main.py --analisis     → solo ejecuta análisis completo
    python main.py --demo         → demostración rápida en consola (sin gráficas)

Los resultados se guardan en:
    animaciones/  — GIFs y capturas PNG de patrones
    graficas/     — Gráficas de rendimiento y análisis
"""

import sys
import os
import argparse
import time

import numpy as np


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------

ENCABEZADO = """
╔══════════════════════════════════════════════════════════════╗
║        JUEGO DE LA VIDA DE CONWAY — Tarea 1                  ║
║        Computación Paralela y Distribuida · TTCT0017         ║
║        Esteban Gutiérrez Saborío · Lead University           ║
╚══════════════════════════════════════════════════════════════╝
"""


def imprimir_encabezado() -> None:
    print(ENCABEZADO)


# ---------------------------------------------------------------------------
# Modo demostración rápida (sin gráficas)
# ---------------------------------------------------------------------------

def modo_demo() -> None:
    """
    Demostración rápida en consola: muestra patrones ASCII y un benchmark
    muy ligero (grillas pequeñas).
    """
    from game_of_life import GameOfLife, benchmark_step
    from patrones import glider, blinker, pulsar, listar_patrones

    imprimir_encabezado()
    print("═" * 64)
    print("  MODO DEMOSTRACIÓN RÁPIDA")
    print("═" * 64)

    # --- Patrones disponibles ---
    listar_patrones()

    # --- Blinker en ASCII ---
    print("\n▶  Blinker (oscilador periodo 2) — evolución en ASCII:")
    b_state = blinker(7, 9)
    g = GameOfLife(7, 9, initial_state=b_state)
    for _ in range(5):
        print(g)
        print()
        g.step()

    # --- Glider en ASCII ---
    print("\n▶  Glider (nave espacial) — primeras 8 generaciones:")
    gl_state = glider(12, 20)
    g2 = GameOfLife(12, 20, initial_state=gl_state)
    for _ in range(8):
        print(g2)
        print()
        g2.step()

    # --- Benchmark rápido ---
    print("\n▶  Benchmark rápido (tamaños reducidos):")
    sizes = [32, 64, 128, 256]
    print(f"  {'Tamano':>8}  {'Celdas':>10}  {'t/paso (ms)':>12}")
    print("  " + "-" * 36)
    for n in sizes:
        t = benchmark_step(n, n, steps=5, repetitions=3, seed=42)
        print(f"  {n:>4}x{n:<4}  {n*n:>10,}  {t*1000:>11.3f}")

    print("\n[Demo] Completado. Para resultados completos ejecuta:")
    print("       python main.py --todo\n")


# ---------------------------------------------------------------------------
# Modo visualización
# ---------------------------------------------------------------------------

def modo_visualizar() -> None:
    from visualizacion import generar_todas
    imprimir_encabezado()
    print("═" * 64)
    print("  GENERANDO VISUALIZACIONES")
    print("═" * 64)
    generar_todas(carpeta_animaciones="animaciones")
    print("Visualizaciones listas en: animaciones/")


# ---------------------------------------------------------------------------
# Modo benchmark
# ---------------------------------------------------------------------------

def modo_benchmark() -> None:
    from rendimiento import ejecutar_todo
    imprimir_encabezado()
    print("═" * 64)
    print("  BENCHMARK DE RENDIMIENTO")
    print("═" * 64)
    ejecutar_todo(carpeta_graficas="graficas")
    print("Gráficas listas en: graficas/")


# ---------------------------------------------------------------------------
# Modo análisis
# ---------------------------------------------------------------------------

def modo_analisis() -> None:
    from analisis import ejecutar_analisis
    imprimir_encabezado()
    print("═" * 64)
    print("  ANÁLISIS DE COMPLEJIDAD Y MEMORIA")
    print("═" * 64)
    ejecutar_analisis(carpeta_graficas="graficas")
    print("Gráficas listas en: graficas/")


# ---------------------------------------------------------------------------
# Modo completo (todo)
# ---------------------------------------------------------------------------

def modo_todo() -> None:
    from visualizacion import generar_todas
    from rendimiento import ejecutar_todo
    from analisis import ejecutar_analisis

    imprimir_encabezado()
    t_inicio = time.perf_counter()

    print("═" * 64)
    print("  EJECUCIÓN COMPLETA — TODAS LAS SECCIONES")
    print("═" * 64)
    print("\nEste proceso puede tardar varios minutos dependiendo del")
    print("hardware. Las grillas de 1024×1024 son especialmente lentas.\n")

    # 1. Visualizaciones
    print("┌─ [1/3] Generando visualizaciones...")
    generar_todas(carpeta_animaciones="animaciones")

    # 2. Benchmark
    print("┌─ [2/3] Ejecutando benchmark de rendimiento...")
    ejecutar_todo(carpeta_graficas="graficas")

    # 3. Análisis completo
    print("┌─ [3/3] Análisis de complejidad y memoria...")
    ejecutar_analisis(carpeta_graficas="graficas")

    t_total = time.perf_counter() - t_inicio
    print("═" * 64)
    print(f"  EJECUCIÓN COMPLETA en {t_total:.1f} s")
    print("  Resultados:")
    print("    animaciones/  — GIFs y capturas PNG")
    print("    graficas/     — Gráficas de rendimiento y análisis")
    print("═" * 64)


# ---------------------------------------------------------------------------
# Menú interactivo
# ---------------------------------------------------------------------------

def menu_interactivo() -> None:
    imprimir_encabezado()
    opciones = {
        "1": ("Demostración rápida en consola (ASCII)",           modo_demo),
        "2": ("Generar visualizaciones (GIFs y capturas PNG)",    modo_visualizar),
        "3": ("Ejecutar benchmark de rendimiento",                modo_benchmark),
        "4": ("Análisis de complejidad y memoria",                modo_analisis),
        "5": ("Ejecutar TODO (completo, ~varios minutos)",        modo_todo),
        "0": ("Salir",                                            None),
    }

    while True:
        print("\n┌─ Menú principal ────────────────────────────────────┐")
        for key, (desc, _) in opciones.items():
            print(f"│  [{key}] {desc}")
        print("└─────────────────────────────────────────────────────┘")
        eleccion = input("  Opción: ").strip()

        if eleccion == "0":
            print("  Hasta luego.\n")
            break
        elif eleccion in opciones:
            _, func = opciones[eleccion]
            if func:
                print()
                try:
                    func()
                except KeyboardInterrupt:
                    print("\n  [Interrumpido por el usuario]")
                except Exception as e:
                    print(f"\n  [Error]: {e}")
                    import traceback
                    traceback.print_exc()
        else:
            print(f"  Opción '{eleccion}' no válida.")


# ---------------------------------------------------------------------------
# Parser de argumentos
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Juego de la Vida de Conway — Tarea 1 (TTCT0017)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py               → menú interactivo
  python main.py --todo        → ejecuta todo en modo batch
  python main.py --demo        → demostración rápida sin gráficas
  python main.py --visualizar  → solo genera animaciones y capturas
  python main.py --benchmark   → solo ejecuta benchmark de rendimiento
  python main.py --analisis    → solo ejecuta análisis de complejidad
        """,
    )
    parser.add_argument("--todo",       action="store_true", help="Ejecutar todo")
    parser.add_argument("--visualizar", action="store_true", help="Solo visualizaciones")
    parser.add_argument("--benchmark",  action="store_true", help="Solo benchmark")
    parser.add_argument("--analisis",   action="store_true", help="Solo análisis")
    parser.add_argument("--demo",       action="store_true", help="Demostración rápida")

    args = parser.parse_args()

    if args.todo:
        modo_todo()
    elif args.visualizar:
        modo_visualizar()
    elif args.benchmark:
        modo_benchmark()
    elif args.analisis:
        modo_analisis()
    elif args.demo:
        modo_demo()
    else:
        menu_interactivo()


if __name__ == "__main__":
    main()
