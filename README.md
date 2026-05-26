# Tarea 1: Juego de la Vida de Conway

| Campo         | Detalle                                              |
|---------------|------------------------------------------------------|
| **Estudiante**| Esteban Gutiérrez Saborío                            |
| **Carrera**   | Bachillerato en Ingeniería en Ciencia de Datos       |
| **Universidad**| Lead University                                     |
| **Curso**     | Computación Paralela y Distribuida (TTCT0017)        |
| **Profesor**  | Johansell Villalobos Cubillo                         |
| **Entrega**   | miércoles 27 de mayo de 2026                         |

---

## Índice

1. [Descripción del proyecto](#1-descripción-del-proyecto)
2. [Estructura de archivos](#2-estructura-de-archivos)
3. [Requisitos e instalación](#3-requisitos-e-instalación)
4. [Cómo ejecutar la simulación](#4-cómo-ejecutar-la-simulación)
5. [Implementación orientada a objetos](#5-implementación-orientada-a-objetos)
6. [Visualización — Patrones clásicos](#6-visualización--patrones-clásicos)
7. [Rendimiento empírico y complejidad](#7-rendimiento-empírico-y-complejidad)
8. [Análisis y discusión](#8-análisis-y-discusión)
9. [Referencias](#9-referencias)

---

## 1. Descripción del proyecto

El **Juego de la Vida de Conway** es un autómata celular propuesto por el matemático británico John Horton Conway en 1970. Opera sobre una rejilla bidimensional donde cada celda puede estar **viva** (1) o **muerta** (0). En cada generación, todos los estados se actualizan simultáneamente según cuatro reglas simples basadas en el número de vecinos vivos:

| Regla | Condición | Resultado |
|-------|-----------|-----------|
| **Superpoblación** | Celda viva con > 3 vecinos vivos | Muere |
| **Soledad** | Celda viva con < 2 vecinos vivos | Muere |
| **Supervivencia** | Celda viva con 2 ó 3 vecinos vivos | Permanece viva |
| **Reproducción** | Celda muerta con exactamente 3 vecinos | Nace |

A pesar de estas reglas tan simples, el sistema exhibe comportamientos emergentes extraordinariamente complejos: osciladores, naves espaciales, generadores de patrones y estructuras estáticas.

Este proyecto implementa el Juego de la Vida en Python con:
- Clase `GameOfLife` totalmente orientada a objetos
- Visualización animada con `matplotlib`
- Medición empírica de complejidad con grillas hasta **1024×1024**
- Análisis estadístico de la complejidad observada

---

## 2. Estructura de archivos

```
Tarea1_JuegoVidaConway/
│
├── game_of_life.py       # Clase GameOfLife (OOP principal)
├── patrones.py           # Patrones clásicos: Glider, Blinker, Pulsar, etc.
├── visualizacion.py      # Animaciones GIF y capturas PNG con matplotlib
├── rendimiento.py        # Benchmark empírico y gráficas de complejidad
├── analisis.py           # Análisis de resultados, ajuste potencial, informe
├── main.py               # Punto de entrada con menú interactivo y modo batch
├── requirements.txt      # Dependencias Python
├── README.md             # Este archivo
│
├── graficas/             # Gráficas generadas automáticamente
│   ├── tiempo_vs_tamano_lineal.png
│   ├── tiempo_vs_tamano_loglog.png
│   ├── memoria_vs_tamano.png
│   └── analisis_completo.png
│
└── animaciones/          # GIFs y capturas generadas automáticamente
    ├── glider.gif
    ├── blinker.gif
    ├── toad.gif
    ├── beacon.gif
    ├── pulsar.gif
    ├── lwss.gif
    ├── gosper_glider_gun.gif
    ├── glider_evolucion.png
    ├── blinker_evolucion.png
    ├── pulsar_evolucion.png
    ├── galeria_patrones.png
    └── evolucion_poblacion.png
```

---

## 3. Requisitos e instalación

### Versión de Python recomendada

```
Python 3.10 o superior (probado en macOS Apple Silicon M-series)
```

### Dependencias

```txt
numpy>=1.24.0
scipy>=1.10.0
matplotlib>=3.7.0
Pillow>=9.5.0
```

### Instalación en un entorno virtual (recomendado)

```bash
# Crear y activar entorno virtual
python3 -m venv venv
source venv/bin/activate          # macOS / Linux

# Instalar dependencias
pip install -r requirements.txt
```

### Instalación directa (sin entorno virtual)

```bash
pip3 install -r requirements.txt
```

---

## 4. Cómo ejecutar la simulación

Todos los comandos se ejecutan desde la carpeta raíz del proyecto:

```bash
cd ~/Desktop/Tarea1_JuegoVidaConway
```

### Menú interactivo

```bash
python3 main.py
```

Presenta un menú con opciones para elegir qué ejecutar de forma individual.

### Modo completo (genera todo)

```bash
python3 main.py --todo
```

Genera todas las animaciones, capturas, gráficas de rendimiento y el informe de análisis. Puede tardar **2–5 minutos** según el hardware (la grilla 1024×1024 es la más costosa).

### Modo demostración rápida (consola, sin gráficas)

```bash
python3 main.py --demo
```

Muestra patrones en ASCII y un benchmark ligero. Útil para verificar que el entorno funciona correctamente antes de ejecutar el modo completo.

### Módulos individuales

```bash
python3 main.py --visualizar   # Solo animaciones y capturas PNG
python3 main.py --benchmark    # Solo benchmark de rendimiento
python3 main.py --analisis     # Solo análisis de complejidad
```

### Ejecutar módulos directamente

```bash
python3 game_of_life.py        # Prueba rápida de la clase
python3 patrones.py            # Lista y prueba de patrones
python3 rendimiento.py         # Benchmark completo
python3 analisis.py            # Análisis y gráficas
python3 visualizacion.py       # Genera todas las visualizaciones
```

---

## 5. Implementación orientada a objetos

### Clase `GameOfLife` (`game_of_life.py`)

```python
from game_of_life import GameOfLife
import numpy as np

# Estado aleatorio (densidad 30%)
g = GameOfLife(rows=100, cols=100, density=0.3, seed=42)

# Estado manual — Blinker
estado = np.zeros((5, 5), dtype=np.uint8)
estado[2, 1:4] = 1
g2 = GameOfLife(5, 5, initial_state=estado)

# Avanzar una generación
nuevo_estado = g.step()

# Ejecutar múltiples generaciones
g.run(steps=50)

# Obtener estado actual (copia)
estado_actual = g.get_state()         # np.ndarray uint8 (rows × cols)

# Información del objeto
print(g)                              # Representación ASCII (grillas ≤ 40×40)
print(repr(g))                        # Representación detallada
print(g.count_alive())                # Número de celdas vivas
print(g.population_density())         # Fracción de celdas vivas
print(g.memory_bytes())               # Bytes de la grilla
```

### Métodos de la clase

| Método | Signatura | Descripción |
|--------|-----------|-------------|
| `__init__` | `(rows, cols, initial_state=None, density=0.3, seed=None)` | Inicializa el tablero |
| `step` | `() → np.ndarray` | Avanza una generación |
| `run` | `(steps, record_history=False) → list\|None` | Ejecuta múltiples pasos |
| `get_state` | `() → np.ndarray` | Retorna copia del estado actual |
| `reset` | `(initial_state=None, ...)` | Restablece el tablero |
| `count_alive` | `() → int` | Celdas vivas actuales |
| `population_density` | `() → float` | Densidad de población |
| `memory_bytes` | `() → int` | Bytes ocupados por la grilla |
| `is_stable` | `(prev_state) → bool` | Detecta estado estacionario |

### Decisiones de diseño

**Convolución 2-D vectorizada:** El conteo de vecinos se realiza con `scipy.signal.convolve2d` usando un kernel de Moore fijo (3×3). Esto evita bucles Python explícitos y delega el cálculo pesado a código C optimizado de SciPy.

**Condición de borde toroidal:** Se usa `boundary='wrap'`, haciendo que la grilla sea un toro (el borde derecho conecta con el izquierdo, el borde inferior con el superior). Esto evita que patrones como el Glider desaparezcan al llegar al límite.

**Tipo de dato uint8:** Cada celda ocupa 1 byte (0 ó 1), lo cual es 8× más eficiente en memoria que usar `bool` de Python nativo y compatible con operaciones NumPy vectorizadas.

---

## 6. Visualización — Patrones clásicos

### Galería de patrones

![Galería de patrones clásicos](animaciones/galeria_patrones.png)

### Evolución del Glider (nave espacial)

El Glider es la nave espacial más pequeña del Juego de la Vida. Se desplaza en diagonal y regresa a su forma original cada 4 generaciones, habiendo avanzado 1 celda en diagonal (**velocidad c/4**).

![Evolución del Glider](animaciones/glider_evolucion.png)

### Evolución del Blinker (oscilador)

El Blinker es el oscilador más pequeño: alterna entre orientación horizontal y vertical cada generación (**periodo 2**).

![Evolución del Blinker](animaciones/blinker_evolucion.png)

### Evolución del Pulsar (oscilador periodo 3)

El Pulsar es uno de los osciladores más conocidos y simétricos. Forma una estrella de 12 puntos que late cada 3 generaciones.

![Evolución del Pulsar](animaciones/pulsar_evolucion.png)

### Evolución de la densidad de población

![Evolución de la densidad de población](animaciones/evolucion_poblacion.png)

Los patrones osciladores (Blinker, Toad, Pulsar) muestran variaciones periódicas en la densidad de población correspondientes a su periodo. El Glider mantiene densidad constante al desplazarse sin cambiar el número de celdas vivas.

### Animaciones disponibles

Las siguientes animaciones GIF están incluidas en la carpeta `animaciones/`:

| Archivo | Patrón | Tipo | Descripción |
|---------|--------|------|-------------|
| `glider.gif` | Glider | Nave | Desplazamiento diagonal c/4 |
| `blinker.gif` | Blinker | Oscilador | Periodo 2, horizontal↔vertical |
| `toad.gif` | Toad | Oscilador | Periodo 2, rotación 180° |
| `beacon.gif` | Beacon | Oscilador | Periodo 2, parpadeo de esquinas |
| `pulsar.gif` | Pulsar | Oscilador | Periodo 3, estrella de 12 puntos |
| `lwss.gif` | LWSS | Nave | Desplazamiento horizontal c/2 |
| `gosper_glider_gun.gif` | Gosper Gun | Generador | Emite un Glider cada 30 gens |

---

## 7. Rendimiento empírico y complejidad

### Metodología

- **Tamaños evaluados:** 32×32, 64×64, 128×128, 256×256, 512×512, 1024×1024
- **Métrica:** Tiempo mediano por paso (mediana de 5 repeticiones × 10 pasos)
- **Hardware de referencia:** Apple Silicon M-series (macOS)
- **Herramienta:** `time.perf_counter()` de alta resolución

### Resultados del benchmark

| Tamaño | Celdas (n) | t/paso (ms) | Memoria pico |
|--------|-----------|-------------|--------------|
| 32×32 | 1,024 | 0.019 | 0.03 MB |
| 64×64 | 4,096 | 0.069 | 0.10 MB |
| 128×128 | 16,384 | 0.264 | 0.38 MB |
| 256×256 | 65,536 | 1.034 | 1.50 MB |
| 512×512 | 262,144 | 4.032 | 6.00 MB |
| 1024×1024 | 1,048,576 | 16.127 | 24.00 MB |

### Gráfica lineal: Tiempo vs Tamaño

![Tiempo vs Tamaño (escala lineal)](graficas/tiempo_vs_tamano_lineal.png)

### Gráfica log-log: Complejidad empírica

![Tiempo vs Tamaño (escala log-log)](graficas/tiempo_vs_tamano_loglog.png)

La pendiente empírica en la gráfica log-log es **k ≈ 0.982** (R² = 0.9996), lo que confirma que la implementación escala con complejidad **O(n) — lineal** respecto al número de celdas.

### Gráfica de memoria

![Memoria pico vs Tamaño](graficas/memoria_vs_tamano.png)

---

## 8. Análisis y discusión

### Gráfica de análisis completo

![Análisis completo de rendimiento](graficas/analisis_completo.png)

### Complejidad empírica observada

El ajuste de regresión potencial `t ~ n^k` sobre los datos experimentales arroja:

- **Exponente empírico:** k = 0.982
- **Coeficiente de determinación:** R² = 0.9996
- **Clasificación:** O(n) — comportamiento lineal

Este resultado es consistente con la implementación basada en convolución 2-D de kernel fijo (3×3). `scipy.signal.convolve2d` en su variante directa opera en O(n·k²) donde k=3 es constante, resultando en O(n) efectivo. Para grillas grandes (n > 128²), SciPy puede seleccionar la variante FFT con costo O(n log n) en teoría, aunque la pendiente empírica permanece cerca de 1.0 gracias al tamaño pequeño del kernel.

### Escalamiento temporal

Al escalar el lado de la grilla de 32 a 1024 (factor ×32):
- El número de celdas crece **×1,024** (de 1,024 a 1,048,576).
- El tiempo por paso crece **×865** (de 0.019 ms a 16.127 ms).

El factor de tiempo (~865) es ligeramente menor que el factor de celdas (~1024), lo que indica una ligera sub-linealidad, consistente con un exponente k < 1. Esto se explica por el overhead constante del intérprete Python que domina para grillas pequeñas, favoreciendo las grillas grandes en la medición relativa.

### Escalamiento en memoria

La grilla se almacena como arreglo `uint8` (1 byte por celda):

| Tamaño | Teórico | Pico real | Overhead |
|--------|---------|-----------|---------|
| 32×32 | 1 KB | 0.03 MB | ×30 (overhead Python) |
| 1024×1024 | 1 MB | 24.00 MB | ×24 (relativo) |

El overhead disminuye al aumentar el tamaño (el overhead fijo de Python se amortiza), lo que confirma que la memoria escala **O(n)** con n = filas × columnas.

Las principales fuentes de overhead de memoria son:
1. **Doble buffer:** Se mantienen dos grillas simultáneamente durante el paso (grid actual + nueva grid).
2. **Arrays intermedios:** La convolución genera un array temporal de tipo `int32` o `float64` según el backend de SciPy.
3. **Arrays booleanos:** Las máscaras de supervivencia y reproducción crean arrays adicionales de tipo `bool`.

### Cuellos de botella identificados

**1. convolve2d — principal cuello de botella de CPU**

El paso de convolución 2-D es la operación más costosa por paso. Aunque SciPy la implementa en C, el cambio de contexto entre Python y la librería nativa introduce latencia para grillas pequeñas.

**2. Copias de memoria**

Cada paso crea una grilla nueva (`np.zeros`) en lugar de modificar la existente in-place. Para la grilla de 1024², esto implica alocar ~1 MB por cada generación. En grillas que no caben en la caché L2/L3 del procesador, el ancho de banda de memoria se convierte en el factor limitante.

**3. Frontera toroidal y localidad de caché**

La condición de borde `boundary='wrap'` requiere acceso a filas y columnas en extremos opuestos de la grilla. Para grillas grandes, esto rompe la localidad espacial de datos, provocando más fallos de caché.

### Limitaciones y mejoras futuras

| Limitación | Mejora potencial | Speedup estimado |
|------------|-----------------|-----------------|
| Implementación secuencial | Paralelizar con `multiprocessing` o `numba.prange` | ×4–8× en Apple M-series |
| Procesamiento de todas las celdas | Enfoque sparse: solo celdas vivas y sus vecinos | ×10–100× para grillas dispersas |
| Almacenamiento uint8 | Bitarrays (1 bit/celda) | ×8 en memoria |
| Python puro (GIL) | Migrar el step() a Numba JIT | ×5–20× en tiempo de cómputo |
| Copia total por paso | Algoritmo in-place con doble buffer alternado | Reduce allocaciones ×2 |

---

## 9. Referencias

1. Conway, J. H. (1970). *The Game of Life*. Scientific American, 223(4), 120–123.
2. Gardner, M. (1970). *Mathematical Games: The fantastic combinations of John Conway's new solitaire game "life"*. Scientific American.
3. Scipy documentation: [`scipy.signal.convolve2d`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.convolve2d.html)
4. NumPy documentation: [`numpy.ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html)
5. Matplotlib: [`matplotlib.animation.FuncAnimation`](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.FuncAnimation.html)
6. LifeWiki — *Conway's Game of Life*: [https://conwaylife.com/wiki/](https://conwaylife.com/wiki/)

---

*Proyecto desarrollado como parte de la Tarea 1 del curso Computación Paralela y Distribuida (TTCT0017), Lead University, mayo 2026.*
