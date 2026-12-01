# Visualizador 3D por Software en Python — Pipeline Gráfico, Iluminación y Animación

Implementación desde cero en Python de un **visualizador de modelos 3D por software** (sin emplear librerías de graficación 3D como OpenGL, MeshLib, Open3D, VTK o similares), desarrollado sobre el modelo de prueba de una **botella de agua de uso diario** (`modelos/botella_agua.obj`).

---

## Estructura Modular del Proyecto

Cada transformación de espacio del pipeline, cada modelo de iluminación/sombreado, la secuencia de animación, la lectura de archivos `.obj` y la interfaz gráfica se encuentran separados en módulos independientes:

```text
Protecto_CGIMC/
├── main.py                        # Punto de entrada de la aplicación
├── generar_botella.py             # Generador procedural del archivo botella_agua.obj
├── modelos/
│   └── botella_agua.obj           # Modelo .obj simple de prueba (botella de agua cotidiana)
├── cargador_obj.py                # 1. Lector de archivos Wavefront .obj "simples" (v, f)
├── pipeline/                      # 2. Etapas del pipeline de transformación 3D
│   ├── __init__.py
│   ├── espacio_objeto.py          # 2a. Espacio del objeto (centrado, homogéneas, normales locales)
│   ├── espacio_mundo.py           # 2b. Espacio del mundo (matrices 4x4 T, Rx, Ry, Rz, S y normal)
│   ├── espacio_camara.py          # 2c. Espacio de la cámara (sistema u, v, n y matriz LookAt)
│   └── espacio_recorte.py         # 2d. Espacio de recorte (proyección perspectiva, frustum, NDC y viewport)
├── rasterizador.py                # Rasterizador scanline por software, Z-buffer y líneas DDA
├── iluminacion/                   # 3. Modos de visualización, iluminación y sombreado
│   ├── __init__.py                # Parámetros de luz puntual y material reflectivo
│   ├── wireframe.py               # 3a. Visualización del wireframe (malla de alambre)
│   ├── plano_lambert.py           # 3b. Iluminación Plana difusa de Lambert por cara
│   ├── gouraud.py                 # 3c. Iluminación por vértice y sombreado de Gouraud
│   ├── phong.py                   # 3d. Interpolación de normales y reflexión de Phong (R·V)
│   └── blinn_phong.py             # 3e. Interpolación de normales y vector medio de Blinn-Phong (N·H)
├── animacion.py                   # 4. Secuencia cerrada de 120 cuadros (5 s a 24 fps, giro en 3 ejes, loop)
└── interfaz_grafica.py            # Interfaz gráfica (Tkinter) separada de la lógica matemática
```

---

## Requisitos e Instalación

Únicamente requiere **Python 3.10+** con `numpy`, `Pillow` (`PIL`) y `tkinter` (solo para aritmética matricial 2D/lineal y despliegue del buffer de píxeles RGB en ventana):

```bash
python3 main.py
```

Si deseas regenerar el archivo `modelos/botella_agua.obj` manualmente:

```bash
python3 generar_botella.py
```

---

## Detalles Técnicos Implementados

1. **Lectura de `.obj` simple (`cargador_obj.py`)**:
   - Parsea vértices `v x y z` y caras `f i j k`, triangula polígonos en abanico si es necesario y extrae aristas únicas.
2. **Pipeline de Renderizado (`pipeline/`)**:
   - **Espacio del objeto**: Normalización en torno al origen local `(0, 0, 0)`, conversión a coordenadas homogéneas `(x, y, z, 1)`, cálculo vectorial de normales de cara y normales suavizadas por vértice.
   - **Espacio del mundo**: Composición explícita $M_{\text{model}} = T \cdot R_z \cdot R_y \cdot R_x \cdot S$ y transformación de normales mediante $(M_{3\times3}^{-1})^T$.
   - **Espacio de la cámara**: Base ortonormal dextrógira $(\mathbf{u}, \mathbf{v}, \mathbf{n})$ y matriz de vista LookAt $M_{\text{view}}$.
   - **Espacio de recorte**: Matriz de proyección perspectiva $M_{\text{proj}}$, prueba contra los 6 planos del volumen canónico $-w_c \le x_c, y_c, z_c \le w_c$, recorte de Sutherland-Hodgman en el plano cercano, descarte de caras traseras (*back-face culling*), división perspectiva a NDC y mapeo a píxeles con corrección perspectiva $1/w_c$.
3. **Visualización e Iluminación (`iluminacion/`)**:
   - **Wireframe**: Trazado entero de aristas con distinción de profundidad frontal/trasera.
   - **Plano (Lambert)**: Ley del coseno $\max(0, \mathbf{N}_{\text{cara}} \cdot \mathbf{L})$ constante por triángulo.
   - **Gouraud**: Evaluación ambiental + difusa + especular en los 3 vértices e interpolación baricéntrica de colores.
   - **Phong**: Interpolación y renormalización de $\mathbf{N}(x,y)$ por píxel con vector reflejado $\mathbf{R} = 2(\mathbf{N}\cdot\mathbf{L})\mathbf{N} - \mathbf{L}$.
   - **Blinn-Phong**: Interpolación y renormalización de $\mathbf{N}(x,y)$ por píxel con vector medio $\mathbf{H} = \frac{\mathbf{L}+\mathbf{V}}{\|\mathbf{L}+\mathbf{V}\|}$.
4. **Animación (`animacion.py`)**:
   - Tabla periódica cerrada de **120 estados** ($5\text{ s} \times 24\text{ fps}$) con traslación orbital suave y rotación completa de $360^\circ$ sobre los **tres ejes X, Y y Z**, repitiéndose indefinidamente en *loop*.
