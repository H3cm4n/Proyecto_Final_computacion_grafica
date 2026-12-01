"""
Módulo 1: Lectura de archivos Wavefront .obj "simples".

Lee archivos .obj de texto plano extrayendo:
  - Posiciones de vértices 3D ('v x y z')
  - Caras poligonales ('f i j k ...'), triangulándolas en abanico si tienen >3 lados
    y admitiendo tanto formato simple ('f 1 2 3') como extendido ('f 1/1/1' o 'f 1//1').
  - Lista única de aristas para visualización eficiente en modo Wireframe.
"""

import os
from dataclasses import dataclass
import numpy as np


@dataclass
class ModeloOBJ:
    """Estructura de datos geométrica cargada desde un archivo .obj."""
    nombre: str
    ruta: str
    vertices: np.ndarray   # (N, 3) float64 - coordenadas originales del archivo .obj
    caras: np.ndarray      # (M, 3) int32   - índices base 0 de triángulos (orientación CCW)
    aristas: np.ndarray    # (E, 2) int32   - pares únicos de vértices conectados


def leer_archivo_obj(ruta_archivo: str) -> ModeloOBJ:
    """
    Lee un archivo .obj 'simple' desde disco sin utilizar librerías 3D externas.

    Parámetros:
        ruta_archivo: Ruta al archivo .obj.

    Retorna:
        Instancia de ModeloOBJ con arreglos NumPy de vértices, caras triangulares y aristas.
    """
    if not os.path.isfile(ruta_archivo):
        raise FileNotFoundError(f"No se encontró el archivo OBJ: {ruta_archivo}")

    lista_vertices = []
    lista_caras = []

    with open(ruta_archivo, "r", encoding="utf-8", errors="ignore") as archivo:
        for num_linea, linea in enumerate(archivo, start=1):
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue

            partes = linea.split()
            prefijo = partes[0]

            if prefijo == "v":
                if len(partes) < 4:
                    raise ValueError(
                        f"Línea {num_linea} inválida en {ruta_archivo}: vértice incompleto '{linea}'"
                    )
                x = float(partes[1])
                y = float(partes[2])
                z = float(partes[3])
                lista_vertices.append((x, y, z))

            elif prefijo == "f":
                if len(partes) < 4:
                    continue
                indices_poligono = []
                total_v = len(lista_vertices)
                for token in partes[1:]:
                    # En formato OBJ simple es 'f v1 v2 v3', pero también soportamos 'v/vt/vn'
                    indice_str = token.split("/")[0]
                    idx_obj = int(indice_str)
                    # Convertir índice OBJ (base 1, o negativo relativo al final) a base 0
                    idx_cero = (idx_obj - 1) if idx_obj > 0 else (total_v + idx_obj)
                    indices_poligono.append(idx_cero)

                # Triangulación en abanico para soportar triángulos, quads o polígonos convexos
                v0 = indices_poligono[0]
                for k in range(1, len(indices_poligono) - 1):
                    lista_caras.append((v0, indices_poligono[k], indices_poligono[k + 1]))

    if not lista_vertices or not lista_caras:
        raise ValueError(
            f"El archivo '{ruta_archivo}' no contiene suficientes vértices o caras válidas."
        )

    vertices = np.array(lista_vertices, dtype=np.float64)
    caras = np.array(lista_caras, dtype=np.int32)

    if np.any(caras < 0) or np.any(caras >= len(vertices)):
        raise ValueError(
            f"El archivo '{ruta_archivo}' contiene índices de caras fuera del rango de vértices."
        )

    # Extraer conjunto único de aristas (sin duplicados i-j / j-i) para el modo wireframe
    e01 = caras[:, [0, 1]]
    e12 = caras[:, [1, 2]]
    e20 = caras[:, [2, 0]]
    todas_aristas = np.vstack((e01, e12, e20))
    todas_aristas_ordenadas = np.sort(todas_aristas, axis=1)
    aristas_unicas = np.unique(todas_aristas_ordenadas, axis=0).astype(np.int32)

    nombre = os.path.basename(ruta_archivo)
    return ModeloOBJ(
        nombre=nombre,
        ruta=os.path.abspath(ruta_archivo),
        vertices=vertices,
        caras=caras,
        aristas=aristas_unicas,
    )
