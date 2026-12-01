"""
Etapa 2a del Pipeline de Renderizado: Espacio del Objeto (Object / Local Space).

Establece el marco de referencia local del modelo 3D:
  - Centra el modelo en su origen geométrico local (0, 0, 0) y opcionalmente normaliza
    su escala máxima para que los giros sobre sus tres ejes ocurran respecto a su centro.
  - Expresa los vértices en coordenadas homogéneas locales (x, y, z, 1).
  - Calcula desde cero las normales unitarias por cara (para iluminación Plana / Lambert)
    y las normales unitarias suavizadas por vértice (para Gouraud, Phong y Blinn-Phong).
"""

from dataclasses import dataclass
import numpy as np
from cargador_obj import ModeloOBJ


@dataclass
class DatosEspacioObjeto:
    """Datos geométricos del modelo expresados en el marco de referencia del Objeto."""
    vertices_locales: np.ndarray      # (N, 3) coordenadas cartesianas locales
    vertices_homogeneos: np.ndarray   # (N, 4) coordenadas homogéneas (x, y, z, 1)
    caras: np.ndarray                 # (M, 3) índices de vértices por triángulo
    aristas: np.ndarray               # (E, 2) índices de vértices por arista única
    normales_cara: np.ndarray         # (M, 3) normales unitarias por cara en espacio objeto
    centroides_cara: np.ndarray       # (M, 3) baricentro de cada triángulo en espacio objeto
    normales_vertice: np.ndarray      # (N, 3) normales unitarias suavizadas por vértice


def construir_espacio_objeto(modelo: ModeloOBJ, normalizar_escala: bool = True) -> DatosEspacioObjeto:
    """
    Prepara la geometría del modelo en el Espacio del Objeto.

    Parámetros:
        modelo: ModeloOBJ cargado desde el archivo .obj.
        normalizar_escala: Si es True, centra la caja envolvente en (0, 0, 0) y ajusta
                           la dimensión mayor a 2.0 unidades (rango [-1, 1]).
    """
    verts = modelo.vertices.astype(np.float64, copy=True)
    caras = modelo.caras

    # Centrado geométrico en el origen del espacio del objeto
    min_v = verts.min(axis=0)
    max_v = verts.max(axis=0)
    centro_local = 0.5 * (min_v + max_v)
    verts = verts - centro_local

    if normalizar_escala:
        extension_max = np.max(max_v - min_v)
        if extension_max > 1e-9:
            verts = verts * (2.0 / extension_max)

    # Coordenadas homogéneas locales: (x, y, z, 1)
    num_v = verts.shape[0]
    vertices_homogeneos = np.hstack((verts, np.ones((num_v, 1), dtype=np.float64)))

    # Cálculo de normales de cara mediante producto cruz en el marco local
    v0 = verts[caras[:, 0]]
    v1 = verts[caras[:, 1]]
    v2 = verts[caras[:, 2]]

    arista_1 = v1 - v0
    arista_2 = v2 - v0
    cruz_caras = np.cross(arista_1, arista_2)  # Proporcional al área del triángulo

    normas_cara = np.linalg.norm(cruz_caras, axis=1, keepdims=True)
    normas_cara_seguras = np.where(normas_cara > 1e-12, normas_cara, 1.0)
    normales_cara = cruz_caras / normas_cara_seguras

    centroides_cara = (v0 + v1 + v2) / 3.0

    # Cálculo de normales de vértice promediando (ponderado por área) las caras incidentes
    acum_vertice = np.zeros_like(verts)
    np.add.at(acum_vertice, caras[:, 0], cruz_caras)
    np.add.at(acum_vertice, caras[:, 1], cruz_caras)
    np.add.at(acum_vertice, caras[:, 2], cruz_caras)

    normas_vert = np.linalg.norm(acum_vertice, axis=1, keepdims=True)
    normas_vert_seguras = np.where(normas_vert > 1e-12, normas_vert, 1.0)
    normales_vertice = acum_vertice / normas_vert_seguras

    return DatosEspacioObjeto(
        vertices_locales=verts,
        vertices_homogeneos=vertices_homogeneos,
        caras=caras,
        aristas=modelo.aristas,
        normales_cara=normales_cara,
        centroides_cara=centroides_cara,
        normales_vertice=normales_vertice,
    )
