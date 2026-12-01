"""
Etapa 2c del Pipeline de Renderizado: Espacio de la Cámara (Camera / View Space).

Establece el sistema de coordenadas ortonormal dextrógiro (u, v, n) centrado en
la cámara (convención clásica LookAt donde la cámara observa hacia -Z_cam = -n):
  - n = normalize(posicion_camara - objetivo)   (eje +Z de cámara)
  - u = normalize(vector_arriba x n)            (eje +X de cámara, derecha)
  - v = n x u                                   (eje +Y de cámara, arriba)

Transforma la geometría desde el Espacio del Mundo al Espacio de la Cámara.
"""

from dataclasses import dataclass
import numpy as np
from pipeline.espacio_mundo import DatosEspacioMundo


@dataclass
class ParametrosCamara:
    """Configuración extrínseca de la cámara en el Espacio del Mundo."""
    posicion: tuple = (0.0, 0.35, 3.35)
    objetivo: tuple = (0.0, 0.0, 0.0)
    vector_arriba: tuple = (0.0, 1.0, 0.0)


@dataclass
class DatosEspacioCamara:
    """Geometría expresada en el marco de referencia de la Cámara."""
    matriz_vista: np.ndarray              # (4, 4) matriz View (LookAt)
    eje_u: np.ndarray                     # (3,) vector unitario derecha de la cámara
    eje_v: np.ndarray                     # (3,) vector unitario arriba de la cámara
    eje_n: np.ndarray                     # (3,) vector unitario atrás (+Z_cam)
    posicion_camara: np.ndarray           # (3,) posición del ojo en el mundo
    vertices_homogeneos: np.ndarray       # (N, 4) vértices en espacio de cámara
    vertices_camara: np.ndarray           # (N, 3) coordenadas cartesianas en cámara
    normales_cara_camara: np.ndarray      # (M, 3) normales de cara en cámara
    normales_vertice_camara: np.ndarray   # (N, 3) normales de vértice en cámara


def construir_matriz_vista(
    posicion=(0.0, 0.35, 3.35),
    objetivo=(0.0, 0.0, 0.0),
    vector_arriba=(0.0, 1.0, 0.0),
):
    """
    Construye la matriz de Vista 4x4 (LookAt) desde cero usando álgebra vectorial.
    """
    eye = np.asarray(posicion, dtype=np.float64)
    target = np.asarray(objetivo, dtype=np.float64)
    up = np.asarray(vector_arriba, dtype=np.float64)

    # Eje n (+Z_cam): apunta desde el objetivo hacia el ojo de la cámara
    direccion_n = eye - target
    norma_n = np.linalg.norm(direccion_n)
    if norma_n < 1e-12:
        raise ValueError("La posición de la cámara y el objetivo no pueden coincidir.")
    n = direccion_n / norma_n

    # Eje u (+X_cam): perpendicular al plano formado por up y n
    cruz_u = np.cross(up, n)
    norma_u = np.linalg.norm(cruz_u)
    if norma_u < 1e-12:
        # Si el vector 'up' es colineal con 'n', usar un vector auxiliar
        aux = np.array([0.0, 0.0, 1.0]) if abs(n[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        cruz_u = np.cross(aux, n)
        norma_u = np.linalg.norm(cruz_u)
    u = cruz_u / norma_u

    # Eje v (+Y_cam): completa la base ortonormal dextrógira
    v = np.cross(n, u)

    # Matriz View = R_cam * T(-eye)
    matriz_vista = np.array([
        [u[0], u[1], u[2], -np.dot(u, eye)],
        [v[0], v[1], v[2], -np.dot(v, eye)],
        [n[0], n[1], n[2], -np.dot(n, eye)],
        [0.0,  0.0,  0.0,   1.0],
    ], dtype=np.float64)

    return matriz_vista, u, v, n, eye


def transformar_a_espacio_camara(
    espacio_mundo: DatosEspacioMundo,
    camara: ParametrosCamara,
) -> DatosEspacioCamara:
    """
    Transforma vértices y normales desde el Espacio del Mundo al Espacio de la Cámara.
    """
    m_vista, u, v, n, eye = construir_matriz_vista(
        posicion=camara.posicion,
        objetivo=camara.objetivo,
        vector_arriba=camara.vector_arriba,
    )

    v_hom_cam = espacio_mundo.vertices_homogeneos @ m_vista.T
    v_cam = v_hom_cam[:, :3]

    # La submatriz 3x3 de m_vista es ortogonal (rotación pura), por lo que transforma
    # directamente las normales sin alterar su longitud unitaria.
    rot_vista = m_vista[:3, :3]
    normales_cara_cam = espacio_mundo.normales_cara_mundo @ rot_vista.T
    normales_vert_cam = espacio_mundo.normales_vertice_mundo @ rot_vista.T

    return DatosEspacioCamara(
        matriz_vista=m_vista,
        eje_u=u,
        eje_v=v,
        eje_n=n,
        posicion_camara=eye,
        vertices_homogeneos=v_hom_cam,
        vertices_camara=v_cam,
        normales_cara_camara=normales_cara_cam,
        normales_vertice_camara=normales_vert_cam,
    )
