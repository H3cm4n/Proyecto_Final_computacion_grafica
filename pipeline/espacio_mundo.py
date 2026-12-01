"""
Etapa 2b del Pipeline de Renderizado: Espacio del Mundo (World Space).

Construye explícitamente las matrices homogéneas 4x4 de transformación afín:
  - Escalado S(sx, sy, sz)
  - Rotación sobre el eje X: Rx(theta_x)
  - Rotación sobre el eje Y: Ry(theta_y)
  - Rotación sobre el eje Z: Rz(theta_z)
  - Traslación T(tx, ty, tz)
  - Matriz compuesta de Modelo: M_model = T * Rz * Ry * Rx * S

Transforma vértices y normales (usando la inversa-transpuesta 3x3) desde el
Espacio del Objeto hacia el Espacio del Mundo.
"""

from dataclasses import dataclass
import math
import numpy as np
from pipeline.espacio_objeto import DatosEspacioObjeto


@dataclass
class DatosEspacioMundo:
    """Geometría transformada al marco de referencia global (Espacio del Mundo)."""
    matriz_model: np.ndarray             # (4, 4) matriz de modelo
    matriz_normal: np.ndarray            # (3, 3) inversa-transpuesta para normales
    vertices_homogeneos: np.ndarray      # (N, 4) coordenadas homogéneas en el mundo
    vertices_mundo: np.ndarray           # (N, 3) coordenadas cartesianas en el mundo
    normales_cara_mundo: np.ndarray      # (M, 3) normales unitarias de cara en el mundo
    centroides_cara_mundo: np.ndarray    # (M, 3) baricentros de cara en el mundo
    normales_vertice_mundo: np.ndarray   # (N, 3) normales unitarias de vértice en el mundo


def matriz_traslacion(tx: float, ty: float, tz: float) -> np.ndarray:
    """Matriz homogénea 4x4 de traslación."""
    return np.array([
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def matriz_escalado(sx: float, sy: float, sz: float) -> np.ndarray:
    """Matriz homogénea 4x4 de escalado."""
    return np.array([
        [sx,  0.0, 0.0, 0.0],
        [0.0, sy,  0.0, 0.0],
        [0.0, 0.0, sz,  0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def matriz_rotacion_x(angulo_rad: float) -> np.ndarray:
    """Matriz homogénea 4x4 de rotación alrededor del eje X."""
    c = math.cos(angulo_rad)
    s = math.sin(angulo_rad)
    return np.array([
        [1.0, 0.0,  0.0, 0.0],
        [0.0, c,   -s,   0.0],
        [0.0, s,    c,   0.0],
        [0.0, 0.0,  0.0, 1.0],
    ], dtype=np.float64)


def matriz_rotacion_y(angulo_rad: float) -> np.ndarray:
    """Matriz homogénea 4x4 de rotación alrededor del eje Y."""
    c = math.cos(angulo_rad)
    s = math.sin(angulo_rad)
    return np.array([
        [ c,   0.0, s,   0.0],
        [ 0.0, 1.0, 0.0, 0.0],
        [-s,   0.0, c,   0.0],
        [ 0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def matriz_rotacion_z(angulo_rad: float) -> np.ndarray:
    """Matriz homogénea 4x4 de rotación alrededor del eje Z."""
    c = math.cos(angulo_rad)
    s = math.sin(angulo_rad)
    return np.array([
        [c,   -s,   0.0, 0.0],
        [s,    c,   0.0, 0.0],
        [0.0,  0.0, 1.0, 0.0],
        [0.0,  0.0, 0.0, 1.0],
    ], dtype=np.float64)


def construir_matriz_modelo(
    posicion=(0.0, 0.0, 0.0),
    rotacion_rad=(0.0, 0.0, 0.0),
    escala=(1.0, 1.0, 1.0),
) -> np.ndarray:
    """
    Compone la matriz de transformación de Espacio del Objeto a Espacio del Mundo:
        M_model = T(tx, ty, tz) @ Rz(rz) @ Ry(ry) @ Rx(rx) @ S(sx, sy, sz)
    """
    m_s = matriz_escalado(*escala)
    m_rx = matriz_rotacion_x(rotacion_rad[0])
    m_ry = matriz_rotacion_y(rotacion_rad[1])
    m_rz = matriz_rotacion_z(rotacion_rad[2])
    m_t = matriz_traslacion(*posicion)

    return m_t @ m_rz @ m_ry @ m_rx @ m_s


def _normalizar_vectores(v: np.ndarray) -> np.ndarray:
    normas = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(normas > 1e-12, normas, 1.0)


def transformar_a_espacio_mundo(
    espacio_obj: DatosEspacioObjeto,
    posicion=(0.0, 0.0, 0.0),
    rotacion_rad=(0.0, 0.0, 0.0),
    escala=(1.0, 1.0, 1.0),
) -> DatosEspacioMundo:
    """
    Transforma los vértices y normales del Espacio del Objeto al Espacio del Mundo.
    """
    m_model = construir_matriz_modelo(posicion=posicion, rotacion_rad=rotacion_rad, escala=escala)

    # v_mundo = (M_model @ v_obj^T)^T = v_obj @ M_model^T
    v_hom_mundo = espacio_obj.vertices_homogeneos @ m_model.T
    v_mundo = v_hom_mundo[:, :3]

    # Para transformar vectores normales correctamente incluso ante escalado no uniforme:
    # M_normal = (M_model_3x3^{-1})^T
    sub_3x3 = m_model[:3, :3]
    m_normal = np.linalg.inv(sub_3x3).T

    normales_cara_mundo = _normalizar_vectores(espacio_obj.normales_cara @ m_normal.T)
    normales_vertice_mundo = _normalizar_vectores(espacio_obj.normales_vertice @ m_normal.T)

    # Centroides de cada cara en el mundo
    caras = espacio_obj.caras
    centroides_mundo = (v_mundo[caras[:, 0]] + v_mundo[caras[:, 1]] + v_mundo[caras[:, 2]]) / 3.0

    return DatosEspacioMundo(
        matriz_model=m_model,
        matriz_normal=m_normal,
        vertices_homogeneos=v_hom_mundo,
        vertices_mundo=v_mundo,
        normales_cara_mundo=normales_cara_mundo,
        centroides_cara_mundo=centroides_mundo,
        normales_vertice_mundo=normales_vertice_mundo,
    )
