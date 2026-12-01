"""
Modo 3c: Visualización del modelo bajo Iluminación y Sombreado de Gouraud.

1. Evalúa el modelo de iluminación (ambiental + difusa + especular) en cada uno
   de los 3 vértices de cada triángulo en el Espacio del Mundo.
2. Interpola baricéntricamente (con corrección de perspectiva) los colores
   calculados en los 3 vértices hacia cada píxel interior del triángulo.
"""

import numpy as np
from pipeline.espacio_recorte import DatosEspacioRecorte
from rasterizador import crear_framebuffer_estudio, rasterizar_visibilidad_zbuffer
from iluminacion import ParametrosIluminacion


def renderizar_gouraud(
    datos_recorte: DatosEspacioRecorte,
    parametros_luz: ParametrosIluminacion,
    posicion_camara: np.ndarray,
    ancho: int,
    alto: int,
    visibilidad=None,
) -> np.ndarray:
    """
    Renderiza el modelo evaluando la iluminación en los vértices e interpolando
    los colores resultantes por píxel (Sombreado de Gouraud).
    """
    framebuffer = crear_framebuffer_estudio(ancho, alto)
    if datos_recorte.tri_pantalla.shape[0] == 0:
        return framebuffer

    if visibilidad is None:
        visibilidad = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)

    if visibilidad.pix_idx.size == 0:
        return framebuffer

    pos_luz = np.asarray(parametros_luz.posicion_luz, dtype=np.float32)
    pos_cam = np.asarray(posicion_camara, dtype=np.float32)
    col_luz = np.asarray(parametros_luz.color_luz, dtype=np.float32)
    col_amb = np.asarray(parametros_luz.color_ambiente, dtype=np.float32)
    col_obj = np.asarray(parametros_luz.color_objeto, dtype=np.float32)
    col_spec = np.asarray(parametros_luz.color_especular, dtype=np.float32)

    p_vert = datos_recorte.tri_pos_mundo.astype(np.float32)
    n_vert = datos_recorte.tri_norm_vert_mundo.astype(np.float32)

    norma_n = np.linalg.norm(n_vert, axis=2, keepdims=True)
    n_vert = n_vert / np.where(norma_n > 1e-12, norma_n, 1.0)

    vec_l = pos_luz[None, None, :] - p_vert
    norma_l = np.linalg.norm(vec_l, axis=2, keepdims=True)
    vec_l = vec_l / np.where(norma_l > 1e-12, norma_l, 1.0)

    vec_v = pos_cam[None, None, :] - p_vert
    norma_v = np.linalg.norm(vec_v, axis=2, keepdims=True)
    vec_v = vec_v / np.where(norma_v > 1e-12, norma_v, 1.0)

    n_dot_l = np.sum(n_vert * vec_l, axis=2)
    difuso_factor = np.maximum(np.float32(0.0), n_dot_l)

    vec_r = np.float32(2.0) * n_dot_l[:, :, None] * n_vert - vec_l
    r_dot_v = np.maximum(np.float32(0.0), np.sum(vec_r * vec_v, axis=2))
    especular_factor = np.where(
        n_dot_l > 0.0,
        r_dot_v ** np.float32(parametros_luz.brillo_ns),
        np.float32(0.0),
    )

    comp_amb = (np.float32(parametros_luz.ka) * col_amb * col_obj)[None, None, :]
    comp_dif = np.float32(parametros_luz.kd) * difuso_factor[:, :, None] * (col_luz * col_obj)[None, None, :]
    comp_esp = np.float32(parametros_luz.ks) * especular_factor[:, :, None] * (col_luz * col_spec)[None, None, :]

    colores_vertices = np.clip(comp_amb + comp_dif + comp_esp, 0.0, 1.0)

    # Interpolación baricéntrica de colores por componente escalar contiguo
    tid = visibilidad.tri_idx
    a = visibilidad.alpha
    b = visibilidad.beta
    g = visibilidad.gamma

    c0 = np.ascontiguousarray(colores_vertices[:, 0])
    c1 = np.ascontiguousarray(colores_vertices[:, 1])
    c2 = np.ascontiguousarray(colores_vertices[:, 2])

    r = a * c0[:, 0][tid] + b * c1[:, 0][tid] + g * c2[:, 0][tid]
    gr = a * c0[:, 1][tid] + b * c1[:, 1][tid] + g * c2[:, 1][tid]
    bl = a * c0[:, 2][tid] + b * c1[:, 2][tid] + g * c2[:, 2][tid]

    fb_plano = framebuffer.reshape(-1, 3)
    fb_plano[visibilidad.pix_idx, 0] = (np.clip(r, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    fb_plano[visibilidad.pix_idx, 1] = (np.clip(gr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    fb_plano[visibilidad.pix_idx, 2] = (np.clip(bl, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return framebuffer
