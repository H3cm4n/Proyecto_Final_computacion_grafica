"""
Modo 3b: Visualización del modelo bajo Iluminación Plana (Lambert).

Evalúa la ley del coseno de Lambert una única vez por cada cara triangular
empleando la normal geométrica de la cara (N_cara) y su baricentro (P_cara) en el
Espacio del Mundo:

    I_cara = I_a * k_a * C_obj + I_l * k_d * C_obj * max(0, N_cara · L)
"""

import numpy as np
from pipeline.espacio_recorte import DatosEspacioRecorte
from rasterizador import crear_framebuffer_estudio, rasterizar_visibilidad_zbuffer
from iluminacion import ParametrosIluminacion


def renderizar_plano_lambert(
    datos_recorte: DatosEspacioRecorte,
    parametros_luz: ParametrosIluminacion,
    ancho: int,
    alto: int,
    visibilidad=None,
) -> np.ndarray:
    """
    Renderiza el modelo aplicando iluminación Plana difusa de Lambert por cara.
    """
    framebuffer = crear_framebuffer_estudio(ancho, alto)
    if datos_recorte.tri_pantalla.shape[0] == 0:
        return framebuffer

    if visibilidad is None:
        visibilidad = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)

    if visibilidad.pix_idx.size == 0:
        return framebuffer

    pos_luz = np.asarray(parametros_luz.posicion_luz, dtype=np.float32)
    col_luz = np.asarray(parametros_luz.color_luz, dtype=np.float32)
    col_amb = np.asarray(parametros_luz.color_ambiente, dtype=np.float32)
    col_obj = np.asarray(parametros_luz.color_objeto, dtype=np.float32)

    vec_l = pos_luz[None, :] - datos_recorte.tri_centroide_mundo.astype(np.float32)
    norma_l = np.linalg.norm(vec_l, axis=1, keepdims=True)
    vec_l = vec_l / np.where(norma_l > 1e-12, norma_l, 1.0)

    norm_cara = datos_recorte.tri_norm_cara_mundo.astype(np.float32)
    n_dot_l = np.maximum(np.float32(0.0), np.sum(norm_cara * vec_l, axis=1))

    termino_ambiental = np.float32(parametros_luz.ka) * col_amb * col_obj
    termino_difuso = np.float32(parametros_luz.kd) * n_dot_l[:, None] * (col_luz * col_obj)[None, :]

    colores_cara = np.clip(termino_ambiental[None, :] + termino_difuso, 0.0, 1.0)
    colores_cara_u8 = (colores_cara * 255.0 + 0.5).astype(np.uint8)

    framebuffer.reshape(-1, 3)[visibilidad.pix_idx] = colores_cara_u8[visibilidad.tri_idx]
    return framebuffer
