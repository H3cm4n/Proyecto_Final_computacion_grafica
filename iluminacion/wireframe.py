"""
Modo 3a: Visualización del Wireframe (Malla de Alambre).

Traza las aristas proyectadas y recortadas del modelo 3D directamente en el
framebuffer usando nuestro trazador entero vectorizado. Diferencia las aristas
frontales de las traseras para brindar percepción clara de profundidad 3D, y
permite superponer la malla sobre cualquier modo de sombreado.
"""

import numpy as np
from pipeline.espacio_recorte import DatosEspacioRecorte
from rasterizador import crear_framebuffer_estudio, dibujar_segmentos_lote


def renderizar_wireframe(
    datos_recorte: DatosEspacioRecorte,
    ancho: int,
    alto: int,
    mostrar_ocultas_atenuadas: bool = True,
    color_frontal: tuple = (95, 225, 255),
    color_trasero: tuple = (42, 68, 95),
) -> np.ndarray:
    """
    Genera una imagen RGB con la visualización en malla de alambre (Wireframe) del modelo.
    """
    framebuffer = crear_framebuffer_estudio(ancho, alto)
    segmentos = datos_recorte.segmentos_pantalla
    es_frontal = datos_recorte.segmentos_es_frontal

    if segmentos.shape[0] == 0:
        return framebuffer

    # 1. Dibujar primero las aristas traseras en tono tenue para dar profundidad
    if mostrar_ocultas_atenuadas:
        dibujar_segmentos_lote(framebuffer, segmentos[~es_frontal], color_trasero)

    # 2. Dibujar encima las aristas frontales con trazo brillante
    dibujar_segmentos_lote(framebuffer, segmentos[es_frontal], color_frontal)

    return framebuffer


def superponer_wireframe(
    framebuffer: np.ndarray,
    datos_recorte: DatosEspacioRecorte,
    color_malla: tuple = (210, 242, 255),
) -> np.ndarray:
    """
    Dibuja las aristas frontales sobre un framebuffer previamente sombreado.
    """
    if datos_recorte.segmentos_pantalla.shape[0] == 0:
        return framebuffer

    seg_frontales = datos_recorte.segmentos_pantalla[datos_recorte.segmentos_es_frontal]
    dibujar_segmentos_lote(framebuffer, seg_frontales, color_malla)
    return framebuffer
