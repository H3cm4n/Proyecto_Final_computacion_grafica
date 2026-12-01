"""
Rasterizador por software desde cero (sin librerías de graficación 3D).

Implementa:
  - Generación de framebuffer RGB con degradado de estudio.
  - Trazado vectorizado por lotes de segmentos 2D (algoritmo incremental DDA entero)
    para visualización rápida en modo Wireframe.
  - Rasterización por barrido de líneas (scanline spans) + coordenadas baricéntricas
    con corrección de perspectiva (1/w) + Z-buffer exacto para ocultamiento de superficies.
  - Modo de silueta en color base cuando todos los modelos de iluminación están desactivados.
"""

from dataclasses import dataclass
import numpy as np
from pipeline.espacio_recorte import DatosEspacioRecorte


@dataclass
class BufferVisibilidad:
    """
    Resultado del paso geométrico de rasterización con Z-buffer para los píxeles
    visibles cubiertos por el modelo 3D en pantalla.
    """
    pix_idx: np.ndarray     # (P,) índice lineal plano (y * ancho + x) en el framebuffer
    ys: np.ndarray          # (P,) fila entera de cada píxel visible
    xs: np.ndarray          # (P,) columna entera de cada píxel visible
    tri_idx: np.ndarray     # (P,) índice del triángulo visible en cada píxel
    alpha: np.ndarray       # (P,) peso baricéntrico perspectiva-correcto del vértice 0
    beta: np.ndarray        # (P,) peso baricéntrico perspectiva-correcto del vértice 1
    gamma: np.ndarray       # (P,) peso baricéntrico perspectiva-correcto del vértice 2


_CACHE_FONDO = {}


def crear_framebuffer_estudio(ancho: int, alto: int) -> np.ndarray:
    """
    Devuelve una copia fresca de un framebuffer RGB uint8 (alto, ancho, 3) con un
    sutil degradado vertical oscuro para resaltar los modelos de iluminación.
    """
    clave = (ancho, alto)
    if clave not in _CACHE_FONDO:
        t = np.linspace(0.0, 1.0, alto, dtype=np.float32)[:, None]
        arriba = np.array([15.0, 20.0, 30.0], dtype=np.float32)
        abajo = np.array([29.0, 38.0, 54.0], dtype=np.float32)
        fila_colores = (1.0 - t) * arriba + t * abajo
        fondo = np.broadcast_to(fila_colores[:, None, :], (alto, ancho, 3)).astype(np.uint8).copy()
        _CACHE_FONDO[clave] = fondo

    return _CACHE_FONDO[clave].copy()


def dibujar_segmentos_lote(
    framebuffer: np.ndarray,
    segmentos: np.ndarray,
    color_rgb: tuple,
):
    """
    Traza un conjunto (S, 2, 2) de segmentos de línea 2D sobre el framebuffer
    mediante interpolación incremental entera vectorizada (DDA / Bresenham por lotes).
    """
    if segmentos.shape[0] == 0:
        return

    alto, ancho, _ = framebuffer.shape
    x0 = segmentos[:, 0, 0].astype(np.float32)
    y0 = segmentos[:, 0, 1].astype(np.float32)
    x1 = segmentos[:, 1, 0].astype(np.float32)
    y1 = segmentos[:, 1, 1].astype(np.float32)

    fuera = (
        ((x0 < 0) & (x1 < 0))
        | ((x0 >= ancho) & (x1 >= ancho))
        | ((y0 < 0) & (y1 < 0))
        | ((y0 >= alto) & (y1 >= alto))
    )
    if np.all(fuera):
        return

    vis = ~fuera
    x0, y0, x1, y1 = x0[vis], y0[vis], x1[vis], y1[vis]
    dx = x1 - x0
    dy = y1 - y0

    max_muestras = (ancho + alto) * 2
    pasos = np.minimum(
        np.maximum(np.abs(dx), np.abs(dy)).astype(np.int32) + 1,
        max_muestras,
    )
    total_pts = int(pasos.sum())
    if total_pts == 0:
        return

    offsets = np.cumsum(pasos) - pasos
    seg_idx = np.repeat(np.arange(len(pasos), dtype=np.int32), pasos)
    k = np.arange(total_pts, dtype=np.int32) - offsets[seg_idx]

    denom = np.maximum(1, pasos - 1).astype(np.float32)
    t = k.astype(np.float32) / denom[seg_idx]

    xs = np.rint(x0[seg_idx] + dx[seg_idx] * t).astype(np.int32)
    ys = np.rint(y0[seg_idx] + dy[seg_idx] * t).astype(np.int32)

    adentro = (xs >= 0) & (xs < ancho) & (ys >= 0) & (ys < alto)
    if np.any(adentro):
        pix = ys[adentro] * ancho + xs[adentro]
        framebuffer.reshape(-1, 3)[pix] = color_rgb


def dibujar_linea(
    framebuffer: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color_rgb: tuple,
):
    """Traza un único segmento 2D apoyándose en la rutina entera vectorizada."""
    seg = np.array([[[x0, y0], [x1, y1]]], dtype=np.float32)
    dibujar_segmentos_lote(framebuffer, seg, color_rgb)


def rasterizar_visibilidad_zbuffer(
    datos_recorte: DatosEspacioRecorte,
    ancho: int,
    alto: int,
) -> BufferVisibilidad:
    """
    Rasteriza todos los triángulos proyectados usando barrido por líneas horizontales
    (scanline spans), algoritmo Z-buffer por píxel y corrección perspectiva (1/w)
    de coordenadas baricéntricas (alpha, beta, gamma).
    """
    vacio = lambda: BufferVisibilidad(
        pix_idx=np.zeros((0,), dtype=np.int32),
        ys=np.zeros((0,), dtype=np.int32),
        xs=np.zeros((0,), dtype=np.int32),
        tri_idx=np.zeros((0,), dtype=np.int32),
        alpha=np.zeros((0,), dtype=np.float32),
        beta=np.zeros((0,), dtype=np.float32),
        gamma=np.zeros((0,), dtype=np.float32),
    )

    if datos_recorte.tri_pantalla.shape[0] == 0:
        return vacio()

    pts = datos_recorte.tri_pantalla.astype(np.float32)
    x0, y0 = pts[:, 0, 0], pts[:, 0, 1]
    x1, y1 = pts[:, 1, 0], pts[:, 1, 1]
    x2, y2 = pts[:, 2, 0], pts[:, 2, 1]

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)

    y_min = np.maximum(0, np.ceil(np.minimum(np.minimum(y0, y1), y2) - 1e-4).astype(np.int32))
    y_max = np.minimum(alto - 1, np.floor(np.maximum(np.maximum(y0, y1), y2) + 1e-4).astype(np.int32))
    alto_tri = np.where(np.abs(denom) > 1e-6, np.maximum(0, y_max - y_min + 1), 0)

    tris_validos = np.nonzero(alto_tri > 0)[0].astype(np.int32)
    if tris_validos.size == 0:
        return vacio()

    bh_v = alto_tri[tris_validos]
    num_filas = int(bh_v.sum())
    off_y = np.cumsum(bh_v) - bh_v
    rep_y = np.repeat(np.arange(tris_validos.size, dtype=np.int32), bh_v)
    tid_fila = tris_validos[rep_y]
    ys_fila = y_min[tid_fila] + (np.arange(num_filas, dtype=np.int32) - off_y[rep_y])
    yf = ys_fila.astype(np.float32)

    xa, ya = x0[tid_fila], y0[tid_fila]
    xb, yb = x1[tid_fila], y1[tid_fila]
    xc, yc = x2[tid_fila], y2[tid_fila]

    x_izq = np.full(num_filas, 1e9, dtype=np.float32)
    x_der = np.full(num_filas, -1e9, dtype=np.float32)

    for px, py, qx, qy in ((xa, ya, xb, yb), (xb, yb, xc, yc), (xc, yc, xa, ya)):
        cruza = ((py - 1e-4 <= yf) & (yf <= qy + 1e-4)) | ((qy - 1e-4 <= yf) & (yf <= py + 1e-4))
        dy = qy - py
        xi = px + np.clip((yf - py) / np.where(np.abs(dy) > 1e-6, dy, 1.0), 0.0, 1.0) * (qx - px)
        x_izq = np.where(cruza & (xi < x_izq), xi, x_izq)
        x_der = np.where(cruza & (xi > x_der), xi, x_der)

    xs_min = np.maximum(0, np.ceil(x_izq - 1e-4).astype(np.int32))
    xs_max = np.minimum(ancho - 1, np.floor(x_der + 1e-4).astype(np.int32))
    ancho_span = np.maximum(0, xs_max - xs_min + 1)

    filas_activas = np.nonzero(ancho_span > 0)[0].astype(np.int32)
    if filas_activas.size == 0:
        return vacio()

    sw = ancho_span[filas_activas]
    num_pix = int(sw.sum())
    off_x = np.cumsum(sw) - sw
    rep_x = np.repeat(np.arange(filas_activas.size, dtype=np.int32), sw)
    id_fila_act = filas_activas[rep_x]
    k_x = np.arange(num_pix, dtype=np.int32) - off_x[rep_x]

    xs = xs_min[id_fila_act] + k_x
    ys = ys_fila[id_fila_act]
    tid = tid_fila[id_fila_act]

    inv_d = 1.0 / np.where(np.abs(denom) > 1e-6, denom, 1.0)
    a0 = (y1 - y2) * inv_d
    b0 = (x2 - x1) * inv_d
    a1 = (y2 - y0) * inv_d
    b1 = (x0 - x2) * inv_d

    t_fa = tid_fila[filas_activas]
    dx_ini = xs_min[filas_activas].astype(np.float32) - x2[t_fa]
    dy_ini = ys_fila[filas_activas].astype(np.float32) - y2[t_fa]

    w0_ini = a0[t_fa] * dx_ini + b0[t_fa] * dy_ini
    w1_ini = a1[t_fa] * dx_ini + b1[t_fa] * dy_ini
    dw0_dx = a0[t_fa]
    dw1_dx = a1[t_fa]

    kf = k_x.astype(np.float32)
    w0 = np.clip(w0_ini[rep_x] + kf * dw0_dx[rep_x], 0.0, 1.0)
    w1 = np.clip(w1_ini[rep_x] + kf * dw1_dx[rep_x], 0.0, 1.0)

    tz = datos_recorte.tri_ndc_z.astype(np.float32)
    tz_fa = tz[t_fa]
    z_ini = w0_ini * tz_fa[:, 0] + w1_ini * tz_fa[:, 1] + (1.0 - w0_ini - w1_ini) * tz_fa[:, 2]
    dz_dx = dw0_dx * (tz_fa[:, 0] - tz_fa[:, 2]) + dw1_dx * (tz_fa[:, 1] - tz_fa[:, 2])
    z_frag = z_ini[rep_x] + kf * dz_dx[rep_x]

    # Z-buffer acotado a la caja envolvente global del objeto en pantalla (ahorra 5x memoria)
    gx_min = int(xs.min())
    gx_ancho = int(xs.max()) - gx_min + 1
    gy_min = int(ys.min())
    gy_alto = int(ys.max()) - gy_min + 1

    pix_local = (ys - gy_min) * gx_ancho + (xs - gx_min)
    z_buffer = np.full(gy_alto * gx_ancho, np.inf, dtype=np.float32)
    np.minimum.at(z_buffer, pix_local, z_frag)
    ganadores = z_frag <= z_buffer[pix_local]

    ys_vis = ys[ganadores]
    xs_vis = xs[ganadores]
    pix_vis = ys_vis * ancho + xs_vis
    tid_vis = tid[ganadores]
    w0_vis = w0[ganadores]
    w1_vis = w1[ganadores]
    w2_vis = np.maximum(np.float32(0.0), np.float32(1.0) - w0_vis - w1_vis)

    # Corrección de perspectiva usando 1 / w_clip
    inv_w = datos_recorte.tri_inv_w.astype(np.float32)
    iw0 = inv_w[:, 0].copy()[tid_vis]
    iw1 = inv_w[:, 1].copy()[tid_vis]
    iw2 = inv_w[:, 2].copy()[tid_vis]

    q0 = w0_vis * iw0
    q1 = w1_vis * iw1
    q2 = w2_vis * iw2
    inv_q = np.float32(1.0) / np.maximum(q0 + q1 + q2, np.float32(1e-12))

    alpha = q0 * inv_q
    beta = q1 * inv_q
    gamma = np.maximum(np.float32(0.0), np.float32(1.0) - alpha - beta)

    return BufferVisibilidad(
        pix_idx=pix_vis,
        ys=ys_vis,
        xs=xs_vis,
        tri_idx=tid_vis,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )


def renderizar_color_base_sin_luz(
    datos_recorte: DatosEspacioRecorte,
    color_objeto_rgb: tuple,
    ancho: int,
    alto: int,
    visibilidad=None,
) -> np.ndarray:
    """
    Renderiza la silueta sólida 3D del objeto en su color base uniforme sin aplicar
    ningún modelo de iluminación (cuando el usuario desactiva todos los modos).
    """
    framebuffer = crear_framebuffer_estudio(ancho, alto)
    if datos_recorte.tri_pantalla.shape[0] == 0:
        return framebuffer

    if visibilidad is None:
        visibilidad = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)

    if visibilidad.pix_idx.size > 0:
        col_u8 = tuple(int(round(max(0.0, min(1.0, c)) * 185.0)) for c in color_objeto_rgb)
        framebuffer.reshape(-1, 3)[visibilidad.pix_idx] = col_u8

    return framebuffer
