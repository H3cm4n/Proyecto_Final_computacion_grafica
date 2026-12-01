"""
Modo 3d: Visualización del modelo bajo Iluminación y Sombreado de Phong.

Interpola las normales de vértice (N_0, N_1, N_2) y las posiciones 3D (P_0, P_1, P_2)
a través de cada píxel (x, y) del triángulo, renormalizando N(x, y) en cada fragmento:

    N(x, y) = normalize(alpha * N_0 + beta * N_1 + gamma * N_2)
    P(x, y) = alpha * P_0 + beta * P_1 + gamma * P_2

Luego evalúa por píxel el vector de reflexión especular exacta de Phong:

    L = normalize(P_luz - P)
    V = normalize(P_cam - P)
    R = 2 * (N · L) * N - L
    I_Phong = I_a * k_a * C_obj + I_l * [k_d * (N · L)_+ * C_obj + k_s * (R · V)_+^ns * C_spec]
"""

import numpy as np
from pipeline.espacio_recorte import DatosEspacioRecorte
from rasterizador import crear_framebuffer_estudio, rasterizar_visibilidad_zbuffer
from iluminacion import ParametrosIluminacion


def renderizar_phong(
    datos_recorte: DatosEspacioRecorte,
    parametros_luz: ParametrosIluminacion,
    posicion_camara: np.ndarray,
    ancho: int,
    alto: int,
    visibilidad=None,
) -> np.ndarray:
    """
    Renderiza el modelo con interpolación de normales por píxel y modelo de
    reflexión especular de Phong (R · V)^ns.
    """
    framebuffer = crear_framebuffer_estudio(ancho, alto)
    if datos_recorte.tri_pantalla.shape[0] == 0:
        return framebuffer

    if visibilidad is None:
        visibilidad = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)

    if visibilidad.pix_idx.size == 0:
        return framebuffer

    tid = visibilidad.tri_idx
    a = visibilidad.alpha
    b = visibilidad.beta
    g = visibilidad.gamma

    p = datos_recorte.tri_pos_mundo.astype(np.float32)
    n = datos_recorte.tri_norm_vert_mundo.astype(np.float32)

    # 1. Interpolación baricéntrica por píxel (estructura de arreglos 1D contiguos)
    px = a * p[:, 0, 0].copy()[tid] + b * p[:, 1, 0].copy()[tid] + g * p[:, 2, 0].copy()[tid]
    py = a * p[:, 0, 1].copy()[tid] + b * p[:, 1, 1].copy()[tid] + g * p[:, 2, 1].copy()[tid]
    pz = a * p[:, 0, 2].copy()[tid] + b * p[:, 1, 2].copy()[tid] + g * p[:, 2, 2].copy()[tid]

    nx = a * n[:, 0, 0].copy()[tid] + b * n[:, 1, 0].copy()[tid] + g * n[:, 2, 0].copy()[tid]
    ny = a * n[:, 0, 1].copy()[tid] + b * n[:, 1, 1].copy()[tid] + g * n[:, 2, 1].copy()[tid]
    nz = a * n[:, 0, 2].copy()[tid] + b * n[:, 1, 2].copy()[tid] + g * n[:, 2, 2].copy()[tid]

    inv_n = np.float32(1.0) / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, np.float32(1e-12)))
    nx *= inv_n
    ny *= inv_n
    nz *= inv_n

    # 2. Vectores unitarios de luz L y de observador V en cada píxel
    lx = np.float32(parametros_luz.posicion_luz[0]) - px
    ly = np.float32(parametros_luz.posicion_luz[1]) - py
    lz = np.float32(parametros_luz.posicion_luz[2]) - pz
    inv_l = np.float32(1.0) / np.sqrt(np.maximum(lx * lx + ly * ly + lz * lz, np.float32(1e-12)))
    lx *= inv_l
    ly *= inv_l
    lz *= inv_l

    vx = np.float32(posicion_camara[0]) - px
    vy = np.float32(posicion_camara[1]) - py
    vz = np.float32(posicion_camara[2]) - pz
    inv_v = np.float32(1.0) / np.sqrt(np.maximum(vx * vx + vy * vy + vz * vz, np.float32(1e-12)))
    vx *= inv_v
    vy *= inv_v
    vz *= inv_v

    # 3. Evaluación del vector de reflexión R = 2(N·L)N - L y término (R·V)^ns
    n_dot_l = nx * lx + ny * ly + nz * lz
    difuso = np.maximum(np.float32(0.0), n_dot_l)

    dos_ndl = np.float32(2.0) * n_dot_l
    r_dot_v = (dos_ndl * nx - lx) * vx + (dos_ndl * ny - ly) * vy + (dos_ndl * nz - lz) * vz

    especular = np.zeros_like(difuso)
    mask_spec = (n_dot_l > 0.0) & (r_dot_v > 0.03)
    if np.any(mask_spec):
        especular[mask_spec] = r_dot_v[mask_spec] ** np.float32(parametros_luz.brillo_ns)

    ka = np.float32(parametros_luz.ka)
    kd = np.float32(parametros_luz.kd)
    ks = np.float32(parametros_luz.ks)

    amb_r = ka * np.float32(parametros_luz.color_ambiente[0] * parametros_luz.color_objeto[0])
    amb_g = ka * np.float32(parametros_luz.color_ambiente[1] * parametros_luz.color_objeto[1])
    amb_b = ka * np.float32(parametros_luz.color_ambiente[2] * parametros_luz.color_objeto[2])

    dif_r = kd * np.float32(parametros_luz.color_luz[0] * parametros_luz.color_objeto[0])
    dif_g = kd * np.float32(parametros_luz.color_luz[1] * parametros_luz.color_objeto[1])
    dif_b = kd * np.float32(parametros_luz.color_luz[2] * parametros_luz.color_objeto[2])

    esp_r = ks * np.float32(parametros_luz.color_luz[0] * parametros_luz.color_especular[0])
    esp_g = ks * np.float32(parametros_luz.color_luz[1] * parametros_luz.color_especular[1])
    esp_b = ks * np.float32(parametros_luz.color_luz[2] * parametros_luz.color_especular[2])

    fb_plano = framebuffer.reshape(-1, 3)
    pidx = visibilidad.pix_idx
    fb_plano[pidx, 0] = (np.clip(amb_r + difuso * dif_r + especular * esp_r, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    fb_plano[pidx, 1] = (np.clip(amb_g + difuso * dif_g + especular * esp_g, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    fb_plano[pidx, 2] = (np.clip(amb_b + difuso * dif_b + especular * esp_b, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return framebuffer
