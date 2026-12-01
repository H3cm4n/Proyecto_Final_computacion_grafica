"""
Etapa 2d del Pipeline de Renderizado: Espacio de Recorte (Clip Space),
División Perspectiva (NDC) y Transformación de Viewport (Pantalla).

Implementa:
  1. Matriz de proyección en perspectiva 4x4 (frustum simétrico por FOV vertical,
     relación de aspecto, plano cercano z_near y plano lejano z_far).
  2. Transformación de vértices del Espacio de la Cámara al Espacio de Recorte
     homogéneo (x_c, y_c, z_c, w_c).
  3. Evaluación del volumen canónico de recorte (-w_c <= x_c, y_c, z_c <= w_c),
     descarte trivial fuera del frustum, recorte geométrico de Sutherland-Hodgman
     contra el plano cercano (z_c + w_c >= 0) y descarte de caras traseras
     (back-face culling).
  4. División perspectiva hacia Coordenadas Normalizadas de Dispositivo (NDC) [-1, 1]^3
     y mapeo final al Viewport de píxeles (ancho x alto).
"""

from dataclasses import dataclass
import math
import numpy as np
from pipeline.espacio_objeto import DatosEspacioObjeto
from pipeline.espacio_mundo import DatosEspacioMundo
from pipeline.espacio_camara import DatosEspacioCamara


@dataclass
class ParametrosProyeccion:
    """Parámetros intrínsecos de proyección en perspectiva y dimensiones de pantalla."""
    fov_y_grados: float = 45.0
    ancho_viewport: int = 680
    alto_viewport: int = 560
    z_near: float = 0.20
    z_far: float = 50.0

    @property
    def aspecto(self) -> float:
        return float(self.ancho_viewport) / max(1.0, float(self.alto_viewport))


@dataclass
class DatosEspacioRecorte:
    """
    Resultado del Espacio de Recorte y proyección a pantalla para los triángulos
    y aristas que sobreviven al recorte del frustum.
    """
    matriz_proyeccion: np.ndarray       # (4, 4) matriz de proyección perspectiva
    vertices_clip: np.ndarray           # (N, 4) coordenadas homogéneas en clip space

    # Triángulos listos para rasterizar (K triángulos visibles tras recorte y culling)
    tri_pantalla: np.ndarray            # (K, 3, 2) coordenadas (x_px, y_px) por vértice del triángulo
    tri_ndc_z: np.ndarray               # (K, 3) profundidad normalizada z_depth en [0, 1]
    tri_inv_w: np.ndarray               # (K, 3) 1 / w_clip para interpolación perspectiva-correcta
    tri_pos_mundo: np.ndarray           # (K, 3, 3) posición 3D en el mundo de los 3 vértices
    tri_norm_vert_mundo: np.ndarray     # (K, 3, 3) normal de vértice en el mundo de los 3 vértices
    tri_norm_cara_mundo: np.ndarray     # (K, 3) normal de cara en el mundo
    tri_centroide_mundo: np.ndarray     # (K, 3) centroide de la cara en el mundo
    tri_indices_origen: np.ndarray      # (K,) índice de la cara original (para depuración/estadísticas)

    # Segmentos de aristas recortados en espacio de pantalla para modo Wireframe
    segmentos_pantalla: np.ndarray      # (S, 2, 2) puntos ((x0, y0), (x1, y1))
    segmentos_es_frontal: np.ndarray    # (S,) bool indicando si pertenece/mira al frente


def matriz_proyeccion_perspectiva(
    fov_y_rad: float,
    aspecto: float,
    z_near: float,
    z_far: float,
) -> np.ndarray:
    """
    Construye la matriz de proyección perspectiva 4x4 hacia coordenadas homogéneas
    de recorte (convención OpenGL donde NDC está en [-1, 1]^3 y w_clip = -z_cam).
    """
    f = 1.0 / math.tan(0.5 * fov_y_rad)
    inv_rango = 1.0 / (z_near - z_far)

    return np.array([
        [f / aspecto, 0.0, 0.0,                           0.0],
        [0.0,         f,   0.0,                           0.0],
        [0.0,         0.0, (z_far + z_near) * inv_rango,  (2.0 * z_far * z_near) * inv_rango],
        [0.0,         0.0, -1.0,                          0.0],
    ], dtype=np.float64)


def _recortar_poligono_plano_cercano(v_clip, pos_mundo, norm_mundo):
    """
    Recorta un triángulo (3 vértices) contra el semiespacio cercano del volumen
    de recorte: z_c + w_c >= 0 (con margen mínimo w_c >= 1e-4) mediante el
    algoritmo de Sutherland-Hodgman en coordenadas homogéneas.

    Retorna una lista de tuplas (v_clip_4, pos_3, norm_3) del polígono resultante.
    """
    poligono = [
        (v_clip[i], pos_mundo[i], norm_mundo[i])
        for i in range(3)
    ]

    # Distancia con signo al plano cercano en espacio clip: d = z_c + w_c
    salida = []
    num = len(poligono)
    for i in range(num):
        c_act, p_act, n_act = poligono[i]
        c_ant, p_ant, n_ant = poligono[i - 1]

        d_act = c_act[2] + c_act[3]
        d_ant = c_ant[2] + c_ant[3]

        adentro_act = d_act >= 0.0 and c_act[3] > 1e-5
        adentro_ant = d_ant >= 0.0 and c_ant[3] > 1e-5

        if adentro_act:
            if not adentro_ant:
                denom = d_ant - d_act
                t = d_ant / denom if abs(denom) > 1e-12 else 0.0
                t = max(0.0, min(1.0, t))
                c_int = c_ant + t * (c_act - c_ant)
                p_int = p_ant + t * (p_act - p_ant)
                n_int = n_ant + t * (n_act - n_ant)
                salida.append((c_int, p_int, n_int))
            salida.append((c_act, p_act, n_act))
        elif adentro_ant:
            denom = d_ant - d_act
            t = d_ant / denom if abs(denom) > 1e-12 else 0.0
            t = max(0.0, min(1.0, t))
            c_int = c_ant + t * (c_act - c_ant)
            p_int = p_ant + t * (p_act - p_ant)
            n_int = n_ant + t * (n_act - n_ant)
            salida.append((c_int, p_int, n_int))

    return salida


def _clip_a_pantalla(v_clip_tri: np.ndarray, ancho: int, alto: int):
    """
    Aplica división perspectiva (Clip -> NDC) y transformación de Viewport (NDC -> Píxeles)
    sobre un arreglo (..., 4) de coordenadas homogéneas de recorte.
    """
    w = np.maximum(v_clip_tri[..., 3], 1e-6)
    inv_w = 1.0 / w
    ndc_x = v_clip_tri[..., 0] * inv_w
    ndc_y = v_clip_tri[..., 1] * inv_w
    ndc_z = v_clip_tri[..., 2] * inv_w

    px_x = (ndc_x + 1.0) * 0.5 * (ancho - 1)
    px_y = (1.0 - ndc_y) * 0.5 * (alto - 1)
    z_depth = (ndc_z + 1.0) * 0.5

    pantalla = np.stack((px_x, px_y), axis=-1)
    return pantalla, z_depth, inv_w


def transformar_a_espacio_recorte(
    espacio_obj: DatosEspacioObjeto,
    espacio_mundo: DatosEspacioMundo,
    espacio_camara: DatosEspacioCamara,
    proyeccion: ParametrosProyeccion,
    descartar_caras_traseras: bool = True,
    proyectar_aristas: bool = True,
) -> DatosEspacioRecorte:
    """
    Transforma los vértices del Espacio de la Cámara al Espacio de Recorte,
    realiza las pruebas contra las 6 fronteras del frustum canónico, recorta
    contra el plano cercano si es necesario, aplica división perspectiva (NDC)
    y mapea al viewport de pantalla.
    """
    fov_rad = math.radians(proyeccion.fov_y_grados)
    m_proj = matriz_proyeccion_perspectiva(
        fov_y_rad=fov_rad,
        aspecto=proyeccion.aspecto,
        z_near=proyeccion.z_near,
        z_far=proyeccion.z_far,
    )

    # 1. Transformación al Espacio de Recorte homogéneo: v_clip = (x_c, y_c, z_c, w_c)
    v_clip = espacio_camara.vertices_homogeneos @ m_proj.T

    caras = espacio_obj.caras
    num_caras = caras.shape[0]
    tri_clip = v_clip[caras]  # (M, 3, 4)

    x_c = tri_clip[:, :, 0]
    y_c = tri_clip[:, :, 1]
    z_c = tri_clip[:, :, 2]
    w_c = tri_clip[:, :, 3]

    # 2. Descarte trivial en el Espacio de Recorte contra los 6 planos del frustum:
    # Un triángulo está completamente fuera si sus 3 vértices violan el mismo plano.
    fuera_izq = np.all(x_c < -w_c, axis=1)
    fuera_der = np.all(x_c > w_c, axis=1)
    fuera_abajo = np.all(y_c < -w_c, axis=1)
    fuera_arriba = np.all(y_c > w_c, axis=1)
    fuera_near = np.all(z_c < -w_c, axis=1) | np.all(w_c <= 1e-5, axis=1)
    fuera_far = np.all(z_c > w_c, axis=1)

    candidatos = ~(fuera_izq | fuera_der | fuera_abajo | fuera_arriba | fuera_near | fuera_far)

    # 3. Back-face culling opcional en Espacio del Mundo respecto al ojo de la cámara
    if descartar_caras_traseras:
        vec_vista = espacio_camara.posicion_camara[None, :] - espacio_mundo.centroides_cara_mundo
        mirando_frente = np.einsum("ij,ij->i", espacio_mundo.normales_cara_mundo, vec_vista) > 0.0
        candidatos = candidatos & mirando_frente
    else:
        mirando_frente = np.ones(num_caras, dtype=bool)

    idx_candidatos = np.nonzero(candidatos)[0]

    # Separar triángulos completamente delante del plano cercano (ruta rápida vectorizada)
    # de aquellos que cruzan parcialmente el plano cercano (Sutherland-Hodgman).
    clip_cand = tri_clip[idx_candidatos]
    cruza_near = np.any((clip_cand[:, :, 2] + clip_cand[:, :, 3]) < 0.0, axis=1) | np.any(
        clip_cand[:, :, 3] <= 1e-5, axis=1
    )

    idx_directos = idx_candidatos[~cruza_near]
    idx_recortar = idx_candidatos[cruza_near]

    ancho = proyeccion.ancho_viewport
    alto = proyeccion.alto_viewport

    # Ruta rápida sin copias extra cuando ningún triángulo cruza el plano cercano
    if idx_recortar.size == 0 and idx_directos.size > 0:
        caras_dir = caras[idx_directos]
        clip_dir = v_clip[caras_dir]
        tri_pantalla, tri_ndc_z, tri_inv_w = _clip_a_pantalla(clip_dir, ancho, alto)
        tri_pos_mundo = espacio_mundo.vertices_mundo[caras_dir]
        tri_norm_vert = espacio_mundo.normales_vertice_mundo[caras_dir]
        tri_norm_cara = espacio_mundo.normales_cara_mundo[idx_directos]
        tri_centroide = espacio_mundo.centroides_cara_mundo[idx_directos]
        tri_origen = idx_directos
    else:
        listas_pantalla = []
        listas_z = []
        listas_inv_w = []
        listas_pos_mundo = []
        listas_norm_vert = []
        listas_norm_cara = []
        listas_centroide = []
        listas_origen = []

        if idx_directos.size > 0:
            caras_dir = caras[idx_directos]
            clip_dir = v_clip[caras_dir]
            pant_dir, z_dir, invw_dir = _clip_a_pantalla(clip_dir, ancho, alto)

            listas_pantalla.append(pant_dir)
            listas_z.append(z_dir)
            listas_inv_w.append(invw_dir)
            listas_pos_mundo.append(espacio_mundo.vertices_mundo[caras_dir])
            listas_norm_vert.append(espacio_mundo.normales_vertice_mundo[caras_dir])
            listas_norm_cara.append(espacio_mundo.normales_cara_mundo[idx_directos])
            listas_centroide.append(espacio_mundo.centroides_cara_mundo[idx_directos])
            listas_origen.append(idx_directos)

        # Recorte exacto de Sutherland-Hodgman para triángulos que intersectan el plano cercano
        if idx_recortar.size > 0:
            for idx_f in idx_recortar:
                f_verts = caras[idx_f]
                poligono = _recortar_poligono_plano_cercano(
                    v_clip[f_verts],
                    espacio_mundo.vertices_mundo[f_verts],
                    espacio_mundo.normales_vertice_mundo[f_verts],
                )
                if len(poligono) < 3:
                    continue
                c0, p0, n0 = poligono[0]
                for k in range(1, len(poligono) - 1):
                    c1, p1, n1 = poligono[k]
                    c2, p2, n2 = poligono[k + 1]
                    tri_c = np.array([[c0, c1, c2]], dtype=np.float64)
                    pant_t, z_t, invw_t = _clip_a_pantalla(tri_c, ancho, alto)

                    listas_pantalla.append(pant_t)
                    listas_z.append(z_t)
                    listas_inv_w.append(invw_t)
                    listas_pos_mundo.append(np.array([[p0, p1, p2]], dtype=np.float64))
                    n_arr = np.array([[n0, n1, n2]], dtype=np.float64)
                    normas = np.linalg.norm(n_arr, axis=2, keepdims=True)
                    n_arr = n_arr / np.where(normas > 1e-12, normas, 1.0)
                    listas_norm_vert.append(n_arr)
                    listas_norm_cara.append(espacio_mundo.normales_cara_mundo[idx_f : idx_f + 1])
                    listas_centroide.append(espacio_mundo.centroides_cara_mundo[idx_f : idx_f + 1])
                    listas_origen.append(np.array([idx_f], dtype=np.int32))

        if listas_pantalla:
            tri_pantalla = np.concatenate(listas_pantalla, axis=0)
            tri_ndc_z = np.concatenate(listas_z, axis=0)
            tri_inv_w = np.concatenate(listas_inv_w, axis=0)
            tri_pos_mundo = np.concatenate(listas_pos_mundo, axis=0)
            tri_norm_vert = np.concatenate(listas_norm_vert, axis=0)
            tri_norm_cara = np.concatenate(listas_norm_cara, axis=0)
            tri_centroide = np.concatenate(listas_centroide, axis=0)
            tri_origen = np.concatenate(listas_origen, axis=0)
        else:
            tri_pantalla = np.zeros((0, 3, 2), dtype=np.float64)
            tri_ndc_z = np.zeros((0, 3), dtype=np.float64)
            tri_inv_w = np.zeros((0, 3), dtype=np.float64)
            tri_pos_mundo = np.zeros((0, 3, 3), dtype=np.float64)
            tri_norm_vert = np.zeros((0, 3, 3), dtype=np.float64)
            tri_norm_cara = np.zeros((0, 3), dtype=np.float64)
            tri_centroide = np.zeros((0, 3), dtype=np.float64)
            tri_origen = np.zeros((0,), dtype=np.int32)

    # 4. Proyección y recorte cercano en Espacio de Recorte para aristas (Wireframe)
    if proyectar_aristas:
        aristas = espacio_obj.aristas
        a0_clip = v_clip[aristas[:, 0]].copy()
        a1_clip = v_clip[aristas[:, 1]].copy()
        d0 = a0_clip[:, 2] + a0_clip[:, 3]
        d1 = a1_clip[:, 2] + a1_clip[:, 3]

        alguno_visible = (d0 >= 0.0) | (d1 >= 0.0)

        cruza_0 = alguno_visible & (d0 < 0.0) & (d1 >= 0.0)
        if np.any(cruza_0):
            t0 = (d0[cruza_0] / (d0[cruza_0] - d1[cruza_0]))[:, None]
            a0_clip[cruza_0] = a0_clip[cruza_0] + t0 * (a1_clip[cruza_0] - a0_clip[cruza_0])

        cruza_1 = alguno_visible & (d1 < 0.0) & (d0 >= 0.0)
        if np.any(cruza_1):
            t1 = (d0[cruza_1] / (d0[cruza_1] - d1[cruza_1]))[:, None]
            a1_clip[cruza_1] = a0_clip[cruza_1] + t1 * (a1_clip[cruza_1] - a0_clip[cruza_1])

        vis_ambos = alguno_visible & (a0_clip[:, 3] > 1e-5) & (a1_clip[:, 3] > 1e-5)
        fuera_seg = (
            ((a0_clip[:, 0] < -a0_clip[:, 3]) & (a1_clip[:, 0] < -a1_clip[:, 3]))
            | ((a0_clip[:, 0] > a0_clip[:, 3]) & (a1_clip[:, 0] > a1_clip[:, 3]))
            | ((a0_clip[:, 1] < -a0_clip[:, 3]) & (a1_clip[:, 1] < -a1_clip[:, 3]))
            | ((a0_clip[:, 1] > a0_clip[:, 3]) & (a1_clip[:, 1] > a1_clip[:, 3]))
        )
        mask_seg = vis_ambos & (~fuera_seg)

        if np.any(mask_seg):
            seg_clip = np.stack((a0_clip[mask_seg], a1_clip[mask_seg]), axis=1)
            segmentos_pantalla, _, _ = _clip_a_pantalla(seg_clip, ancho, alto)

            aristas_vis = aristas[mask_seg]
            punto_medio = 0.5 * (
                espacio_mundo.vertices_mundo[aristas_vis[:, 0]]
                + espacio_mundo.vertices_mundo[aristas_vis[:, 1]]
            )
            normal_media = (
                espacio_mundo.normales_vertice_mundo[aristas_vis[:, 0]]
                + espacio_mundo.normales_vertice_mundo[aristas_vis[:, 1]]
            )
            vec_ojo = espacio_camara.posicion_camara[None, :] - punto_medio
            segmentos_es_frontal = np.einsum("ij,ij->i", normal_media, vec_ojo) >= 0.0
        else:
            segmentos_pantalla = np.zeros((0, 2, 2), dtype=np.float64)
            segmentos_es_frontal = np.zeros((0,), dtype=bool)
    else:
        segmentos_pantalla = np.zeros((0, 2, 2), dtype=np.float64)
        segmentos_es_frontal = np.zeros((0,), dtype=bool)

    return DatosEspacioRecorte(
        matriz_proyeccion=m_proj,
        vertices_clip=v_clip,
        tri_pantalla=tri_pantalla,
        tri_ndc_z=tri_ndc_z,
        tri_inv_w=tri_inv_w,
        tri_pos_mundo=tri_pos_mundo,
        tri_norm_vert_mundo=tri_norm_vert,
        tri_norm_cara_mundo=tri_norm_cara,
        tri_centroide_mundo=tri_centroide,
        tri_indices_origen=tri_origen,
        segmentos_pantalla=segmentos_pantalla,
        segmentos_es_frontal=segmentos_es_frontal,
    )
