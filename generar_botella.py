"""
Generador procedural del modelo 3D 'simple' en formato Wavefront .obj:
Una botella de agua de uso diario (botella reutilizable / ergonómica con tapa).

El archivo generado utiliza únicamente directivas elementales de un .obj simple:
  - Comentarios '#'
  - Vértices 'v x y z'
  - Caras triangulares 'f i j k' (índices base 1)
"""

import math
import os


def perfil_botella():
    """
    Define el perfil (altura y, radio base r, tipo_seccion) de una botella de agua
    de uso diario centrada aproximadamente alrededor del origen, desde la base
    inferior hasta la parte superior de la tapa.

    Incluye:
      - Base con ligera hendidura de estabilidad (típica de botellas cotidianas)
      - Cuerpo inferior con dos anillos de refuerzo
      - Cintura ergonómica de agarre en la zona media
      - Hombro curvo suave (transición cuerpo -> cuello)
      - Cuello estrecho con anillo/collarín de seguridad
      - Tapa roscada superior con bisel y cierre superior
    """
    # Lista de tuplas: (y, radio, zona)
    # Altura total aproximada: de y = -1.05 a y = +1.05 (2.10 unidades)
    puntos = [
        # Centro inferior (hendidura cóncava de la base para estabilidad)
        (-1.00, 0.000, "base_centro"),
        (-1.00, 0.140, "base"),
        (-1.04, 0.250, "base"),
        (-1.05, 0.330, "base"),
        (-1.02, 0.375, "cuerpo_bajo"),
        (-0.95, 0.395, "cuerpo_bajo"),
        # Primer anillo/ranura horizontal inferior
        (-0.80, 0.398, "cuerpo"),
        (-0.74, 0.372, "ranura"),
        (-0.68, 0.398, "cuerpo"),
        # Segundo anillo/ranura horizontal
        (-0.52, 0.398, "cuerpo"),
        (-0.46, 0.372, "ranura"),
        (-0.40, 0.396, "cuerpo"),
        # Cintura ergonómica de agarre (zona media con contorno cómodo)
        (-0.22, 0.365, "agarre"),
        (-0.05, 0.348, "agarre"),
        ( 0.12, 0.365, "agarre"),
        # Parte alta del cuerpo antes del hombro
        ( 0.28, 0.398, "cuerpo_alto"),
        ( 0.38, 0.392, "hombro"),
        # Hombro curvo (transición suave hacia el cuello, ideal para ver reflejos especulares)
        ( 0.48, 0.355, "hombro"),
        ( 0.58, 0.290, "hombro"),
        ( 0.67, 0.210, "hombro"),
        ( 0.74, 0.155, "cuello"),
        # Cuello y anillo collarín
        ( 0.79, 0.150, "cuello"),
        ( 0.81, 0.175, "collarin"),
        ( 0.83, 0.175, "collarin"),
        ( 0.84, 0.152, "cuello"),
        # Tapa roscada con estrías verticales sutiles
        ( 0.86, 0.182, "tapa"),
        ( 0.94, 0.182, "tapa"),
        ( 1.01, 0.176, "tapa"),
        # Boquilla / remate superior de la tapa
        ( 1.03, 0.135, "tapa_top"),
        ( 1.05, 0.085, "tapa_top"),
        ( 1.05, 0.000, "top_centro"),
    ]
    return puntos


def generar_malla_botella(segmentos_radiales=28):
    """
    Genera los vértices y caras triangulares de la botella de agua.
    Añade sutiles relieves ergonómicos en la zona de agarre y estrías en la tapa,
    además de una pequeña asa lateral integrada en la tapa deportiva para que el
    giro sobre cualquiera de los 3 ejes (incluido el eje longitudinal Y) sea
    claramente perceptible.
    """
    perfil = perfil_botella()
    vertices = []
    caras = []

    # 1. Polo inferior (primer punto r = 0)
    y_inf, _, _ = perfil[0]
    vertices.append((0.0, y_inf, 0.0))
    idx_polo_inf = 1  # Índice base 1 para OBJ

    # 2. Anillos intermedios (puntos con r > 0)
    anillos = perfil[1:-1]
    inicio_anillos = 2  # Índice base 1 del primer vértice del primer anillo

    for nivel_idx, (y, r_base, zona) in enumerate(anillos):
        for seg in range(segmentos_radiales):
            angulo = 2.0 * math.pi * seg / segmentos_radiales
            r = r_base

            # Sutil modulación ergonómica en la zona de agarre (4 caras suaves)
            # Permite apreciar claramente la rotación alrededor del eje Y y genera
            # variaciones ricas de normales para comparar Lambert, Gouraud, Phong y Blinn-Phong.
            if zona == "agarre":
                r += 0.014 * math.cos(4.0 * angulo)
            elif zona == "hombro":
                r += 0.006 * math.cos(6.0 * angulo)
            elif zona == "tapa":
                # Estrías de agarre de la tapa roscada + pequeña pestaña frontal de apertura
                r += 0.008 * math.cos(12.0 * angulo)
                if abs(angulo) < 0.30 or abs(angulo - 2.0 * math.pi) < 0.30:
                    r += 0.032 * math.exp(-((min(angulo, 2.0 * math.pi - angulo) / 0.22) ** 2))

            # Pequeño detalle de asa/anilla lateral integrada junto al collarín/tapa (lado +X)
            dx_extra = 0.0
            if zona in ("collarin", "tapa") and math.cos(angulo) > 0.78:
                factor = (math.cos(angulo) - 0.78) / 0.22
                dx_extra = 0.055 * (factor ** 1.5)

            x = r * math.cos(angulo) + dx_extra
            z = r * math.sin(angulo)
            vertices.append((x, y, z))

    # 3. Polo superior (último punto r = 0)
    y_sup, _, _ = perfil[-1]
    vertices.append((0.0, y_sup, 0.0))
    idx_polo_sup = len(vertices)

    num_anillos = len(anillos)

    def idx_anillo(nivel, seg):
        return inicio_anillos + nivel * segmentos_radiales + (seg % segmentos_radiales)

    # 4. Caras de la tapa inferior (abanico alrededor del polo inferior)
    # Orientación antihoraria (CCW) vista desde afuera (mirando desde -Y hacia +Y)
    for seg in range(segmentos_radiales):
        v_actual = idx_anillo(0, seg)
        v_sig = idx_anillo(0, seg + 1)
        caras.append((idx_polo_inf, v_actual, v_sig))

    # 5. Caras laterales entre anillos consecutivos (2 triángulos por cuadrilátero)
    # Con x = r*cos(ang), z = r*sin(ang), al crecer 'ang' giramos de +X hacia +Z,
    # por lo que visto desde el exterior la orientación CCW con normal hacia afuera es:
    # (abajo_actual, arriba_actual, arriba_sig) y (abajo_actual, arriba_sig, abajo_sig)
    for nivel in range(num_anillos - 1):
        for seg in range(segmentos_radiales):
            abajo_act = idx_anillo(nivel, seg)
            abajo_sig = idx_anillo(nivel, seg + 1)
            arriba_act = idx_anillo(nivel + 1, seg)
            arriba_sig = idx_anillo(nivel + 1, seg + 1)

            caras.append((abajo_act, arriba_act, arriba_sig))
            caras.append((abajo_act, arriba_sig, abajo_sig))

    # 6. Caras de la tapa superior (abanico alrededor del polo superior, normal hacia +Y)
    ultimo = num_anillos - 1
    for seg in range(segmentos_radiales):
        v_actual = idx_anillo(ultimo, seg)
        v_sig = idx_anillo(ultimo, seg + 1)
        caras.append((v_actual, idx_polo_sup, v_sig))

    return vertices, caras


def guardar_botella_obj(ruta_salida=None, segmentos_radiales=28):
    """Genera y escribe el archivo botella_agua.obj en disco."""
    if ruta_salida is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ruta_salida = os.path.join(base_dir, "modelos", "botella_agua.obj")

    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    vertices, caras = generar_malla_botella(segmentos_radiales=segmentos_radiales)

    with open(ruta_salida, "w", encoding="utf-8") as f:
        f.write("# Modelo 3D OBJ simple: Botella de agua de uso diario\n")
        f.write(f"# Vertices: {len(vertices)} | Caras triangulares: {len(caras)}\n")
        f.write("# Generado proceduralmente sin librerias 3D externas\n\n")

        for vx, vy, vz in vertices:
            f.write(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")

        f.write("\n")
        for i1, i2, i3 in caras:
            f.write(f"f {i1} {i2} {i3}\n")

    return ruta_salida, len(vertices), len(caras)


if __name__ == "__main__":
    ruta, nv, nf = guardar_botella_obj()
    print(f"Modelo generado en: {ruta} ({nv} vertices, {nf} caras)")
