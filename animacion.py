"""
Módulo 4: Secuencia de posiciones y animación en bucle del modelo 3D.

Define una secuencia periódica cerrada de 120 cuadros (5.0 segundos a 24 fps)
donde la botella de agua recorre suavemente una trayectoria 3D cerrada mientras
gira simultáneamente 360° completos alrededor de sus tres ejes (X, Y y Z),
repitiéndose en bucle continuo sin saltos ni discontinuidades entre el cuadro 119
y el cuadro 0.
"""

from dataclasses import dataclass
import math


DURACION_ANIMACION_S: float = 5.0
FPS_ANIMACION: int = 24
TOTAL_CUADROS_ANIMACION: int = int(DURACION_ANIMACION_S * FPS_ANIMACION)  # 120 cuadros
INTERVALO_CUADRO_S: float = 1.0 / float(FPS_ANIMACION)                    # ~0.041667 s


@dataclass(frozen=True)
class EstadoCuadroAnimacion:
    """Estado cinemático predefinido para un instante discreto de la secuencia."""
    indice: int
    tiempo_s: float
    posicion: tuple         # (tx, ty, tz) en Espacio del Mundo
    rotacion_rad: tuple     # (rx, ry, rz) en radianes sobre los tres ejes X, Y, Z
    rotacion_grados: tuple  # (gx, gy, gz) en grados [0, 360)
    escala: tuple           # (sx, sy, sz)


def generar_secuencia_posiciones(
    duracion_s: float = DURACION_ANIMACION_S,
    fps: int = FPS_ANIMACION,
) -> list:
    """
    Construye la tabla explícita de estados (posiciones y rotaciones en los 3 ejes)
    para los N = duracion_s * fps cuadros (120 cuadros para 5 s a 24 fps).

    Cada función de posición y ángulo es 1-periódica en u = k / N in [0, 1),
    garantizando continuidad C^infinito al repetir el loop infinitamente.
    """
    total_cuadros = max(1, int(round(duracion_s * fps)))
    secuencia = []
    dos_pi = 2.0 * math.pi

    for k in range(total_cuadros):
        # Parámetro normalizado del ciclo u en [0, 1)
        u = float(k) / float(total_cuadros)
        tiempo_actual = float(k) / float(fps)

        # Secuencia cerrada de posiciones 3D (curva de Lissajous tridimensional suave)
        # En k = 0 -> (0, 0, 0), y al completar u -> 1 regresa suavemente a (0, 0, 0).
        tx = 0.36 * math.sin(dos_pi * u)
        ty = 0.18 * math.sin(2.0 * dos_pi * u)
        tz = 0.24 * (1.0 - math.cos(dos_pi * u))

        # Giro completo de 360° (2*pi rad) sobre cada uno de los TRES ejes (X, Y y Z)
        rx = dos_pi * u
        ry = dos_pi * u
        rz = dos_pi * u

        grados_x = math.degrees(rx)
        grados_y = math.degrees(ry)
        grados_z = math.degrees(rz)

        secuencia.append(
            EstadoCuadroAnimacion(
                indice=k,
                tiempo_s=tiempo_actual,
                posicion=(tx, ty, tz),
                rotacion_rad=(rx, ry, rz),
                rotacion_grados=(grados_x, grados_y, grados_z),
                escala=(1.0, 1.0, 1.0),
            )
        )

    return secuencia


class ControladorAnimacion:
    """
    Administra la reproducción en bucle continuo (loop) a 24 fps de la secuencia
    predefinida de 120 estados del modelo 3D.
    """

    def __init__(
        self,
        duracion_s: float = DURACION_ANIMACION_S,
        fps: int = FPS_ANIMACION,
        activa_inicialmente: bool = False,
    ):
        self.duracion_s = duracion_s
        self.fps = fps
        self.intervalo_s = 1.0 / float(fps)
        self.secuencia = generar_secuencia_posiciones(duracion_s=duracion_s, fps=fps)
        self.total_cuadros = len(self.secuencia)
        self.indice_actual = 0
        self.activa = activa_inicialmente

    def estado_actual(self) -> EstadoCuadroAnimacion:
        """Retorna el estado de transformación correspondiente al cuadro actual."""
        return self.secuencia[self.indice_actual]

    def avanzar_cuadro(self, pasos: int = 1) -> EstadoCuadroAnimacion:
        """Avanza el índice de animación aplicando aritmética modular para repetir el loop."""
        self.indice_actual = (self.indice_actual + pasos) % self.total_cuadros
        return self.secuencia[self.indice_actual]

    def establecer_cuadro(self, indice: int) -> EstadoCuadroAnimacion:
        """Posiciona la animación en un cuadro específico dentro del rango [0, total_cuadros - 1]."""
        self.indice_actual = int(indice) % self.total_cuadros
        return self.secuencia[self.indice_actual]

    def activar(self):
        """Activa la reproducción en bucle de la animación."""
        self.activa = True

    def desactivar(self):
        """Pausa/desactiva la reproducción automática de la animación."""
        self.activa = False

    def alternar(self) -> bool:
        """Conmuta el estado activo/inactivo de la animación y retorna el nuevo estado."""
        self.activa = not self.activa
        return self.activa

    def reiniciar(self) -> EstadoCuadroAnimacion:
        """Regresa la animación al cuadro inicial (k = 0)."""
        self.indice_actual = 0
        return self.secuencia[0]
