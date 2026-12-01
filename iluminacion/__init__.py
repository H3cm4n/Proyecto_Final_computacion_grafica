"""
Paquete `iluminacion`: Modelos independientes de visualización, iluminación y sombreado:
  - wireframe:     3a. Visualización de malla de alambre.
  - plano_lambert: 3b. Iluminación Plana (modelo difuso de Lambert por cara).
  - gouraud:       3c. Iluminación por vértice y sombreado interpolado de Gouraud.
  - phong:         3d. Interpolación de normales y reflexión especular de Phong (R·V).
  - blinn_phong:   3e. Interpolación de normales y vector medio de Blinn-Phong (N·H).
"""

from dataclasses import dataclass


@dataclass
class ParametrosIluminacion:
    """
    Parámetros físicos de la fuente luminosa puntual y propiedades reflectivas del
    material del objeto (botella de agua reutilizable de acabado semibrillante).
    """
    posicion_luz: tuple = (2.4, 2.6, 3.2)         # Posición de la luz puntual en el mundo
    color_luz: tuple = (1.0, 1.0, 1.0)            # Intensidad RGB de la fuente puntual
    color_ambiente: tuple = (1.0, 1.0, 1.0)       # Intensidad RGB ambiental
    color_objeto: tuple = (0.14, 0.58, 0.90)      # Color base cian-cobalto de la botella
    color_especular: tuple = (1.0, 1.0, 1.0)      # Reflejo especular blanco brillante
    ka: float = 0.20                              # Coeficiente de reflexión ambiental
    kd: float = 0.78                              # Coeficiente de reflexión difusa
    ks: float = 0.75                              # Coeficiente de reflexión especular
    brillo_ns: float = 42.0                       # Exponente de brillo especular (shininess)
