"""
Paquete `pipeline`: Etapas de transformación de espacios del pipeline gráfico 3D.
  - espacio_objeto:  Marco de referencia local del modelo 3D.
  - espacio_mundo:   Transformación de modelo (T * Rz * Ry * Rx * S) al mundo.
  - espacio_camara:  Transformación de vista (LookAt: base u, v, n) a la cámara.
  - espacio_recorte: Proyección perspectiva, recorte contra frustum, NDC y Viewport.
"""
