"""
Punto de entrada principal del Visualizador de Modelos 3D por Software.

Si el archivo de prueba `modelos/botella_agua.obj` aún no existe en disco, lo genera
automáticamente antes de iniciar la interfaz gráfica.
"""

import os
import tkinter as tk
from generar_botella import guardar_botella_obj
from interfaz_grafica import Visualizador3DApp


def main():
    directorio_base = os.path.dirname(os.path.abspath(__file__))
    ruta_botella = os.path.join(directorio_base, "modelos", "botella_agua.obj")

    if not os.path.isfile(ruta_botella):
        guardar_botella_obj(ruta_salida=ruta_botella)

    root = tk.Tk()
    _app = Visualizador3DApp(root, ruta_obj_inicial=ruta_botella)
    root.mainloop()


if __name__ == "__main__":
    main()
