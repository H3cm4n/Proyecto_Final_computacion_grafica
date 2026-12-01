"""
Interfaz Gráfica de Usuario (GUI) para el Visualizador de Modelos 3D.

Completamente desacoplada de las implementaciones matemáticas: consume los módulos
independientes de carga OBJ, las 4 etapas del pipeline (`pipeline/*`), los 5 modelos
de visualización e iluminación (`iluminacion/*`) y el controlador de animación
(`animacion.py`).
"""

import math
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

from cargador_obj import leer_archivo_obj
from pipeline.espacio_objeto import construir_espacio_objeto
from pipeline.espacio_mundo import transformar_a_espacio_mundo
from pipeline.espacio_camara import ParametrosCamara, transformar_a_espacio_camara
from pipeline.espacio_recorte import ParametrosProyeccion, transformar_a_espacio_recorte
from rasterizador import rasterizar_visibilidad_zbuffer, renderizar_color_base_sin_luz
from iluminacion import ParametrosIluminacion
from iluminacion.wireframe import renderizar_wireframe, superponer_wireframe
from iluminacion.plano_lambert import renderizar_plano_lambert
from iluminacion.gouraud import renderizar_gouraud
from iluminacion.phong import renderizar_phong
from iluminacion.blinn_phong import renderizar_blinn_phong
from animacion import ControladorAnimacion, DURACION_ANIMACION_S, FPS_ANIMACION


MODOS_DISPONIBLES = [
    ("wireframe", "3a. Wireframe (Malla de alambre)"),
    ("lambert", "3b. Iluminación Plana (Lambert)"),
    ("gouraud", "3c. Iluminación y Sombreado de Gouraud"),
    ("phong", "3d. Iluminación y Sombreado de Phong"),
    ("blinn_phong", "3e. Iluminación y Sombreado de Blinn-Phong"),
]


class Visualizador3DApp:
    """Ventana principal e interacción del visualizador 3D por software."""

    ANCHO_LIENZO = 560
    ALTO_LIENZO = 470

    def __init__(self, root: tk.Tk, ruta_obj_inicial: str):
        self.root = root
        self.root.title("Visualizador 3D por Software — Pipeline Gráfico, Iluminación y Animación")
        self.root.configure(bg="#111622")
        self.root.minsize(1040, 650)

        self.ruta_botella_default = ruta_obj_inicial
        self.modelo_obj = None
        self.espacio_objeto = None

        # Configuración de cámara, proyección e iluminación
        self.distancia_camara = 3.35
        self.fov_grados = 45.0
        self.param_luz = ParametrosIluminacion()

        # Transformación manual (cuando no está corriendo o se inspecciona cuadro a cuadro)
        self.posicion_actual = (0.0, 0.0, 0.0)
        self.rotacion_actual_rad = (0.28, 0.55, 0.12)
        self.escala_actual = (1.0, 1.0, 1.0)

        # Controlador de animación (5 segundos a 24 fps = 120 cuadros en loop)
        self.animador = ControladorAnimacion(
            duracion_s=DURACION_ANIMACION_S,
            fps=FPS_ANIMACION,
            activa_inicialmente=False,
        )
        self._after_id = None
        self._tiempo_ultimo_tick = None
        self._acumulador_tiempo = 0.0
        self._fps_medidos = 0.0
        self._actualizando_controles = False

        # Estado de ratón para rotación interactiva sobre el viewport
        self._arrastre_prev = None

        # Imagen persistente de Tkinter para evitar recolección de basura
        self._img_tk = None
        self._ultimo_mundo = None
        self._ultima_camara = None
        self._ultimo_recorte = None

        self._configurar_estilos()
        self._construir_interfaz()
        self.cargar_modelo(ruta_obj_inicial)

    def _configurar_estilos(self):
        estilo = ttk.Style(self.root)
        try:
            estilo.theme_use("clam")
        except tk.TclError:
            pass

        estilo.configure("Panel.TFrame", background="#182030")
        estilo.configure("Seccion.TLabelframe", background="#182030", foreground="#7dd3fc")
        estilo.configure(
            "Seccion.TLabelframe.Label",
            background="#182030",
            foreground="#7dd3fc",
            font=("DejaVu Sans", 10, "bold"),
        )
        estilo.configure(
            "Texto.TLabel",
            background="#182030",
            foreground="#e2e8f0",
            font=("DejaVu Sans", 9),
        )
        estilo.configure(
            "Mono.TLabel",
            background="#182030",
            foreground="#cbd5e1",
            font=("DejaVu Sans Mono", 8),
        )
        estilo.configure(
            "Modo.TCheckbutton",
            background="#182030",
            foreground="#f1f5f9",
            font=("DejaVu Sans", 9),
        )
        estilo.map(
            "Modo.TCheckbutton",
            background=[("active", "#223049")],
            foreground=[("active", "#ffffff")],
        )
        estilo.configure(
            "Accion.TButton",
            background="#2563eb",
            foreground="#ffffff",
            font=("DejaVu Sans", 9, "bold"),
            padding=(8, 5),
        )
        estilo.map("Accion.TButton", background=[("active", "#1d4ed8")])

        estilo.configure(
            "Secundario.TButton",
            background="#334155",
            foreground="#f8fafc",
            font=("DejaVu Sans", 9),
            padding=(6, 4),
        )
        estilo.map("Secundario.TButton", background=[("active", "#475569")])

    def _construir_interfaz(self):
        contenedor = tk.Frame(self.root, bg="#111622")
        contenedor.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Columna izquierda: Viewport 3D + barra inferior de estado del pipeline
        col_izq = tk.Frame(contenedor, bg="#111622")
        col_izq.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        marco_canvas = tk.Frame(
            col_izq,
            bg="#0b0f19",
            highlightbackground="#334155",
            highlightthickness=1,
        )
        marco_canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            marco_canvas,
            width=self.ANCHO_LIENZO,
            height=self.ALTO_LIENZO,
            bg="#101520",
            highlightthickness=0,
            cursor="fleur",
        )
        self.canvas.pack(padx=4, pady=4)
        self._canvas_img_id = self.canvas.create_image(0, 0, anchor=tk.NW)

        # Eventos de ratón para rotar y hacer zoom cuando la animación está pausada
        self.canvas.bind("<ButtonPress-1>", self._al_presionar_raton)
        self.canvas.bind("<B1-Motion>", self._al_arrastrar_raton)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_arrastre_prev", None))
        self.canvas.bind("<Button-4>", lambda _e: self._zoom_rueda(-0.20))
        self.canvas.bind("<Button-5>", lambda _e: self._zoom_rueda(+0.20))
        self.canvas.bind("<MouseWheel>", lambda e: self._zoom_rueda(-0.20 if e.delta > 0 else +0.20))

        # Barra de telemetría de las 4 etapas del pipeline debajo del lienzo
        panel_telemetria = ttk.LabelFrame(
            col_izq,
            text="Estado de los Marcos de Referencia (Pipeline 3D)",
            style="Seccion.TLabelframe",
        )
        panel_telemetria.pack(fill=tk.X, pady=(8, 0))

        self.lbl_pipeline = ttk.Label(panel_telemetria, text="", style="Mono.TLabel", justify=tk.LEFT)
        self.lbl_pipeline.pack(fill=tk.X, padx=8, pady=6)

        # Columna derecha: Controles de Iluminación, Animación, Cámara y Modelo
        col_der = ttk.Frame(contenedor, style="Panel.TFrame", width=390)
        col_der.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        col_der.pack_propagate(False)

        # --- SECCIÓN 1: ARCHIVO .OBJ ---
        sec_modelo = ttk.LabelFrame(col_der, text="1. Modelo 3D (.obj simple)", style="Seccion.TLabelframe")
        sec_modelo.pack(fill=tk.X, padx=10, pady=(10, 6))

        self.lbl_info_obj = ttk.Label(sec_modelo, text="", style="Texto.TLabel")
        self.lbl_info_obj.pack(anchor=tk.W, padx=8, pady=(4, 4))

        fila_btn_obj = ttk.Frame(sec_modelo, style="Panel.TFrame")
        fila_btn_obj.pack(fill=tk.X, padx=8, pady=(0, 6))

        ttk.Button(
            fila_btn_obj,
            text="Cargar .obj...",
            style="Secundario.TButton",
            command=self._dialogo_cargar_obj,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        ttk.Button(
            fila_btn_obj,
            text="Botella de Agua",
            style="Secundario.TButton",
            command=lambda: self.cargar_modelo(self.ruta_botella_default),
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        # --- SECCIÓN 2: TIPOS DE VISUALIZACIÓN E ILUMINACIÓN (ACTIVAR / DESACTIVAR) ---
        sec_luz = ttk.LabelFrame(
            col_der,
            text="2. Visualización e Iluminación (Activar / Desactivar)",
            style="Seccion.TLabelframe",
        )
        sec_luz.pack(fill=tk.X, padx=10, pady=6)

        self.vars_modo = {}
        for clave, etiqueta in MODOS_DISPONIBLES:
            var = tk.BooleanVar(value=(clave == "phong"))
            self.vars_modo[clave] = var
            chk = ttk.Checkbutton(
                sec_luz,
                text=etiqueta,
                variable=var,
                style="Modo.TCheckbutton",
                command=lambda c=clave: self._al_conmutar_modo(c),
            )
            chk.pack(anchor=tk.W, padx=10, pady=2)

        ttk.Separator(sec_luz, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=4)

        self.var_superponer_malla = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            sec_luz,
            text="Superponer malla wireframe sobre sombreado",
            variable=self.var_superponer_malla,
            style="Modo.TCheckbutton",
            command=self.renderizar_escena,
        ).pack(anchor=tk.W, padx=10, pady=(0, 2))

        self.var_culling = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            sec_luz,
            text="Descartar caras traseras (Back-face Culling)",
            variable=self.var_culling,
            style="Modo.TCheckbutton",
            command=self.renderizar_escena,
        ).pack(anchor=tk.W, padx=10, pady=(0, 4))

        # Control de brillo especular (ns) para apreciar diferencia Phong vs Blinn-Phong
        fila_brillo = ttk.Frame(sec_luz, style="Panel.TFrame")
        fila_brillo.pack(fill=tk.X, padx=10, pady=(2, 6))
        self.lbl_brillo = ttk.Label(fila_brillo, text="Brillo especular (ns = 42):", style="Texto.TLabel")
        self.lbl_brillo.pack(anchor=tk.W)
        self.var_brillo = tk.DoubleVar(value=self.param_luz.brillo_ns)
        escala_brillo = ttk.Scale(
            fila_brillo,
            from_=6.0,
            to=128.0,
            orient=tk.HORIZONTAL,
            variable=self.var_brillo,
            command=self._al_cambiar_brillo,
        )
        escala_brillo.pack(fill=tk.X, pady=(2, 0))

        # --- SECCIÓN 3: ANIMACIÓN EN LOOP (5s a 24 FPS, 3 EJES) ---
        sec_anim = ttk.LabelFrame(
            col_der,
            text="3. Animación (5 s @ 24 fps — Giro 3 Ejes — Loop)",
            style="Seccion.TLabelframe",
        )
        sec_anim.pack(fill=tk.X, padx=10, pady=6)

        self.var_anim_activa = tk.BooleanVar(value=False)
        chk_anim = ttk.Checkbutton(
            sec_anim,
            text="Activar animación en bucle (Loop 5s @ 24 fps)",
            variable=self.var_anim_activa,
            style="Modo.TCheckbutton",
            command=self._al_conmutar_check_animacion,
        )
        chk_anim.pack(anchor=tk.W, padx=10, pady=(4, 4))

        fila_btn_anim = ttk.Frame(sec_anim, style="Panel.TFrame")
        fila_btn_anim.pack(fill=tk.X, padx=8, pady=(0, 4))

        self.btn_play = ttk.Button(
            fila_btn_anim,
            text="▶ Iniciar Animación",
            style="Accion.TButton",
            command=self.alternar_animacion,
        )
        self.btn_play.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        ttk.Button(
            fila_btn_anim,
            text="⟲ Reiniciar",
            style="Secundario.TButton",
            command=self.reiniciar_animacion,
        ).pack(side=tk.LEFT, padx=(4, 0))

        self.lbl_estado_anim = ttk.Label(
            sec_anim,
            text="Cuadro: 000/120 | t = 0.00s / 5.00s | Pausada",
            style="Mono.TLabel",
        )
        self.lbl_estado_anim.pack(anchor=tk.W, padx=10, pady=(2, 2))

        self.var_cuadro = tk.DoubleVar(value=0)
        self.escala_cuadro = ttk.Scale(
            sec_anim,
            from_=0,
            to=self.animador.total_cuadros - 1,
            orient=tk.HORIZONTAL,
            variable=self.var_cuadro,
            command=self._al_mover_slider_cuadro,
        )
        self.escala_cuadro.pack(fill=tk.X, padx=10, pady=(0, 6))

        # --- SECCIÓN 4: TRANSFORMACIÓN MANUAL Y CÁMARA ---
        sec_trans = ttk.LabelFrame(
            col_der,
            text="4. Orientación Manual (X, Y, Z) y Cámara",
            style="Seccion.TLabelframe",
        )
        sec_trans.pack(fill=tk.X, padx=10, pady=6)

        self.var_rx = tk.DoubleVar(value=math.degrees(self.rotacion_actual_rad[0]))
        self.var_ry = tk.DoubleVar(value=math.degrees(self.rotacion_actual_rad[1]))
        self.var_rz = tk.DoubleVar(value=math.degrees(self.rotacion_actual_rad[2]))
        self.var_dist = tk.DoubleVar(value=self.distancia_camara)

        for texto, var, rango in [
            ("Rotación Eje X (°):", self.var_rx, (0.0, 360.0)),
            ("Rotación Eje Y (°):", self.var_ry, (0.0, 360.0)),
            ("Rotación Eje Z (°):", self.var_rz, (0.0, 360.0)),
            ("Distancia Cámara:", self.var_dist, (1.8, 6.5)),
        ]:
            fila = ttk.Frame(sec_trans, style="Panel.TFrame")
            fila.pack(fill=tk.X, padx=10, pady=2)
            ttk.Label(fila, text=texto, style="Texto.TLabel", width=18).pack(side=tk.LEFT)
            ttk.Scale(
                fila,
                from_=rango[0],
                to=rango[1],
                orient=tk.HORIZONTAL,
                variable=var,
                command=self._al_ajustar_manual,
            ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(
            sec_trans,
            text="Restablecer Pose Inicial",
            style="Secundario.TButton",
            command=self._restablecer_pose,
        ).pack(fill=tk.X, padx=10, pady=(4, 6))

    # ------------------------------------------------------------------
    # Gestión de carga de archivo OBJ y selección de modos
    # ------------------------------------------------------------------
    def cargar_modelo(self, ruta_archivo: str):
        try:
            self.modelo_obj = leer_archivo_obj(ruta_archivo)
            self.espacio_objeto = construir_espacio_objeto(self.modelo_obj, normalizar_escala=True)
            self.lbl_info_obj.configure(
                text=(
                    f"Archivo: {self.modelo_obj.nombre}\n"
                    f"Vértices: {len(self.modelo_obj.vertices)} | "
                    f"Triángulos: {len(self.modelo_obj.caras)} | "
                    f"Aristas: {len(self.modelo_obj.aristas)}"
                )
            )
            self.renderizar_escena()
        except Exception as exc:
            messagebox.showerror("Error al leer .obj", str(exc))

    def _dialogo_cargar_obj(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar archivo Wavefront .obj simple",
            initialdir=os.path.dirname(self.ruta_botella_default),
            filetypes=[("Archivos Wavefront OBJ", "*.obj"), ("Todos los archivos", "*.*")],
        )
        if ruta:
            self.cargar_modelo(ruta)

    def modo_activo(self):
        """Retorna la clave del modo activo o None si todos fueron desactivados."""
        for clave, var in self.vars_modo.items():
            if var.get():
                return clave
        return None

    def _al_conmutar_modo(self, clave_pulsada: str):
        """
        Permite activar cualquier modo (desactivando automáticamente los demás modos
        principales para una visualización limpia) o desactivarlo al volver a pulsar.
        """
        if self._actualizando_controles:
            return
        self._actualizando_controles = True
        try:
            quedo_activo = self.vars_modo[clave_pulsada].get()
            if quedo_activo:
                for clave, var in self.vars_modo.items():
                    if clave != clave_pulsada:
                        var.set(False)
        finally:
            self._actualizando_controles = False

        self.renderizar_escena()

    def _al_cambiar_brillo(self, _valor=None):
        ns = float(self.var_brillo.get())
        self.param_luz.brillo_ns = ns
        self.lbl_brillo.configure(text=f"Brillo especular (ns = {ns:.0f}):")
        if not self.animador.activa:
            self.renderizar_escena()

    # ------------------------------------------------------------------
    # Interacción manual y controles de cámara
    # ------------------------------------------------------------------
    def _al_ajustar_manual(self, _valor=None):
        if self._actualizando_controles:
            return
        self.distancia_camara = float(self.var_dist.get())
        if not self.animador.activa:
            self.rotacion_actual_rad = (
                math.radians(float(self.var_rx.get())),
                math.radians(float(self.var_ry.get())),
                math.radians(float(self.var_rz.get())),
            )
            self.renderizar_escena()

    def _restablecer_pose(self):
        if self.animador.activa:
            self.detener_animacion()
        self.posicion_actual = (0.0, 0.0, 0.0)
        self.rotacion_actual_rad = (0.28, 0.55, 0.12)
        self.distancia_camara = 3.35
        self._sincronizar_sliders_pose()
        self.renderizar_escena()

    def _sincronizar_sliders_pose(self):
        self._actualizando_controles = True
        try:
            self.var_rx.set(math.degrees(self.rotacion_actual_rad[0]) % 360.0)
            self.var_ry.set(math.degrees(self.rotacion_actual_rad[1]) % 360.0)
            self.var_rz.set(math.degrees(self.rotacion_actual_rad[2]) % 360.0)
            self.var_dist.set(self.distancia_camara)
        finally:
            self._actualizando_controles = False

    def _al_presionar_raton(self, evento):
        self._arrastre_prev = (evento.x, evento.y)

    def _al_arrastrar_raton(self, evento):
        if self._arrastre_prev is None or self.animador.activa:
            return
        dx = evento.x - self._arrastre_prev[0]
        dy = evento.y - self._arrastre_prev[1]
        self._arrastre_prev = (evento.x, evento.y)

        rx, ry, rz = self.rotacion_actual_rad
        ry = (ry + dx * 0.012) % (2.0 * math.pi)
        rx = (rx + dy * 0.012) % (2.0 * math.pi)
        self.rotacion_actual_rad = (rx, ry, rz)
        self._sincronizar_sliders_pose()
        self.renderizar_escena()

    def _zoom_rueda(self, delta: float):
        self.distancia_camara = max(1.8, min(6.5, self.distancia_camara + delta))
        self._sincronizar_sliders_pose()
        if not self.animador.activa:
            self.renderizar_escena()

    # ------------------------------------------------------------------
    # Control de animación a 24 FPS (5 segundos = 120 cuadros en loop)
    # ------------------------------------------------------------------
    def _al_conmutar_check_animacion(self):
        if self.var_anim_activa.get():
            self.iniciar_animacion()
        else:
            self.detener_animacion()

    def alternar_animacion(self):
        if self.animador.activa:
            self.detener_animacion()
        else:
            self.iniciar_animacion()

    def iniciar_animacion(self):
        if self.animador.activa:
            return
        self.animador.activar()
        self.var_anim_activa.set(True)
        self.btn_play.configure(text="⏸ Pausar Animación")
        self._tiempo_ultimo_tick = time.perf_counter()
        self._acumulador_tiempo = 0.0
        self._aplicar_estado_cuadro(self.animador.estado_actual())
        self.renderizar_escena()
        self._programar_siguiente_cuadro()

    def detener_animacion(self):
        self.animador.desactivar()
        self.var_anim_activa.set(False)
        self.btn_play.configure(text="▶ Iniciar Animación")
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self._actualizar_etiqueta_animacion()

    def reiniciar_animacion(self):
        estado = self.animador.reiniciar()
        self._aplicar_estado_cuadro(estado)
        self.renderizar_escena()

    def _al_mover_slider_cuadro(self, _valor=None):
        if self._actualizando_controles or self.animador.activa:
            return
        idx = int(round(float(self.var_cuadro.get())))
        estado = self.animador.establecer_cuadro(idx)
        self._aplicar_estado_cuadro(estado)
        self.renderizar_escena()

    def _aplicar_estado_cuadro(self, estado):
        self.posicion_actual = estado.posicion
        self.rotacion_actual_rad = estado.rotacion_rad
        self.escala_actual = estado.escala

        self._actualizando_controles = True
        try:
            self.var_cuadro.set(estado.indice)
            self.var_rx.set(estado.rotacion_grados[0])
            self.var_ry.set(estado.rotacion_grados[1])
            self.var_rz.set(estado.rotacion_grados[2])
        finally:
            self._actualizando_controles = False
        self._actualizar_etiqueta_animacion()

    def _actualizar_etiqueta_animacion(self):
        est = self.animador.estado_actual()
        estado_txt = f"{self._fps_medidos:4.1f} fps (Loop)" if self.animador.activa else "Pausada"
        self.lbl_estado_anim.configure(
            text=(
                f"Cuadro: {est.indice:03d}/{self.animador.total_cuadros} | "
                f"t = {est.tiempo_s:4.2f}s / {self.animador.duracion_s:.2f}s | {estado_txt}"
            )
        )

    def _programar_siguiente_cuadro(self):
        if not self.animador.activa:
            return
        inicio_ciclo = time.perf_counter()
        dt_real = inicio_ciclo - (self._tiempo_ultimo_tick or inicio_ciclo)
        self._tiempo_ultimo_tick = inicio_ciclo

        if dt_real > 1e-4:
            fps_inst = 1.0 / dt_real
            self._fps_medidos = (
                fps_inst if self._fps_medidos == 0.0 else (0.75 * self._fps_medidos + 0.25 * fps_inst)
            )

        # Avanzar los cuadros correspondientes según el reloj real a 24 fps exactos (5.00 s por vuelta)
        self._acumulador_tiempo += dt_real
        intervalo = self.animador.intervalo_s
        pasos = int(self._acumulador_tiempo / intervalo)
        if pasos < 1:
            pasos = 1
            self._acumulador_tiempo = 0.0
        else:
            self._acumulador_tiempo -= pasos * intervalo
            # Evitar acumulación excesiva si la ventana fue minimizada
            if pasos > 6:
                pasos = pasos % self.animador.total_cuadros
                self._acumulador_tiempo = 0.0

        estado = self.animador.avanzar_cuadro(pasos=pasos)
        self._aplicar_estado_cuadro(estado)
        self.renderizar_escena()

        # Compensar el tiempo empleado en renderizar para sostener cadencia de 24 fps (41.67 ms)
        gasto_s = time.perf_counter() - inicio_ciclo
        espera_ms = max(1, int(round((intervalo - gasto_s) * 1000.0)))
        self._after_id = self.root.after(espera_ms, self._programar_siguiente_cuadro)

    # ------------------------------------------------------------------
    # Ejecución completa de las 4 etapas del Pipeline + Iluminación
    # ------------------------------------------------------------------
    def renderizar_escena(self):
        if self.espacio_objeto is None:
            return

        t_inicio = time.perf_counter()
        modo = self.modo_activo()
        necesita_malla = (modo == "wireframe") or bool(self.var_superponer_malla.get())

        # Etapa 2a: Espacio del Objeto -> Etapa 2b: Espacio del Mundo
        datos_mundo = transformar_a_espacio_mundo(
            self.espacio_objeto,
            posicion=self.posicion_actual,
            rotacion_rad=self.rotacion_actual_rad,
            escala=self.escala_actual,
        )

        # Etapa 2c: Espacio del Mundo -> Espacio de la Cámara
        cfg_cam = ParametrosCamara(
            posicion=(0.0, 0.30, self.distancia_camara),
            objetivo=(0.0, 0.0, 0.0),
            vector_arriba=(0.0, 1.0, 0.0),
        )
        datos_camara = transformar_a_espacio_camara(datos_mundo, cfg_cam)

        # Etapa 2d: Espacio de la Cámara -> Espacio de Recorte -> NDC -> Viewport
        cfg_proj = ParametrosProyeccion(
            fov_y_grados=self.fov_grados,
            ancho_viewport=self.ANCHO_LIENZO,
            alto_viewport=self.ALTO_LIENZO,
        )
        culling_activo = bool(self.var_culling.get()) and (modo != "wireframe")
        datos_recorte = transformar_a_espacio_recorte(
            self.espacio_objeto,
            datos_mundo,
            datos_camara,
            cfg_proj,
            descartar_caras_traseras=culling_activo,
            proyectar_aristas=necesita_malla,
        )

        # Etapa 3: Visualización / Iluminación / Sombreado
        ancho, alto = self.ANCHO_LIENZO, self.ALTO_LIENZO

        if modo == "wireframe":
            framebuffer = renderizar_wireframe(
                datos_recorte,
                ancho=ancho,
                alto=alto,
                mostrar_ocultas_atenuadas=not bool(self.var_culling.get()),
            )
        elif modo == "lambert":
            vis = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)
            framebuffer = renderizar_plano_lambert(datos_recorte, self.param_luz, ancho, alto, vis)
        elif modo == "gouraud":
            vis = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)
            framebuffer = renderizar_gouraud(
                datos_recorte, self.param_luz, datos_camara.posicion_camara, ancho, alto, vis
            )
        elif modo == "phong":
            vis = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)
            framebuffer = renderizar_phong(
                datos_recorte, self.param_luz, datos_camara.posicion_camara, ancho, alto, vis
            )
        elif modo == "blinn_phong":
            vis = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)
            framebuffer = renderizar_blinn_phong(
                datos_recorte, self.param_luz, datos_camara.posicion_camara, ancho, alto, vis
            )
        else:
            # Todos los modelos de iluminación desactivados -> silueta sólida sin iluminación
            vis = rasterizar_visibilidad_zbuffer(datos_recorte, ancho, alto)
            framebuffer = renderizar_color_base_sin_luz(
                datos_recorte, self.param_luz.color_objeto, ancho, alto, vis
            )

        if modo != "wireframe" and self.var_superponer_malla.get():
            superponer_wireframe(framebuffer, datos_recorte)

        ms_render = (time.perf_counter() - t_inicio) * 1000.0

        # Volcar el framebuffer NumPy al Canvas de Tkinter
        imagen_pil = Image.fromarray(framebuffer, mode="RGB")
        self._img_tk = ImageTk.PhotoImage(image=imagen_pil)
        self.canvas.itemconfig(self._canvas_img_id, image=self._img_tk)

        # Actualizar telemetría de espacios del pipeline
        etiqueta_modo = dict(MODOS_DISPONIBLES).get(modo, "Desactivado (Color base sin luz)")
        px, py, pz = self.posicion_actual
        gx, gy, gz = (math.degrees(r) % 360.0 for r in self.rotacion_actual_rad)
        self.lbl_pipeline.configure(
            text=(
                f"[2a Objeto] Vértices locales: {len(self.espacio_objeto.vertices_locales):4d}  |  "
                f"[2b Mundo] Pos=({px:+.2f}, {py:+.2f}, {pz:+.2f})  Rot=({gx:5.1f}°, {gy:5.1f}°, {gz:5.1f}°)\n"
                f"[2c Cámara] Ojo=(0.00, 0.30, {self.distancia_camara:.2f})  |  "
                f"[2d Recorte] Triángulos visibles: {len(datos_recorte.tri_pantalla):4d}/{len(self.espacio_objeto.caras)}  |  "
                f"Modo: {etiqueta_modo} ({ms_render:.1f} ms)"
            )
        )
