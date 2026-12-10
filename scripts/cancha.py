import os
import tkinter as tk
from tkinter import filedialog, messagebox
import yaml


DEFAULT_FIELD_CONFIG = {
    "field_length": 9.0,
    "field_width": 6.0,
    "line_width": 0.05,
    "center_circle_radius": 0.75,
    "penalty_area_length": 1.0,
    "penalty_area_width": 3.0,
    "goal_area_length": 0.0,
    "goal_area_width": 0.0,
    "penalty_mark_distance": 1.5,
}

# Definición de campos: (clave_yaml, etiqueta_gui, min_val, max_val, paso)
FIELD_SPECS = [
    ("field_length", "Largo de cancha (X) [m]", 1.0, 30.0, 0.05),
    ("field_width", "Ancho de cancha (Y) [m]", 1.0, 20.0, 0.05),
    ("line_width", "Grosor de línea [m]", 0.01, 0.25, 0.01),
    ("center_circle_radius", "Radio círculo central [m]", 0.0, 5.0, 0.05),
    ("penalty_area_length", "Profundidad área grande [m]", 0.0, 6.0, 0.05),
    ("penalty_area_width", "Ancho área grande [m]", 0.0, 12.0, 0.05),
    ("goal_area_length", "Profundidad área chica [m]", 0.0, 4.0, 0.05),
    ("goal_area_width", "Ancho área chica [m]", 0.0, 8.0, 0.05),
    ("penalty_mark_distance", "Distancia punto penal [m]", 0.0, 6.0, 0.05),
]


class FieldConfigGUI:
    def __init__(self, root, yaml_path):
        self.root = root
        self.root.title("Editor Visual de Cancha - config/field.yaml")
        self.root.geometry("1120x680")
        self.root.minsize(900, 560)

        self.yaml_path = os.path.abspath(yaml_path)
        self.vars = {}
        self._updating_from_code = False

        self._build_layout()
        self.load_from_yaml(self.yaml_path)

    def _build_layout(self):
        # Panel izquierdo: Controles
        left_frame = tk.Frame(self.root, width=370, padx=14, pady=12, bg="#f4f4f4")
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        left_frame.pack_propagate(False)

        tk.Label(
            left_frame,
            text="Parámetros de la Cancha (m)",
            font=("Segoe UI", 12, "bold"),
            bg="#f4f4f4"
        ).pack(anchor="w", pady=(0, 8))

        self.path_label = tk.Label(
            left_frame,
            text=f"Archivo: {os.path.basename(self.yaml_path)}",
            font=("Segoe UI", 8),
            fg="#555555",
            bg="#f4f4f4",
            wraplength=340,
            justify="left"
        )
        self.path_label.pack(anchor="w", pady=(0, 10))

        # Controles por parámetro (Slider + Caja numérica sincronizados)
        for key, label, min_v, max_v, step in FIELD_SPECS:
            row = tk.Frame(left_frame, bg="#f4f4f4")
            row.pack(fill=tk.X, pady=4)

            top_row = tk.Frame(row, bg="#f4f4f4")
            top_row.pack(fill=tk.X)

            tk.Label(top_row, text=label, font=("Segoe UI", 9), bg="#f4f4f4").pack(side=tk.LEFT)

            var = tk.DoubleVar(value=DEFAULT_FIELD_CONFIG[key])
            self.vars[key] = var

            entry = tk.Entry(top_row, textvariable=var, width=7, justify="right", font=("Segoe UI", 9))
            entry.pack(side=tk.RIGHT)
            entry.bind("<Return>", lambda e: self.redraw())
            entry.bind("<FocusOut>", lambda e: self.redraw())

            slider = tk.Scale(
                row,
                from_=min_v,
                to=max_v,
                resolution=step,
                orient=tk.HORIZONTAL,
                variable=var,
                showvalue=False,
                bg="#f4f4f4",
                highlightthickness=0,
                command=lambda _val: self.redraw()
            )
            slider.pack(fill=tk.X)

        # Botones de acción
        btn_frame = tk.Frame(left_frame, bg="#f4f4f4", pady=12)
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM)

        tk.Button(
            btn_frame,
            text="Guardar en YAML",
            command=self.save_to_yaml,
            bg="#2e7d32",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            pady=6
        ).pack(fill=tk.X, pady=(0, 6))

        sub_btns = tk.Frame(btn_frame, bg="#f4f4f4")
        sub_btns.pack(fill=tk.X)

        tk.Button(
            sub_btns,
            text="Abrir otro YAML...",
            command=self.open_yaml_dialog,
            font=("Segoe UI", 9),
            pady=4
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))

        tk.Button(
            sub_btns,
            text="Restaurar Defecto",
            command=self.reset_defaults,
            font=("Segoe UI", 9),
            pady=4
        ).pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(3, 0))

        # Panel derecho: Lienzo gráfico de la cancha
        right_frame = tk.Frame(self.root, bg="#1b3b1b")
        right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)

        self.canvas = tk.Canvas(right_frame, bg="#1b3b1b", highlightthickness=0)
        self.canvas.pack(expand=True, fill=tk.BOTH)
        self.canvas.bind("<Configure>", lambda _e: self.redraw())

    def get_current_config(self):
        cfg = {}
        for key, default_val in DEFAULT_FIELD_CONFIG.items():
            try:
                val = float(self.vars[key].get())
                cfg[key] = round(max(0.0, val), 4)
            except (tk.TclError, ValueError):
                cfg[key] = default_val
        return cfg

    def load_from_yaml(self, path):
        cfg = DEFAULT_FIELD_CONFIG.copy()
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = yaml.safe_load(f) or {}
                    for k in cfg:
                        if k in loaded and loaded[k] is not None:
                            cfg[k] = float(loaded[k])
            except Exception as exc:
                messagebox.showerror("Error al leer YAML", f"No se pudo leer el archivo:\n{exc}")

        for k, v in cfg.items():
            self.vars[k].set(v)

        self.yaml_path = os.path.abspath(path)
        self.path_label.config(text=f"Archivo: {self.yaml_path}")
        self.redraw()

    def save_to_yaml(self):
        cfg = self.get_current_config()
        os.makedirs(os.path.dirname(self.yaml_path), exist_ok=True)
        try:
            with open(self.yaml_path, "w", encoding="utf-8") as f:
                f.write("# Medidas reglamentarias de la cancha en METROS\n")
                f.write("# Generado con tools/field_editor_gui.py\n\n")
                yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
            messagebox.showinfo("Guardado exitoso", f"Configuración guardada en:\n{self.yaml_path}")
        except Exception as exc:
            messagebox.showerror("Error al guardar", f"No se pudo escribir el archivo:\n{exc}")

    def open_yaml_dialog(self):
        selected = filedialog.askopenfilename(
            title="Seleccionar archivo field.yaml",
            filetypes=[("Archivos YAML", "*.yaml *.yml"), ("Todos", "*.*")]
        )
        if selected:
            self.load_from_yaml(selected)

    def reset_defaults(self):
        for k, v in DEFAULT_FIELD_CONFIG.items():
            self.vars[k].set(v)
        self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 50 or ch < 50:
            return

        cfg = self.get_current_config()
        fl = max(0.5, cfg["field_length"])
        fw = max(0.5, cfg["field_width"])
        lw = max(0.01, cfg["line_width"])

        # Margen exterior de 1.0 m (igual que en FieldLikelihoodMap)
        margin_m = 1.0
        total_w_m = fl + 2.0 * margin_m
        total_h_m = fw + 2.0 * margin_m

        # Escala en píxeles por metro ajustada al tamaño de la ventana
        pad_px = 45
        scale = min((cw - 2 * pad_px) / total_w_m, (ch - 2 * pad_px) / total_h_m)

        cx = cw / 2.0
        cy = ch / 2.0

        def to_px(xm, ym):
            return cx + xm * scale, cy - ym * scale

        hl = fl / 2.0
        hw = fw / 2.0
        line_px = max(1, int(round(lw * scale)))

        # 1. Césped total (incluyendo margen exterior)
        x0_m, y0_m = to_px(-hl - margin_m, hw + margin_m)
        x1_m, y1_m = to_px(hl + margin_m, -hw - margin_m)
        self.canvas.create_rectangle(x0_m, y0_m, x1_m, y1_m, fill="#235c23", outline="#387a38", width=1)

        # 2. Césped interior reglamentario
        fx0, fy0 = to_px(-hl, hw)
        fx1, fy1 = to_px(hl, -hw)
        self.canvas.create_rectangle(fx0, fy0, fx1, fy1, fill="#2e7d32", outline="white", width=line_px)

        # 3. Línea de medio campo
        mx0, my0 = to_px(0.0, hw)
        mx1, my1 = to_px(0.0, -hw)
        self.canvas.create_line(mx0, my0, mx1, my1, fill="white", width=line_px)

        # 4. Círculo central y punto central
        cc_r = cfg["center_circle_radius"]
        if cc_r > 0.0:
            rx0, ry0 = to_px(-cc_r, cc_r)
            rx1, ry1 = to_px(cc_r, -cc_r)
            self.canvas.create_oval(rx0, ry0, rx1, ry1, outline="white", width=line_px)

        dot_r = max(2, line_px)
        self.canvas.create_oval(cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r, fill="white", outline="")

        # 5. Áreas grandes (penalty area)
        pa_l = cfg["penalty_area_length"]
        pa_w = cfg["penalty_area_width"]
        if pa_l > 0.0 and pa_w > 0.0:
            hpw = pa_w / 2.0
            # Izquierda
            ax0, ay0 = to_px(-hl, hpw)
            ax1, ay1 = to_px(-hl + pa_l, -hpw)
            self.canvas.create_rectangle(ax0, ay0, ax1, ay1, outline="white", width=line_px)
            # Derecha
            bx0, by0 = to_px(hl - pa_l, hpw)
            bx1, by1 = to_px(hl, -hpw)
            self.canvas.create_rectangle(bx0, by0, bx1, by1, outline="white", width=line_px)

        # 6. Áreas chicas (goal area)
        ga_l = cfg["goal_area_length"]
        ga_w = cfg["goal_area_width"]
        if ga_l > 0.0 and ga_w > 0.0:
            hgw = ga_w / 2.0
            # Izquierda
            gax0, gay0 = to_px(-hl, hgw)
            gax1, gay1 = to_px(-hl + ga_l, -hgw)
            self.canvas.create_rectangle(gax0, gay0, gax1, gay1, outline="white", width=line_px)
            # Derecha
            gbx0, gby0 = to_px(hl - ga_l, hgw)
            gbx1, gby1 = to_px(hl, -hgw)
            self.canvas.create_rectangle(gbx0, gby0, gbx1, gby1, outline="white", width=line_px)

        # 7. Puntos penales
        pm_d = cfg["penalty_mark_distance"]
        if pm_d > 0.0:
            pmx_l, pmy_l = to_px(-hl + pm_d, 0.0)
            pmx_r, pmy_r = to_px(hl - pm_d, 0.0)
            self.canvas.create_oval(pmx_l - dot_r, pmy_l - dot_r, pmx_l + dot_r, pmy_l + dot_r, fill="white", outline="")
            self.canvas.create_oval(pmx_r - dot_r, pmy_r - dot_r, pmx_r + dot_r, pmy_r + dot_r, fill="white", outline="")

        # 8. Ejes coordenados en el centro (0,0) para referencia de MCL
        axis_len = 35
        self.canvas.create_line(cx, cy, cx + axis_len, cy, fill="#ff5252", width=2, arrow=tk.LAST)
        self.canvas.create_text(cx + axis_len + 12, cy, text="+X", fill="#ff5252", font=("Segoe UI", 8, "bold"))
        self.canvas.create_line(cx, cy, cx, cy - axis_len, fill="#69f0ae", width=2, arrow=tk.LAST)
        self.canvas.create_text(cx, cy - axis_len - 10, text="+Y", fill="#69f0ae", font=("Segoe UI", 8, "bold"))

        # 9. Cotas exteriores de largo y ancho
        self.canvas.create_text(
            cx, fy1 + 18,
            text=f"Largo (field_length): {fl:.2f} m",
            fill="#e0f2f1",
            font=("Segoe UI", 9, "bold")
        )
        self.canvas.create_text(
            fx0 - 15, cy,
            text=f"{fw:.2f} m",
            fill="#e0f2f1",
            font=("Segoe UI", 9, "bold"),
            angle=90
        )


if __name__ == "__main__":
    default_yaml = os.path.join(os.path.dirname(__file__), "..", "config", "field.yaml")
    root = tk.Tk()
    app = FieldConfigGUI(root, default_yaml)
    root.mainloop()