import json
import os
import time
import cv2
import numpy as np
from skimage.color import label2rgb
from skimage.segmentation import felzenszwalb, find_boundaries


def load_felz_params(config_path="felz_params.json"):
    """
    Función auxiliar importable para leer los parámetros calibrados desde tu código principal.
    """
    defaults = {
        "felz_scale": 1000.0,
        "felz_sigma": 0.8,
        "felz_min_size": 3800
    }
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            defaults.update(data)
    return defaults


def calibrate_felzenszwalb(
    img,
    output_path="felz_params.json",
    initial_params=None,
    max_display_width=1280
):
    """
    Abre una GUI interactiva para calibrar los parámetros de segmentación de Felzenszwalb
    y guarda la configuración óptima en un archivo JSON.

    Parámetros:
        img: Imagen de entrada en formato BGR (frame de cámara).
        output_path: Ruta del archivo JSON donde se guardarán los parámetros.
        initial_params: Diccionario opcional con valores iniciales. Si es None,
                        intenta cargar desde output_path o usa valores por defecto.
        max_display_width: Ancho máximo de visualización (solo escala la ventana, no el cálculo).

    Retorna:
        Diccionario con los últimos parámetros seleccionados.
    """
    if img is None:
        raise ValueError("La imagen proporcionada es None. Verifica la ruta o captura de cámara.")

    img = cv2.resize(img, None, fx=1.0, fy=1.0, interpolation=cv2.INTER_AREA)

    # Cargar configuración previa si existe
    params = load_felz_params(output_path)
    if initial_params:
        params.update(initial_params)

    init_scale = int(np.clip(params["felz_scale"], 1, 5000))
    init_sigma = int(np.clip(round(params["felz_sigma"] * 100), 0, 500))
    init_min_size = int(np.clip(params["felz_min_size"], 1, 10000))

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    total_pixels = img.shape[0] * img.shape[1]

    window_name = "Calibrador Felzenszwalb - [S] Guardar | [R] Reset | [Q/ESC] Salir"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Ajustar tamaño inicial de ventana manteniendo relación de aspecto
    h, w = img.shape[:2]
    if w > max_display_width:
        scale_view = max_display_width / w
        cv2.resizeWindow(window_name, int(w * scale_view), int(h * scale_view))
    else:
        cv2.resizeWindow(window_name, max(w, 800), max(h, 600))

    # Trackbars para todos los parámetros de felzenszwalb + controles visuales
    cv2.createTrackbar("Scale (1-5000)", window_name, init_scale, 5000, lambda x: None)
    cv2.createTrackbar("Sigma x100 (0-500)", window_name, init_sigma, 500, lambda x: None)
    cv2.createTrackbar("Min Size (1-10000)", window_name, init_min_size, 10000, lambda x: None)
    cv2.createTrackbar("Vista (0:Color 1:Borde 2:Bin)", window_name, 0, 2, lambda x: None)
    cv2.createTrackbar("Opacidad Color %", window_name, 55, 100, lambda x: None)

    # Variables de caché para evitar recalcular Felzenszwalb si solo cambias la vista/opacidad
    last_algo_state = None
    cached_labels = None
    cached_boundaries = None
    cached_colored_bgr = None
    num_regions = 0
    avg_region_size = 0
    exec_time_ms = 0.0
    save_feedback_until = 0.0

    while True:
        # Si el usuario cierra la ventana con la 'X', salir limpiamente
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        # Leer valores actuales de los sliders
        scale = max(1, cv2.getTrackbarPos("Scale (1-5000)", window_name))
        sigma_raw = cv2.getTrackbarPos("Sigma x100 (0-500)", window_name)
        sigma = round(sigma_raw / 100.0, 2)
        min_size = max(1, cv2.getTrackbarPos("Min Size (1-10000)", window_name))
        view_mode = cv2.getTrackbarPos("Vista (0:Color 1:Borde 2:Bin)", window_name)
        alpha = cv2.getTrackbarPos("Opacidad Color %", window_name) / 100.0

        current_algo_state = (scale, sigma, min_size)

        # Recalcular segmentación solo si cambió algún parámetro del algoritmo
        if current_algo_state != last_algo_state:
            t0 = time.perf_counter()
            cached_labels = felzenszwalb(
                img_rgb,
                scale=float(scale),
                sigma=sigma,
                min_size=min_size
            )
            cached_boundaries = find_boundaries(cached_labels, mode="thick")
            exec_time_ms = (time.perf_counter() - t0) * 1000.0

            # Calcular estadísticas de tamaño de regiones
            unique_labels = np.unique(cached_labels)
            num_regions = len(unique_labels)
            avg_region_size = int(total_pixels / max(1, num_regions))

            # Generar mapa de colores distintos por región
            colored_rgb = label2rgb(cached_labels, bg_label=-1)
            cached_colored_bgr = (colored_rgb * 255).astype(np.uint8)
            cached_colored_bgr = cv2.cvtColor(cached_colored_bgr, cv2.COLOR_RGB2BGR)

            last_algo_state = current_algo_state

        # Construir imagen según el modo de visualización elegido
        if view_mode == 0:
            # Mezcla de regiones coloreadas + imagen original + fronteras blancas
            vis = cv2.addWeighted(cached_colored_bgr, alpha, img, 1.0 - alpha, 0)
            vis[cached_boundaries] = (255, 255, 255)
        elif view_mode == 1:
            # Imagen original con fronteras resaltadas en rojo intenso
            vis = img.copy()
            vis[cached_boundaries] = (0, 0, 255)
        else:
            # Vista binaria pura (exactamente lo que recibe HoughLinesP)
            vis = np.zeros_like(img)
            vis[cached_boundaries] = (255, 255, 255)

        # Dibujar panel HUD superior con métricas y parámetros activos
        #overlay = vis.copy()
        #cv2.rectangle(overlay, (0, 0), (vis.shape[1], 68), (20, 20, 20), -1)
        #vis = cv2.addWeighted(overlay, 0.78, vis, 0.22, 0)

        info_line_1 = (
            f"scale: {scale}  |  sigma: {sigma:.2f}  |  min_size: {min_size}  "
            f"||  Regiones: {num_regions}  |  Tam. medio: {avg_region_size} px ({exec_time_ms:.0f} ms)"
        )
        info_line_2 = "[S] Guardar JSON   [R] Restablecer valores iniciales   [Q / ESC] Salir"

        cv2.putText(vis, info_line_1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
        cv2.putText(vis, info_line_2, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

        # Notificación temporal en pantalla al guardar
        if time.time() < save_feedback_until:
            cv2.rectangle(vis, (12, 80), (470, 120), (0, 140, 0), -1)
            cv2.putText(
                vis,
                f"Guardado en: {output_path}",
                (22, 106),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        cv2.imshow(window_name, vis)

        # Control de teclado
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q"), 27):  # Q o ESC
            break
        elif key in (ord("s"), ord("S")):
            current_config = {
                "felz_scale": float(scale),
                "felz_sigma": float(sigma),
                "felz_min_size": int(min_size)
            }
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(current_config, f, indent=4)
            print(f"[OK] Parámetros guardados en '{output_path}': {current_config}")
            save_feedback_until = time.time() + 2.0
        elif key in (ord("r"), ord("R")):
            cv2.setTrackbarPos("Scale (1-5000)", window_name, init_scale)
            cv2.setTrackbarPos("Sigma x100 (0-500)", window_name, init_sigma)
            cv2.setTrackbarPos("Min Size (1-10000)", window_name, init_min_size)

    cv2.destroyAllWindows()

    return {
        "felz_scale": float(scale),
        "felz_sigma": float(sigma),
        "felz_min_size": int(min_size)
    }


# =====================================================================
# Ejecución directa leyendo im1.png
# =====================================================================
if __name__ == "__main__":
    image_path = "media/im5.png"
    frame = cv2.imread(image_path)

    if frame is None:
        raise FileNotFoundError(
            f"No se pudo cargar '{image_path}'. Asegúrate de que el archivo exista en el directorio actual."
        )

    final_params = calibrate_felzenszwalb(
        img=frame,
        output_path="felz_params.json"
    )
    print("Sesión de calibración finalizada. Últimos parámetros:", final_params)