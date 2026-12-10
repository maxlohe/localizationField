import json
import os
import time
import cv2
import numpy as np
from skimage.color import label2rgb
from skimage.segmentation import felzenszwalb


# =====================================================
# PARÁMETROS INTRÍNSECOS DE CÁMARA (BASE 640x480)
# =====================================================
DEFAULT_K = np.array([
    [644.24495292, 0.0,          320.0],
    [0.0,          646.70221114, 240.0],
    [0.0,          0.0,          1.0]
], dtype=np.float32)

DEFAULT_DIST_COEFFS = np.zeros((4, 1), dtype=np.float32)

DEFAULT_FELZ_PARAMS = {
    "felz_scale": 1000.0,
    "felz_sigma": 0.8,
    "felz_min_size": 3800
}


def load_felz_params(config_path=None):
    """Carga parámetros de Felzenszwalb desde JSON o devuelve los valores por defecto."""
    params = DEFAULT_FELZ_PARAMS.copy()
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            params.update(json.load(f))
    return params


def compute_ground_homography(K, height_m, pitch_deg, roll_deg=0.0, pan_deg=0.0):
    """
    Calcula la matriz de homografía H (3x3) que proyecta píxeles (u, v) de la imagen
    al plano del suelo (X_adelante, Y_izquierda) en metros respecto al cuerpo del robot.

    Convenciones:
      - X: hacia adelante del robot (metros)
      - Y: hacia la izquierda del robot (metros)
      - pitch_deg: inclinación hacia abajo respecto a la horizontal (+ = mirando al suelo)
      - roll_deg: alabeo lateral (+ = inclinado a la derecha)
      - pan_deg: giro horizontal de la cámara respecto al frente del robot (+ = izquierda)
    """
    pitch = np.deg2rad(pitch_deg)
    roll = np.deg2rad(roll_deg)
    pan = np.deg2rad(pan_deg)

    # 1. Alineación base de ejes de cámara (Z adelante, X derecha, Y abajo)
    #    a marco del robot (X adelante, Y izquierda, Z arriba)
    R_base = np.array([
        [0.0,  0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0]
    ], dtype=np.float64)

    # 2. Rotaciones extrínsecas: Roll -> Pitch -> Pan (Yaw)
    R_roll = np.array([
        [1.0, 0.0,           0.0],
        [0.0, np.cos(roll), -np.sin(roll)],
        [0.0, np.sin(roll),  np.cos(roll)]
    ], dtype=np.float64)

    R_pitch = np.array([
        [np.cos(pitch),  0.0, np.sin(pitch)],
        [0.0,            1.0, 0.0],
        [-np.sin(pitch), 0.0, np.cos(pitch)]
    ], dtype=np.float64)

    R_pan = np.array([
        [np.cos(pan), -np.sin(pan), 0.0],
        [np.sin(pan),  np.cos(pan), 0.0],
        [0.0,          0.0,         1.0]
    ], dtype=np.float64)

    # Rotación total: marco del suelo (robot) -> marco óptico de cámara
    R_cam_to_robot = R_pan @ R_pitch @ R_roll @ R_base
    R_robot_to_cam = R_cam_to_robot.T

    # Centro óptico de la cámara en el marco del robot: C = [0, 0, height_m]
    C = np.array([[0.0], [0.0], [float(height_m)]], dtype=np.float64)
    t = -R_robot_to_cam @ C

    # Proyección del plano Z = 0: s * [u, v, 1]^T = K * [r1, r2, t] * [X, Y, 1]^T
    H_ground_to_img = K.astype(np.float64) @ np.hstack((R_robot_to_cam[:, :2], t))
    H_img_to_ground = np.linalg.inv(H_ground_to_img)

    return H_img_to_ground.astype(np.float32)


class FieldLineDetector:
    """
    Detector de líneas de cancha basado en segmentación de Felzenszwalb,
    Transformada de Hough y muestreo vectorial en cuadrícula, con proyección
    métrica al plano del suelo.
    """

    def __init__(
        self,
        K=None,
        dist_coeffs=None,
        base_resolution=(640, 480),
        cam_height_m=0.65,
        cam_pitch_deg=28.0,
        cam_roll_deg=0.0,
        cam_pan_deg=0.0,
        cell_size=20,
        process_scale=0.125,
        max_range_m=7.0,
        min_range_m=0.05,
        felz_params=None,
        config_path=None
    ):
        self.K_base = (K if K is not None else DEFAULT_K).astype(np.float32)
        self.dist_coeffs = (dist_coeffs if dist_coeffs is not None else DEFAULT_DIST_COEFFS).astype(np.float32)
        self.base_w, self.base_h = base_resolution

        self.cell_size = int(cell_size)
        self.process_scale = float(np.clip(process_scale, 0.1, 1.0))
        self.max_range_m = float(max_range_m)
        self.min_range_m = float(min_range_m)

        # Parámetros de segmentación
        params = felz_params if felz_params is not None else load_felz_params(config_path)
        self.felz_scale = float(params["felz_scale"])
        self.felz_sigma = float(params["felz_sigma"])
        self.felz_min_size = int(params["felz_min_size"])

        # Parámetros base de HoughLinesP (referidos a escala 1.0)
        self.rho = 1
        self.theta = np.pi / 180
        self.threshold = 40
        self.min_line_length = 30
        self.max_line_gap = 10

        # Estado y caché de pose de cámara y homografía
        self._pose_state = None
        self._img_resolution = None
        self._K_active = self.K_base.copy()
        self._H = None

        self.update_camera_pose(
            height_m=cam_height_m,
            pitch_deg=cam_pitch_deg,
            roll_deg=cam_roll_deg,
            pan_deg=cam_pan_deg,
            img_resolution=base_resolution
        )

    def _get_scaled_K(self, img_w, img_h):
        """Ajusta la matriz intrínseca K si la resolución del frame difiere de base_resolution."""
        K_scaled = self.K_base.copy()
        if (img_w, img_h) != (self.base_w, self.base_h):
            sx = img_w / float(self.base_w)
            sy = img_h / float(self.base_h)
            K_scaled[0, 0] *= sx
            K_scaled[0, 2] *= sx
            K_scaled[1, 1] *= sy
            K_scaled[1, 2] *= sy
        return K_scaled

    def update_camera_pose(
        self,
        height_m=None,
        pitch_deg=None,
        roll_deg=None,
        pan_deg=None,
        img_resolution=None
    ):
        """
        Actualiza la pose de la cámara y recalcula H solo si algún parámetro cambió.
        Útil para llamarse en cada callback de JointState / IMU o al cambiar resolución.
        """
        prev_h, prev_p, prev_r, prev_pan = self._pose_state or (0.65, 28.0, 0.0, 0.0)
        new_pose = (
            float(height_m if height_m is not None else prev_h),
            float(pitch_deg if pitch_deg is not None else prev_p),
            float(roll_deg if roll_deg is not None else prev_r),
            float(pan_deg if pan_deg is not None else prev_pan)
        )
        new_res = img_resolution if img_resolution is not None else self._img_resolution

        if new_pose == self._pose_state and new_res == self._img_resolution and self._H is not None:
            return self._H

        self._pose_state = new_pose
        self._img_resolution = new_res
        self._K_active = self._get_scaled_K(new_res[0], new_res[1])
        self._H = compute_ground_homography(
            self._K_active,
            height_m=new_pose[0],
            pitch_deg=new_pose[1],
            roll_deg=new_pose[2],
            pan_deg=new_pose[3]
        )
        return self._H

    @staticmethod
    def _fast_boundaries(labels):
        """Extracción vectorizada de fronteras entre regiones etiquetadas."""
        grid_bw = np.zeros(labels.shape, dtype=np.uint8)
        diff_v = labels[:-1, :] != labels[1:, :]
        diff_h = labels[:, :-1] != labels[:, 1:]
        grid_bw[:-1, :][diff_v] = 255
        grid_bw[1:, :][diff_v] = 255
        grid_bw[:, :-1][diff_h] = 255
        grid_bw[:, 1:][diff_h] = 255
        return grid_bw

    def extract_image_points(self, img_bgr, return_debug=False):
        """
        Detecta puntos sobre las líneas de la cancha en coordenadas de píxel (u, v)
        de la imagen original.
        """
        if img_bgr is None or img_bgr.size == 0:
            return (np.empty((0, 2), dtype=np.float32), {}) if return_debug else np.empty((0, 2), dtype=np.float32)

        orig_h, orig_w = img_bgr.shape[:2]
        s = self.process_scale

        # 1. Redimensionamiento previo
        if s < 1.0:
            work_w = max(1, int(round(orig_w * s)))
            work_h = max(1, int(round(orig_h * s)))
            work_img = cv2.resize(img_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_img = img_bgr
            work_w, work_h = orig_w, orig_h

        scale_x = work_w / float(orig_w)
        scale_y = work_h / float(orig_h)
        effective_scale = min(scale_x, scale_y)

        img_rgb = cv2.cvtColor(work_img, cv2.COLOR_BGR2RGB)
        scaled_min_size = max(1, int(round(self.felz_min_size * scale_x * scale_y)))

        # 2. Segmentación de Felzenszwalb y obtención de fronteras
        labels = felzenszwalb(
            img_rgb,
            scale=self.felz_scale,
            sigma=self.felz_sigma,
            min_size=scaled_min_size
        )
        grid_bw = self._fast_boundaries(labels)

        # Limpiar borde exterior (2 px) para suprimir bordes falsos del marco
        grid_bw[:2, :] = 0
        grid_bw[-2:, :] = 0
        grid_bw[:, :2] = 0
        grid_bw[:, -2:] = 0

        # 3. Filtrado de segmentos rectos con HoughLinesP
        lines = cv2.HoughLinesP(
            grid_bw,
            self.rho,
            self.theta,
            max(10, int(round(self.threshold * effective_scale))),
            minLineLength=max(5, int(round(self.min_line_length * effective_scale))),
            maxLineGap=max(2, int(round(self.max_line_gap * effective_scale)))
        )

        # 4. Máscara binaria de líneas
        line_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        if lines is not None:
            thickness = max(1, int(round(3 * effective_scale)))
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness)

        # 5. Muestreo en cuadrícula vectorizado (centroides por celda)
        cs = max(2, int(round(self.cell_size * effective_scale)))
        gh, gw = work_h // cs, work_w // cs

        if gh > 0 and gw > 0:
            mask_bin = (line_mask[:gh * cs, :gw * cs] > 0).astype(np.float32)
            blocks = mask_bin.reshape(gh, cs, gw, cs)

            sum_y = blocks.sum(axis=3)
            counts = sum_y.sum(axis=1)

            gy_idx, gx_idx = np.where(counts > 0)
            if len(gy_idx) > 0:
                c = counts[gy_idx, gx_idx]
                arange_cs = np.arange(cs, dtype=np.float32)

                mean_dy = (sum_y[gy_idx, :, gx_idx] @ arange_cs) / c
                sum_x = blocks.sum(axis=1)
                mean_dx = (sum_x[gy_idx, gx_idx, :] @ arange_cs) / c

                pts_u = (gx_idx * cs + mean_dx + 0.5) / scale_x - 0.5
                pts_v = (gy_idx * cs + mean_dy + 0.5) / scale_y - 0.5
                img_pts = np.column_stack((pts_u, pts_v)).astype(np.float32)
            else:
                img_pts = np.empty((0, 2), dtype=np.float32)
        else:
            img_pts = np.empty((0, 2), dtype=np.float32)

        if not return_debug:
            return img_pts

        colored_rgb = label2rgb(labels, bg_label=-1)
        colored_bgr = cv2.cvtColor((colored_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        seg_vis = cv2.addWeighted(colored_bgr, 0.65, work_img, 0.35, 0)
        seg_vis[grid_bw > 0] = (255, 255, 255)

        debug_info = {
            "labels": labels,
            "num_regions": int(labels.max() + 1),
            "seg_vis": seg_vis,
            "boundaries": grid_bw,
            "line_mask": line_mask
        }
        return img_pts, debug_info

    def project_to_ground(self, img_pts):
        """
        Proyecta puntos (u, v) de imagen al plano del suelo (X, Y) en metros
        en el marco del robot. Devuelve un ndarray de forma (M, 2).
        """
        if img_pts is None or len(img_pts) == 0:
            return np.empty((0, 2), dtype=np.float32)

        pts_reshaped = np.asarray(img_pts, dtype=np.float32).reshape(-1, 1, 2)

        if np.any(self.dist_coeffs != 0):
            pts_reshaped = cv2.undistortPoints(
                pts_reshaped, self._K_active, self.dist_coeffs, P=self._K_active
            )

        projected = cv2.perspectiveTransform(pts_reshaped, self._H).reshape(-1, 2)

        # Filtrar puntos detrás de la cámara o fuera del rango confiable
        x_m = projected[:, 0]
        y_m = projected[:, 1]
        dist_m = np.hypot(x_m, y_m)

        valid_mask = (
            np.isfinite(x_m)
            & np.isfinite(y_m)
            & (x_m >= self.min_range_m)
            & (dist_m <= self.max_range_m)
        )
        return projected[valid_mask]

    def process_frame(
        self,
        img_bgr,
        height_m=None,
        pitch_deg=None,
        roll_deg=None,
        pan_deg=None,
        return_raw=False,
        return_debug=False
    ):
        """
        Pipeline completo para un frame:
          1. Actualiza resolución y pose de cámara (si se proporcionan).
          2. Extrae puntos de línea en imagen (u, v).
          3. Proyecta los puntos al plano del suelo (X, Y) en metros.

        Retorna por defecto:
          ground_pts: np.ndarray de forma (M, 2) con columnas [X_adelante_m, Y_izquierda_m]
        """
        if img_bgr is None or img_bgr.size == 0:
            empty = np.empty((0, 2), dtype=np.float32)
            if return_debug:
                return empty, empty, {}
            return (empty, empty) if return_raw else empty

        orig_h, orig_w = img_bgr.shape[:2]
        self.update_camera_pose(
            height_m=height_m,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            pan_deg=pan_deg,
            img_resolution=(orig_w, orig_h)
        )

        if return_debug:
            raw_pts, debug_info = self.extract_image_points(img_bgr, return_debug=True)
            ground_pts = self.project_to_ground(raw_pts)
            return ground_pts, raw_pts, debug_info

        raw_pts = self.extract_image_points(img_bgr, return_debug=False)
        ground_pts = self.project_to_ground(raw_pts)

        if return_raw:
            return ground_pts, raw_pts
        return ground_pts


# =====================================================================
# Prueba unitaria offline (sin ROS)
# =====================================================================
if __name__ == "__main__":
    test_img_path = os.path.join(os.path.dirname(__file__), "..", "media", "im5.png")
    if not os.path.exists(test_img_path):
        test_img_path = "media/im5.png"

    frame = cv2.imread(test_img_path)
    if frame is None:
        print(f"No se encontró imagen de prueba en '{test_img_path}'.")
        exit(0)

    detector = FieldLineDetector(
        cam_height_m=0.65,
        cam_pitch_deg=28.0,
        cam_roll_deg=0.0,
        cam_pan_deg=0.0,
        cell_size=20,
        process_scale=0.125,
        max_range_m=6.0
    )

    # Warm-up y benchmark
    _ = detector.process_frame(frame)
    t0 = time.perf_counter()
    for _ in range(10):
        pts_suelo, pts_img = detector.process_frame(frame, return_raw=True)
    dt_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

    print(f"Rendimiento: {dt_ms:.1f} ms/frame ({1000.0 / dt_ms:.1f} FPS)")
    print(f"Puntos detectados: {len(pts_img)} en imagen -> {len(pts_suelo)} válidos en el suelo")

    # Visualización rápida
    vis_cam = frame.copy()
    for u, v in pts_img:
        cv2.circle(vis_cam, (int(round(u)), int(round(v))), 4, (0, 0, 255), -1)

    cv2.imshow("Test core/vision_detector.py", vis_cam)
    cv2.waitKey(0)
    cv2.destroyAllWindows()