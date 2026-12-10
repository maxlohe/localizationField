#!/usr/bin/env python3
import math
import os
import sys
import threading
import time
import traceback

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Imu

# Asegurar que el directorio raíz del paquete esté en sys.path para importar core/
PKG_ROOT = os.path.dirname(os.path.abspath(__file__))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from core.vision_detector import FieldLineDetector
from core.mcl_localizer import FieldLikelihoodMap, MonteCarloLocalizer


def quaternion_to_euler(x, y, z, w):
    """
    Convierte cuaternión (x, y, z, w) a ángulos de Euler (roll, pitch, yaw) en radianes.
    Implementación pura en math/numpy para evitar problemas de tf.transformations en Python 3.
    """
    # Roll (eje X)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # Pitch (eje Y)
    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    # Yaw (eje Z)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def wrap_angle(angle_rad):
    """Normaliza un ángulo al rango [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


class FieldLocalizationNode:
    def __init__(self):
        rospy.init_node("field_localization_node", anonymous=False)

        # Parámetros configurables desde roslaunch / rosparam (con defaults seguros)
        self.robot_id = rospy.get_param("~robot_id", 1)
        self.camera_id = rospy.get_param("~camera_id", 0)
        self.cam_width = rospy.get_param("~cam_width", 640)
        self.cam_height = rospy.get_param("~cam_height", 480)
        self.enable_gui = rospy.get_param("~enable_gui", True)

        # Parámetros físicos fijos de la cámara (validados)
        self.base_cam_height_m = 0.65
        self.base_cam_pitch_deg = 28.0
        self.base_cam_roll_deg = 0.0

        # Signo de compensación de pitch/roll de la IMU (+1.0 o -1.0 según montaje de OpenCR)
        self.imu_pitch_sign = rospy.get_param("~imu_pitch_sign", 1.0)
        self.imu_roll_sign = rospy.get_param("~imu_roll_sign", 1.0)
        self.use_imu_tilt = rospy.get_param("~use_imu_tilt", True)

        # Rutas de configuración
        field_yaml_path = os.path.join(PKG_ROOT, "config", "field.yaml")
        felz_json_path = os.path.join(PKG_ROOT, "config", "felz_params.json")

        # 1. Inicializar módulos algorítmicos puros (core/)
        rospy.loginfo("Inicializando detector de líneas y mapa MCL...")
        self.detector = FieldLineDetector(
            cam_height_m=self.base_cam_height_m,
            cam_pitch_deg=self.base_cam_pitch_deg,
            cam_roll_deg=self.base_cam_roll_deg,
            cam_pan_deg=0.0,
            cell_size=20,
            process_scale=0.125,
            max_range_m=7.0,
            config_path=felz_json_path
        )

        self.field_map = FieldLikelihoodMap(yaml_path=field_yaml_path)
        self.mcl = MonteCarloLocalizer(self.field_map)

        # 2. Estado protegido de la IMU (125 Hz)
        self._imu_lock = threading.Lock()
        self._imu_initialized = False
        self._imu_roll_filt = 0.0
        self._imu_pitch_filt = 0.0
        self._imu_yaw_curr = 0.0
        self._imu_yaw_last_step = None
        self._imu_ema_alpha = 0.25  # Suavizado pasa-bajas para vibración al caminar

        # Suscripción al tópico de IMU de OpenCR
        imu_topic = f"/robotis_{self.robot_id}/open_cr/imu"
        self.sub_imu = rospy.Subscriber(imu_topic, Imu, self._imu_callback, queue_size=10)
        rospy.loginfo(f"Suscrito a IMU: {imu_topic}")

        # Gestión de cámara y ventana
        self.cap = None
        self._gui_failed = False

    def _imu_callback(self, msg):
        """Callback asíncrono a ~125 Hz para actualizar orientación y acumular yaw."""
        try:
            q = msg.orientation
            # Ignorar mensajes con cuaternión nulo (sin inicializar)
            if abs(q.x) < 1e-9 and abs(q.y) < 1e-9 and abs(q.z) < 1e-9 and abs(q.w) < 1e-9:
                return

            roll, pitch, yaw = quaternion_to_euler(q.x, q.y, q.z, q.w)

            with self._imu_lock:
                if not self._imu_initialized:
                    self._imu_roll_filt = roll
                    self._imu_pitch_filt = pitch
                    self._imu_yaw_curr = yaw
                    self._imu_yaw_last_step = yaw
                    self._imu_initialized = True
                else:
                    a = self._imu_ema_alpha
                    self._imu_roll_filt = a * roll + (1.0 - a) * self._imu_roll_filt
                    self._imu_pitch_filt = a * pitch + (1.0 - a) * self._imu_pitch_filt
                    self._imu_yaw_curr = yaw
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"Error procesando mensaje IMU: {e}")

    def _consume_imu_state(self):
        """
        Extrae de forma segura el incremento de yaw desde el último frame
        y los ángulos actuales filtrados de pitch/roll en grados.
        """
        with self._imu_lock:
            if not self._imu_initialized:
                return 0.0, self.base_cam_pitch_deg, self.base_cam_roll_deg

            dtheta = wrap_angle(self._imu_yaw_curr - self._imu_yaw_last_step)
            self._imu_yaw_last_step = self._imu_yaw_curr

            if self.use_imu_tilt:
                pitch_deg = self.base_cam_pitch_deg + self.imu_pitch_sign * math.degrees(self._imu_pitch_filt)
                roll_deg = self.base_cam_roll_deg + self.imu_roll_sign * math.degrees(self._imu_roll_filt)
            else:
                pitch_deg = self.base_cam_pitch_deg
                roll_deg = self.base_cam_roll_deg

            return dtheta, pitch_deg, roll_deg

    def _open_camera(self):
        """Intenta abrir la cámara de forma segura."""
        try:
            if self.cap is not None:
                self.cap.release()
            cap = cv2.VideoCapture(self.camera_id)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_height)
            if not cap.isOpened():
                rospy.logwarn_throttle(5.0, f"No se pudo abrir cámara ID {self.camera_id}. Reintentando...")
                return None
            rospy.loginfo(f"Cámara ID {self.camera_id} abierta correctamente.")
            return cap
        except Exception as e:
            rospy.logerr_throttle(5.0, f"Excepción abriendo cámara: {e}")
            return None

    def _render_visualization(self, frame_bgr, img_pts, ground_pts, est_pose, fps):
        """
        Construye y muestra la ventana local combinada (Mapa MCL + Cámara)
        de forma resiliente a fallos de entorno gráfico (X11/VNC).
        """
        if not self.enable_gui or self._gui_failed:
            return True

        try:
            # --- Panel 1: Mapa 2D de la cancha con partículas y robot ---
            map_vis = cv2.cvtColor(self.field_map.line_img, cv2.COLOR_GRAY2BGR)
            # Teñir ligeramente de verde el césped para mejor contraste visual
            bg_mask = self.field_map.line_img == 0
            map_vis[bg_mask] = (25, 85, 25)

            # Dibujar nube de partículas (rojo)
            gx, gy = self.field_map.world_to_grid(self.mcl.particles[:, 0], self.mcl.particles[:, 1])
            valid_p = (gx >= 0) & (gx < self.field_map.cols) & (gy >= 0) & (gy < self.field_map.rows)
            map_vis[gy[valid_p], gx[valid_p]] = (0, 0, 255)

            est_x, est_y, est_th = est_pose

            # Dibujar puntos de líneas proyectados desde la pose estimada (cian)
            if ground_pts is not None and len(ground_pts) > 0:
                cos_t = math.cos(est_th)
                sin_t = math.sin(est_th)
                wx = est_x + ground_pts[:, 0] * cos_t - ground_pts[:, 1] * sin_t
                wy = est_y + ground_pts[:, 0] * sin_t + ground_pts[:, 1] * cos_t
                pgx, pgy = self.field_map.world_to_grid(wx, wy)
                for px, py in zip(pgx, pgy):
                    if 0 <= px < self.field_map.cols and 0 <= py < self.field_map.rows:
                        cv2.circle(map_vis, (int(px), int(py)), 3, (255, 255, 0), -1)

            # Dibujar robot estimado (círculo amarillo + flecha de dirección)
            rx_arr, ry_arr = self.field_map.world_to_grid(np.array([est_x]), np.array([est_y]))
            rx, ry = int(rx_arr[0]), int(ry_arr[0])
            if 0 <= rx < self.field_map.cols and 0 <= ry < self.field_map.rows:
                cv2.circle(map_vis, (rx, ry), 9, (0, 255, 255), 2)
                arrow_len_px = 24
                ax = int(round(rx + arrow_len_px * math.cos(est_th)))
                ay = int(round(ry - arrow_len_px * math.sin(est_th)))  # Y invertido en imagen
                cv2.arrowedLine(map_vis, (rx, ry), (ax, ay), (0, 255, 255), 2, tipLength=0.35)

            # --- Panel 2: Vista de cámara con puntos detectados ---
            cam_vis = frame_bgr.copy()
            if img_pts is not None:
                for u, v in img_pts:
                    cv2.circle(cam_vis, (int(round(u)), int(round(v))), 3, (0, 0, 255), -1)

            # Redimensionar ambos paneles a la misma altura (480 px) para unirlos
            target_h = 480
            scale_map = target_h / float(map_vis.shape[0])
            map_resized = cv2.resize(
                map_vis,
                (int(round(map_vis.shape[1] * scale_map)), target_h),
                interpolation=cv2.INTER_NEAREST
            )
            scale_cam = target_h / float(cam_vis.shape[0])
            cam_resized = cv2.resize(
                cam_vis,
                (int(round(cam_vis.shape[1] * scale_cam)), target_h),
                interpolation=cv2.INTER_LINEAR
            )

            combined = np.hstack((map_resized, cam_resized))

            # HUD con telemetría
            hud_text = (
                f"Pose: X={est_x:+.2f}m Y={est_y:+.2f}m Yaw={math.degrees(est_th):+.1f}deg | "
                f"Pts={len(ground_pts)} | {fps:.1f} FPS | [R]eset [C]enter [Q]uit"
            )
            cv2.rectangle(combined, (0, 0), (combined.shape[1], 28), (15, 15, 15), -1)
            cv2.putText(
                combined, hud_text, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA
            )

            cv2.imshow("Localizacion MCL - Cancha y Camara", combined)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # 'q' o ESC
                rospy.signal_shutdown("Salida solicitada por usuario desde ventana GUI.")
                return False
            elif key == ord("r"):
                rospy.loginfo("Reiniciando partículas globalmente (uniforme).")
                self.mcl.init_uniform()
            elif key == ord("c"):
                rospy.loginfo("Reiniciando partículas en el centro (0, 0, 0).")
                self.mcl.init_gaussian(0.0, 0.0, 0.0, std_xy_m=0.3, std_theta_rad=0.25)

            return True

        except cv2.error as e:
            rospy.logwarn(f"Error de OpenCV GUI (¿sin DISPLAY/X11?). Desactivando ventana: {e}")
            self._gui_failed = True
            return True
        except Exception as e:
            rospy.logwarn(f"Excepción inesperada en visualización. Desactivando ventana: {e}")
            self._gui_failed = True
            return True

    def run(self):
        rospy.loginfo("Iniciando bucle principal de localización...")
        last_time = time.perf_counter()

        try:
            while not rospy.is_shutdown():
                # 1. Asegurar captura de cámara activa
                if self.cap is None or not self.cap.isOpened():
                    self.cap = self._open_camera()
                    if self.cap is None:
                        rospy.sleep(1.0)
                        continue

                try:
                    ret, frame = self.cap.read()
                    if not ret or frame is None or frame.size == 0:
                        rospy.logwarn_throttle(2.0, "Frame vacío recibido de cámara. Reintentando...")
                        self.cap.release()
                        self.cap = None
                        rospy.sleep(0.1)
                        continue
                except Exception as e:
                    rospy.logerr_throttle(2.0, f"Fallo leyendo frame de cámara: {e}")
                    self.cap = None
                    rospy.sleep(0.2)
                    continue

                # 2. Obtener estado de IMU y actualizar detector visual
                try:
                    dtheta_rad, pitch_deg, roll_deg = self._consume_imu_state()

                    ground_pts, img_pts = self.detector.process_frame(
                        frame,
                        height_m=self.base_cam_height_m,
                        pitch_deg=pitch_deg,
                        roll_deg=roll_deg,
                        pan_deg=0.0,
                        return_raw=True
                    )
                except Exception as e:
                    rospy.logerr_throttle(2.0, f"Error en pipeline visual: {e}")
                    continue

                # 3. Actualizar filtro de partículas (MCL)
                try:
                    est_pose = self.mcl.step(
                        ground_pts,
                        dx_m=0.0,
                        dy_m=0.0,
                        dtheta_rad=dtheta_rad
                    )
                except Exception as e:
                    rospy.logerr_throttle(2.0, f"Error en paso MCL: {e}")
                    continue

                # 4. Calcular FPS y renderizar ventana local
                now = time.perf_counter()
                dt = max(1e-6, now - last_time)
                fps = 1.0 / dt
                last_time = now

                rospy.loginfo_throttle(
                    2.0,
                    f"Pose MCL -> X: {est_pose[0]:+.2f}m | Y: {est_pose[1]:+.2f}m | "
                    f"Yaw: {math.degrees(est_pose[2]):+.1f}deg | Pts: {len(ground_pts)} | {fps:.1f} FPS"
                )

                keep_running = self._render_visualization(frame, img_pts, ground_pts, est_pose, fps)
                if not keep_running:
                    break

        except rospy.ROSInterruptException:
            pass
        except Exception as e:
            rospy.logfatal(f"Error crítico en nodo de localización: {e}\n{traceback.format_exc()}")
        finally:
            self._cleanup()

    def _cleanup(self):
        rospy.loginfo("Liberando recursos de cámara y ventanas...")
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    node = FieldLocalizationNode()
    node.run()