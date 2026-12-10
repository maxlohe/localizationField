import os
import cv2
import numpy as np
import yaml


# =====================================================
# PARÁMETROS POR DEFECTO DEL FILTRO MCL Y LIKELIHOOD
# =====================================================
DEFAULT_MCL_PARAMS = {
    "num_particles": 600,
    "map_resolution_m": 0.02,      # 2 cm por celda
    "map_margin_m": 1.0,           # Margen exterior alrededor de la cancha
    "sigma_hit_m": 0.15,           # Desviación estándar del sensor (metros)
    "z_hit": 0.90,                 # Peso de detecciones válidas en línea
    "z_rand": 0.10,                # Peso de ruido / falsos positivos (balón, muros)
    "p_rand_base": 0.05,           # Probabilidad uniforme base para outliers
    "outside_map_prob": 0.005,     # Probabilidad para puntos fuera del mapa
    "odom_noise_xy": 0.04,         # Ruido proporcional al desplazamiento lineal
    "odom_noise_theta": 0.06,      # Ruido proporcional al giro angular
    "min_xy_noise_m": 0.05,
    "resample_neff_ratio": 0.60,   # Umbral N_eff / N para disparar remuestreo
    "alpha_slow": 0.01,            # Tasa promedio lento (Augmented MCL)
    "alpha_fast": 0.10,            # Tasa promedio rápido (Augmented MCL)
    "max_random_inject": 0.20,     # Máximo % de partículas aleatorias inyectadas
    "roughening_xy_m": 0.015,      # Jitter traslacional post-remuestreo (m)
    "roughening_theta_rad": 0.02   # Jitter angular post-remuestreo (rad)
}

# Geometría de respaldo si aún no se carga config/field.yaml
DEFAULT_FIELD_CONFIG = {
    "field_length": 9.0,
    "field_width": 6.0,
    "line_width": 0.05,
    "center_circle_radius": 0.75,
    "penalty_area_length": 1.0,
    "penalty_area_width": 3.0,
    "goal_area_length": 0.0,       # 0.0 si la cancha no tiene área chica
    "goal_area_width": 0.0,
    "penalty_mark_distance": 1.5   # 0.0 si no tiene marca de penal
}


def load_field_config(yaml_path=None):
    """Carga las medidas de la cancha desde config/field.yaml o usa valores por defecto."""
    cfg = DEFAULT_FIELD_CONFIG.copy()
    if yaml_path and os.path.exists(yaml_path):
        with open(yaml_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            cfg.update(loaded)
    return cfg


class FieldLikelihoodMap:
    """
    Construye el mapa 2D binario de la cancha a partir de sus medidas reales
    y precalcula el campo de log-verosimilitud (Log-Likelihood Field) mediante
    Transformada de Distancia Euclidiana.
    """

    def __init__(
        self,
        field_config=None,
        yaml_path=None,
        resolution_m=DEFAULT_MCL_PARAMS["map_resolution_m"],
        margin_m=DEFAULT_MCL_PARAMS["map_margin_m"],
        sigma_hit_m=DEFAULT_MCL_PARAMS["sigma_hit_m"],
        z_hit=DEFAULT_MCL_PARAMS["z_hit"],
        z_rand=DEFAULT_MCL_PARAMS["z_rand"],
        p_rand_base=DEFAULT_MCL_PARAMS["p_rand_base"]
    ):
        self.cfg = field_config if field_config is not None else load_field_config(yaml_path)
        self.res = float(resolution_m)
        self.margin = float(margin_m)
        self.sigma_hit = float(sigma_hit_m)
        self.z_hit = float(z_hit)
        self.z_rand = float(z_rand)
        self.p_rand_base = float(p_rand_base)

        self.field_length = float(self.cfg["field_length"])
        self.field_width = float(self.cfg["field_width"])

        self.total_w = self.field_length + 2.0 * self.margin
        self.total_h = self.field_width + 2.0 * self.margin
        self.cols = int(round(self.total_w / self.res))
        self.rows = int(round(self.total_h / self.res))

        # Sistema de coordenadas global: (0, 0) en el centro exacto de la cancha
        # +X hacia portería derecha, +Y hacia arriba
        self.origin_x = self.total_w / 2.0
        self.origin_y = self.total_h / 2.0

        self.line_img = self._rasterize_field()
        self.dist_map_m, self.log_likelihood_map = self._build_likelihood_field()

    def world_to_grid(self, x_m, y_m):
        """Convierte coordenadas métricas globales (X, Y) a índices enteros (gx, gy)."""
        gx = np.round((x_m + self.origin_x) / self.res).astype(np.int32)
        gy = np.round((self.origin_y - y_m) / self.res).astype(np.int32)
        return gx, gy

    def _pt(self, x_m, y_m):
        gx = int(round((x_m + self.origin_x) / self.res))
        gy = int(round((self.origin_y - y_m) / self.res))
        return (gx, gy)

    def _rasterize_field(self):
        """Dibuja en blanco (255) todas las líneas configuradas de la cancha."""
        img = np.zeros((self.rows, self.cols), dtype=np.uint8)

        hl = self.field_length / 2.0
        hw = self.field_width / 2.0
        line_w = float(self.cfg.get("line_width", 0.05))
        thickness_px = max(1, int(round(line_w / self.res)))

        # 1. Líneas de banda y de meta (perímetro exterior)
        cv2.rectangle(img, self._pt(-hl, hw), self._pt(hl, -hw), 255, thickness_px)

        # 2. Línea de medio campo
        cv2.line(img, self._pt(0.0, hw), self._pt(0.0, -hw), 255, thickness_px)

        # 3. Círculo central y punto central
        cc_radius = float(self.cfg.get("center_circle_radius", 0.0))
        if cc_radius > 0.0:
            r_px = max(1, int(round(cc_radius / self.res)))
            cv2.circle(img, self._pt(0.0, 0.0), r_px, 255, thickness_px)
        cv2.circle(img, self._pt(0.0, 0.0), max(1, thickness_px), 255, -1)

        # 4. Áreas grandes (penalty area)
        pa_len = float(self.cfg.get("penalty_area_length", 0.0))
        pa_wid = float(self.cfg.get("penalty_area_width", 0.0))
        if pa_len > 0.0 and pa_wid > 0.0:
            half_pa_w = pa_wid / 2.0
            cv2.rectangle(img, self._pt(-hl, half_pa_w), self._pt(-hl + pa_len, -half_pa_w), 255, thickness_px)
            cv2.rectangle(img, self._pt(hl - pa_len, half_pa_w), self._pt(hl, -half_pa_w), 255, thickness_px)

        # 5. Áreas chicas (goal area)
        ga_len = float(self.cfg.get("goal_area_length", 0.0))
        ga_wid = float(self.cfg.get("goal_area_width", 0.0))
        if ga_len > 0.0 and ga_wid > 0.0:
            half_ga_w = ga_wid / 2.0
            cv2.rectangle(img, self._pt(-hl, half_ga_w), self._pt(-hl + ga_len, -half_ga_w), 255, thickness_px)
            cv2.rectangle(img, self._pt(hl - ga_len, half_ga_w), self._pt(hl, -half_ga_w), 255, thickness_px)

        # 6. Puntos penales
        pm_dist = float(self.cfg.get("penalty_mark_distance", 0.0))
        if pm_dist > 0.0:
            mark_r = max(1, thickness_px)
            cv2.circle(img, self._pt(-hl + pm_dist, 0.0), mark_r, 255, -1)
            cv2.circle(img, self._pt(hl - pm_dist, 0.0), mark_r, 255, -1)

        return img

    def _build_likelihood_field(self):
        """Calcula distancia euclidiana a la línea más cercana y su log-verosimilitud."""
        inv_img = cv2.bitwise_not(self.line_img)
        dist_px = cv2.distanceTransform(inv_img, cv2.DIST_L2, 5)
        dist_m = (dist_px * self.res).astype(np.float32)

        gauss = np.exp(-0.5 * (dist_m ** 2) / (self.sigma_hit ** 2))
        prob_map = self.z_hit * gauss + self.z_rand * self.p_rand_base
        log_prob_map = np.log(np.clip(prob_map, 1e-6, 1.0)).astype(np.float32)

        return dist_m, log_prob_map


class MonteCarloLocalizer:
    """
    Localizador de Monte Carlo (Filtro de Partículas) sobre mapa conocido
    basado en Likelihood Fields.
    """

    def __init__(self, likelihood_map: FieldLikelihoodMap, params=None):
        self.map = likelihood_map
        self.params = DEFAULT_MCL_PARAMS.copy()
        if params:
            self.params.update(params)

        self.N = int(self.params["num_particles"])
        self.particles = np.zeros((self.N, 3), dtype=np.float32)  # [x, y, theta]
        self.weights = np.ones(self.N, dtype=np.float32) / self.N

        self.log_outside_prob = float(np.log(self.params["outside_map_prob"]))

        # Variables de Augmented MCL para detección de pérdida / secuestro
        self.w_slow = 0.0
        self.w_fast = 0.0

        self.init_uniform()

    @staticmethod
    def _wrap_angle(angles):
        return (angles + np.pi) % (2.0 * np.pi) - np.pi

    def init_uniform(self, half_field_only=False, side=-1):
        """
        Inicializa partículas uniformemente en toda la cancha (localización global).
        Si half_field_only=True, restringe a la mitad izquierda (side=-1) o derecha (side=1).
        """
        hl = self.map.field_length / 2.0
        hw = self.map.field_width / 2.0

        if half_field_only:
            x_min, x_max = (-hl, 0.0) if side < 0 else (0.0, hl)
        else:
            x_min, x_max = -hl, hl

        self.particles[:, 0] = np.random.uniform(x_min, x_max, self.N)
        self.particles[:, 1] = np.random.uniform(-hw, hw, self.N)
        self.particles[:, 2] = np.random.uniform(-np.pi, np.pi, self.N)
        self.weights.fill(1.0 / self.N)
        self.w_slow = 0.0
        self.w_fast = 0.0

    def init_gaussian(self, x_m, y_m, theta_rad, std_xy_m=0.25, std_theta_rad=0.20):
        """Inicializa partículas alrededor de una pose conocida (pose tracking / initialpose)."""
        self.particles[:, 0] = np.random.normal(x_m, std_xy_m, self.N)
        self.particles[:, 1] = np.random.normal(y_m, std_xy_m, self.N)
        self.particles[:, 2] = self._wrap_angle(np.random.normal(theta_rad, std_theta_rad, self.N))
        self.weights.fill(1.0 / self.N)
        self.w_slow = 0.0
        self.w_fast = 0.0

    def motion_update(self, dx_m, dy_m, dtheta_rad):
        """
        Predicción: desplaza cada partícula usando el incremento de odometría
        en el marco local del robot (dx adelante, dy izquierda, dtheta giro) + ruido.
        """
        dist = float(np.hypot(dx_m, dy_m))
        abs_rot = abs(float(dtheta_rad))

        noise_xy = self.params["odom_noise_xy"]
        noise_t = self.params["odom_noise_theta"]
        min_xy = float(self.params.get("min_xy_noise_m", 0.0))

        # Si no hay desplazamiento ni rotación ni difusión mínima configurada, salir
        if dist < 1e-5 and abs_rot < 1e-5 and min_xy < 1e-5:
            return

        std_x = max(min_xy, noise_xy * (dist + 0.02))
        std_y = max(min_xy, noise_xy * (dist + 0.02))
        std_t = noise_t * (abs_rot + 0.5 * dist + 0.01)

        noisy_dx = dx_m + np.random.normal(0.0, std_x, self.N)
        noisy_dy = dy_m + np.random.normal(0.0, std_y, self.N)
        noisy_dt = dtheta_rad + np.random.normal(0.0, std_t, self.N)
        
    def sensor_update(self, ground_pts):
        """
        Corrección: actualiza los pesos de las partículas evaluando ground_pts
        (ndarray de forma (M, 2) en metros respecto al robot) en el Likelihood Field.
        """
        if ground_pts is None or len(ground_pts) == 0:
            return

        obs = np.asarray(ground_pts, dtype=np.float32).reshape(-1, 2)
        zx = obs[:, 0][None, :]  # (1, M)
        zy = obs[:, 1][None, :]  # (1, M)

        px = self.particles[:, 0][:, None]  # (N, 1)
        py = self.particles[:, 1][:, None]  # (N, 1)
        cos_t = np.cos(self.particles[:, 2])[:, None]
        sin_t = np.sin(self.particles[:, 2])[:, None]

        # Transformación rígida 2D vectorizada al mapa global: (N, M)
        world_x = px + zx * cos_t - zy * sin_t
        world_y = py + zx * sin_t + zy * cos_t

        gx, gy = self.map.world_to_grid(world_x, world_y)

        valid = (
            (gx >= 0)
            & (gx < self.map.cols)
            & (gy >= 0)
            & (gy < self.map.rows)
        )

        log_probs = np.full(gx.shape, self.log_outside_prob, dtype=np.float32)
        log_probs[valid] = self.map.log_likelihood_map[gy[valid], gx[valid]]

        # Log-verosimilitud total por partícula (normalizada por sqrt(M) para evitar
        # colapso excesivo cuando se detectan muchos puntos en un solo frame)
        num_obs = float(obs.shape[0])
        total_log_w = np.sum(log_probs, axis=1) / max(1.0, np.sqrt(num_obs / 10.0))

        # Estabilización numérica Log-Sum-Exp
        max_log = float(np.max(total_log_w))
        unnorm_weights = np.exp(total_log_w - max_log)

        # Actualizar promedios móviles para Augmented MCL
        w_avg = float(np.mean(unnorm_weights))
        if self.w_slow == 0.0:
            self.w_slow = w_avg
            self.w_fast = w_avg
        else:
            self.w_slow += self.params["alpha_slow"] * (w_avg - self.w_slow)
            self.w_fast += self.params["alpha_fast"] * (w_avg - self.w_fast)

        weight_sum = float(np.sum(unnorm_weights))
        if weight_sum > 0.0 and np.isfinite(weight_sum):
            self.weights = unnorm_weights / weight_sum
        else:
            self.weights.fill(1.0 / self.N)

    def resample(self):
        """
        Low-Variance Resampling con inyección adaptativa de partículas aleatorias
        (Augmented MCL) y jitter suave.
        """
        n_eff = 1.0 / float(np.sum(self.weights ** 2))
        if n_eff > self.N * self.params["resample_neff_ratio"]:
            return False

        p_inject = max(0.0, 1.0 - (self.w_fast / (self.w_slow + 1e-9)))
        p_inject = min(p_inject, self.params["max_random_inject"])

        new_particles = np.empty_like(self.particles)
        cumsum = np.cumsum(self.weights)
        cumsum[-1] = 1.0

        step = 1.0 / self.N
        r = np.random.uniform(0.0, step)
        positions = r + np.arange(self.N, dtype=np.float32) * step
        indices = np.searchsorted(cumsum, positions)

        rand_mask = np.random.random(self.N) < p_inject
        n_rand = int(np.sum(rand_mask))

        new_particles[~rand_mask] = self.particles[indices[~rand_mask]]
        if n_rand > 0:
            hl = self.map.field_length / 2.0
            hw = self.map.field_width / 2.0
            new_particles[rand_mask, 0] = np.random.uniform(-hl, hl, n_rand)
            new_particles[rand_mask, 1] = np.random.uniform(-hw, hw, n_rand)
            new_particles[rand_mask, 2] = np.random.uniform(-np.pi, np.pi, n_rand)

        # Jitter (roughening) para mantener diversidad espacial
        jitter_xy = self.params["roughening_xy_m"]
        jitter_t = self.params["roughening_theta_rad"]
        new_particles[:, 0] += np.random.normal(0.0, jitter_xy, self.N)
        new_particles[:, 1] += np.random.normal(0.0, jitter_xy, self.N)
        new_particles[:, 2] = self._wrap_angle(
            new_particles[:, 2] + np.random.normal(0.0, jitter_t, self.N)
        )

        self.particles = new_particles
        self.weights.fill(1.0 / self.N)
        return True

    def step(self, ground_pts, dx_m=0.0, dy_m=0.0, dtheta_rad=0.0):
        """
        Ejecuta un ciclo completo (predicción -> corrección -> remuestreo)
        y devuelve la pose estimada (x, y, theta).
        """
        self.motion_update(dx_m, dy_m, dtheta_rad)
        if ground_pts is not None and len(ground_pts) > 0:
            self.sensor_update(ground_pts)
            self.resample()
        return self.get_estimated_pose()

    def get_estimated_pose(self):
        """Calcula la pose promedio ponderada (x_m, y_m, theta_rad)."""
        x_est = float(np.sum(self.particles[:, 0] * self.weights))
        y_est = float(np.sum(self.particles[:, 1] * self.weights))
        sin_sum = float(np.sum(np.sin(self.particles[:, 2]) * self.weights))
        cos_sum = float(np.sum(np.cos(self.particles[:, 2]) * self.weights))
        theta_est = float(np.arctan2(sin_sum, cos_sum))
        return x_est, y_est, theta_est

    def get_pose_covariance(self):
        """
        Calcula la covarianza 3x3 [x, y, theta] ponderada de la nube de partículas.
        Útil para llenar mensajes PoseWithCovarianceStamped en ROS.
        """
        x_est, y_est, theta_est = self.get_estimated_pose()
        dx = self.particles[:, 0] - x_est
        dy = self.particles[:, 1] - y_est
        dt = self._wrap_angle(self.particles[:, 2] - theta_est)

        diffs = np.vstack((dx, dy, dt))  # (3, N)
        cov = (diffs * self.weights[None, :]) @ diffs.T
        return cov.astype(np.float64)


# =====================================================================
# Prueba unitaria offline (simulación sintética sin ROS)
# =====================================================================
if __name__ == "__main__":
    yaml_file = os.path.join(os.path.dirname(__file__), "..", "config", "field.yaml")
    field_map = FieldLikelihoodMap(yaml_path=yaml_file)
    mcl = MonteCarloLocalizer(field_map)

    # Pose real simulada del robot: x = -1.5m, y = 0.0m, mirando hacia +X (0 rad)
    true_pose = (-1.5, 0.0, 0.0)
    mcl.init_gaussian(*true_pose, std_xy_m=0.4, std_theta_rad=0.3)

    # Simular observación de la línea de medio campo (que está a 1.5m adelante)
    # y líneas laterales (a +3.0m y -3.0m en Y)
    fake_ground_pts = np.array([
        [1.5, -1.0], [1.5, -0.5], [1.5, 0.0], [1.5, 0.5], [1.5, 1.0],
        [0.5, 3.0], [1.0, 3.0], [0.5, -3.0], [1.0, -3.0]
    ], dtype=np.float32)

    for i in range(15):
        est_x, est_y, est_th = mcl.step(fake_ground_pts, dx_m=0.0, dy_m=0.0, dtheta_rad=0.0)

    print(f"Pose real:     x={true_pose[0]:.3f}, y={true_pose[1]:.3f}, th={true_pose[2]:.3f}")
    print(f"Pose estimada: x={est_x:.3f}, y={est_y:.3f}, th={est_th:.3f}")

    # Visualizar el mapa de distancias y las partículas
    vis = cv2.cvtColor(field_map.line_img, cv2.COLOR_GRAY2BGR)
    gx, gy = field_map.world_to_grid(mcl.particles[:, 0], mcl.particles[:, 1])
    for px, py in zip(gx, gy):
        if 0 <= px < field_map.cols and 0 <= py < field_map.rows:
            cv2.circle(vis, (int(px), int(py)), 2, (0, 0, 255), -1)

    ex, ey = field_map.world_to_grid(np.array([est_x]), np.array([est_y]))
    cv2.circle(vis, (int(ex[0]), int(ey[0])), 6, (0, 255, 0), -1)

    cv2.imshow("Test core/mcl_localizer.py", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()