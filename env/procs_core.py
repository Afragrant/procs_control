import numpy as np
from scipy.linalg import cho_factor, cho_solve

PANTOGRAPH = 1  # 1 = DSA380; 2 = DSA250; 3 = TSG18F
RIGID_OVERHEAD_CONTACT_SYSTEM = 1
SPEED_KMH = 200  # [km/h]
NM = 200
DT_BASE = 1e-3  # [s]，物理积分步长；控制周期由环境的 frame_skip 决定
G = 9.8  # [m/s²]

# KS 为受电弓–接触网之间的接触弹簧刚度
KS = 82300  # 接触刚度 [N/m]
ALPHA_C = 0.0125
BETA_C = 0.0001

N_SKIP_SPANS = 8

MAX_NEWTON_ITER = 10  # 每步接触 Newton / 有效集迭代最大次数

WEAR_AMPLITUDE = 0.0  # [0.2e-3, 3e-3] m
WEAR_WAVELENGTH = 0.0  # [0.4, 1.2] m


BUSBAR_JOINT_OFFSET = 0.0  # [m]


def target_contact_force(speed_kmh: float) -> float:
    return 0.00097 * float(speed_kmh) ** 2 + 70.0


def uplift_force(speed_kmh: float) -> float:
    return 0.00097 * float(speed_kmh) ** 2 + 100.0


def actuator_force(command_n: float, delta: float = 1.0, bias_n: float = 0.0) -> float:
    return float(delta) * float(command_n) + float(bias_n)


def contact_wire_wear(
    x,
    A_w: float = WEAR_AMPLITUDE,
    lambda_w: float = WEAR_WAVELENGTH,
):
    return 0.5 * A_w * (1.0 - np.cos(2.0 * np.pi * x / lambda_w))


def contact_penetration(
    y_pantograph: float, y_contact_wire: float, wear_depth: float = 0.0
) -> float:
    return y_pantograph - y_contact_wire - wear_depth


def rigid_overhead_contact_system_params(
    rigid_overhead_contact_system: int, N_spans: int | None = None
):
    """返回指定刚性接触网预设的结构参数。

    返回 (L, N, rhoA, EI, KEQ, MEQ, MZ, L_MZ).
    """
    table = {
        1: (8.0, 30, 8.1, 1.7e5, 6.7e7, 7.0, 2.84, 12.0),  # case 1
        2: (8.5, 30, 7.1, 2.7e5, 6e5, 7.0, 2.84, 12.0),  # case 2
        3: (8.0, 30, 7.25, 2.69e5, 6e4, 7.0, 2.84, 12.0),  # case 3
    }
    L, N_default, rhoA, EI, KEQ, MEQ, MZ, L_MZ = table[rigid_overhead_contact_system]
    N = int(N_spans) if N_spans is not None else N_default
    return L, N, rhoA, EI, KEQ, MEQ, MZ, L_MZ


def pantograph_params(ptype: int):
    """返回所选受电弓的 (m1,m2,m3, k1,k2,k3, c1,c2,c3)。"""
    table = {
        1: (7.12, 6.00, 5.80, 9430.0, 14100.0, 0.1, 0, 0, 70.0),  # DSA380
        2: (7.51, 5.855, 4.645, 8380.0, 6200.0, 80.0, 0, 0, 70),  # DSA250
        3: (10.31, 6.15, 15.30, 53415.8, 6754.2, 40687.0, 29.60, 0.20, 1.14),  # TSG18F
    }
    return table[ptype]


def estimated_contact_force(
    head_acceleration: float,
    upper_frame_acceleration: float,
    head_minus_lower_m: float,
    pantograph: int,
) -> float:
    m1, m2, _m3, k1, k2, _k3, _c1, _c2, _c3 = pantograph_params(int(pantograph))
    head_compression = (
        m2 * float(upper_frame_acceleration) + k2 * float(head_minus_lower_m)
    ) / (k1 + k2)
    force = -m1 * float(head_acceleration) - k1 * head_compression
    return max(0.0, force)


def compute_busbar_positions(
    LS: float, l_mz: float, offset: float = BUSBAR_JOINT_OFFSET
) -> np.ndarray:
    """返回等间距布置下的汇流排接头位置。"""
    return np.arange(offset, LS, l_mz, dtype=float)


class ProcsCore:
    def __init__(
        self,
        rigid_overhead_contact_system: int = RIGID_OVERHEAD_CONTACT_SYSTEM,
        pantograph: int = PANTOGRAPH,
        speed_kmh: float = SPEED_KMH,  # 车速 [km/h]
        NM: int = NM,  # 接触网模态数
        N_spans: int = 30,  # 跨数
        dt_base: float = DT_BASE,  # 时间步长 [s]
        irregularity: bool = False,
        wear_amplitude: float = 0.0,  # 接触线磨耗幅值 [m]
        wear_wavelength: float = WEAR_WAVELENGTH,  # 接触线磨耗波长 [m]
        busbar_joint_offset: float = BUSBAR_JOINT_OFFSET,
        max_newton_iter: int = MAX_NEWTON_ITER,
        skip_spans: int = N_SKIP_SPANS,
    ):
        NM = int(NM)
        N_spans = int(N_spans)
        max_newton_iter = int(max_newton_iter)
        skip_spans = int(skip_spans)

        self.max_newton_iter = max_newton_iter
        self.skip_spans = skip_spans
        self.wear_amplitude = float(wear_amplitude)
        self.wear_wavelength = float(wear_wavelength)
        self.irregularity = bool(irregularity)
        self.dt = float(dt_base)

        self.L, self.N, self.rhoA, self.EI, self.KEQ, self.MEQ, self.MZ, self.L_MZ = (
            rigid_overhead_contact_system_params(rigid_overhead_contact_system, N_spans)
        )
        (
            self.m1,
            self.m2,
            self.m3,
            self.k1,
            self.k2,
            self.k3,
            self.c1,
            self.c2,
            self.c3,
        ) = pantograph_params(pantograph)
        self.F0 = uplift_force(speed_kmh)
        self.LS = self.L * self.N
        self.M_p = np.diag([self.m1, self.m2, self.m3])
        self.C_p = np.array(
            [
                [self.c1, -self.c1, 0],
                [-self.c1, self.c1 + self.c2, -self.c2],
                [0, -self.c2, self.c2 + self.c3],
            ],
            dtype=float,
        )
        self.K_p = np.array(
            [
                [self.k1, -self.k1, 0],
                [-self.k1, self.k1 + self.k2, -self.k2],
                [0, -self.k2, self.k2 + self.k3],
            ],
            dtype=float,
        )
        modes = np.arange(1, NM + 1, dtype=float)
        self.modes = modes
        self.norm_factor = np.sqrt(2.0 / (self.rhoA * self.LS))
        self.omega_n = (modes * np.pi / self.LS) ** 2 * np.sqrt(self.EI / self.rhoA)
        x_j = self.L * np.arange(1, self.N, dtype=float)
        Phi_sup = self.norm_factor * np.sin(np.outer(modes * np.pi / self.LS, x_j))
        M_add_sup = self.MEQ * Phi_sup @ Phi_sup.T
        K_add_sup = self.KEQ * Phi_sup @ Phi_sup.T
        x_mz = compute_busbar_positions(
            self.LS, l_mz=self.L_MZ, offset=busbar_joint_offset
        )
        Phi_mz = self.norm_factor * np.sin(np.outer(modes * np.pi / self.LS, x_mz))
        M_add_mz = self.MZ * Phi_mz @ Phi_mz.T
        self.M_cat = np.eye(NM) + M_add_sup + M_add_mz
        self.K_cat = np.diag(self.omega_n**2) + K_add_sup
        self.C_cat = ALPHA_C * self.M_cat + BETA_C * self.K_cat
        int_sin = (self.LS / (modes * np.pi)) * (1.0 - np.cos(modes * np.pi))
        F_grav_beam = -self.rhoA * G * self.norm_factor * int_sin
        F_grav_sup = -self.MEQ * G * Phi_sup.sum(axis=1)
        F_grav_mz = -self.MZ * G * Phi_mz.sum(axis=1)
        F_gravity = F_grav_beam + F_grav_sup + F_grav_mz

        # 找形等效：悬挂点静态位移归零
        n_sup = Phi_sup.shape[1]
        KKT = np.block(
            [
                [np.diag(self.omega_n**2), Phi_sup],
                [Phi_sup.T, np.zeros((n_sup, n_sup))],
            ]
        )
        sol = np.linalg.solve(KKT, np.concatenate([F_gravity, np.zeros(n_sup)]))
        self.q_static = sol[:NM]
        F_pre = np.diag(self.omega_n**2) @ self.q_static - F_gravity
        F_gravity = F_gravity + F_pre

        n_dof = 3 + NM
        self.n_dof = n_dof
        self.M_sys = np.zeros((n_dof, n_dof))
        self.C_sys = np.zeros((n_dof, n_dof))
        self.K_sys = np.zeros((n_dof, n_dof))
        self.M_sys[:3, :3] = self.M_p
        self.M_sys[3:, 3:] = self.M_cat
        self.C_sys[:3, :3] = self.C_p
        self.C_sys[3:, 3:] = self.C_cat
        self.K_sys[:3, :3] = self.K_p
        self.K_sys[3:, 3:] = self.K_cat
        K_cat_inv = np.linalg.solve(self.K_cat, np.eye(NM))
        c_cat_mean = np.trace(K_cat_inv) / (self.rhoA * self.LS)
        S_p = 1.0 / KS + 1.0 / self.k1 + 1.0 / self.k2 + c_cat_mean
        if self.LS > 2 * N_SKIP_SPANS * self.L:
            x_grid = np.linspace(
                N_SKIP_SPANS * self.L,
                self.LS - N_SKIP_SPANS * self.L,
                4096,
            )
        else:
            x_grid = np.linspace(0.0, self.LS, 4096)
        phi_grid = self.norm_factor * np.sin(np.outer(modes * np.pi / self.LS, x_grid))
        u_mean = float(np.mean(phi_grid.T @ self.q_static))
        self._uplift_compliance = S_p
        self._wire_static_mean = u_mean
        self.F_base = np.zeros(n_dof)
        self.F_base[3:] = F_gravity

        self.beta_nm, gamma_nm = 0.25, 0.5
        self.a0 = 1.0 / (self.beta_nm * self.dt * self.dt)
        self.a1 = gamma_nm / (self.beta_nm * self.dt)
        self.a2 = 1.0 / (self.beta_nm * self.dt)
        self.a3 = 1.0 / (2.0 * self.beta_nm) - 1.0
        self.a4 = gamma_nm / self.beta_nm - 1.0
        self.a5 = self.dt * (gamma_nm / (2.0 * self.beta_nm) - 1.0)
        self.a6 = self.dt * (1.0 - gamma_nm)
        self.a7 = gamma_nm * self.dt

        self.cP = cho_factor(
            self.K_sys + self.a0 * self.M_sys + self.a1 * self.C_sys,
            check_finite=True,
        )

        self.w_buf = np.zeros(n_dof)
        self.w_buf[0] = 1.0

        self._set_uplift_force(self.F0)

        self.reset(speed_kmh=speed_kmh, wear_amplitude=wear_amplitude)

    def _set_uplift_force(self, force_N: float) -> None:
        """更新速度相关抬升力及与其一致的静态初始状态。"""
        self.F0 = float(force_N)
        self.F_p = np.array([0.0, 0.0, self.F0], dtype=float)
        y3_reference = self.F0 * self._uplift_compliance + self._wire_static_mean
        self.F_p_eff = self.F_p.copy()
        self.F_p_eff[2] += self.k3 * y3_reference
        self.F_base[:3] = self.F_p_eff

        Y = np.zeros(self.n_dof)
        Y[3:] = self.q_static
        phi_0 = self.phi_at(0.0)
        u_c_0 = phi_0 @ self.q_static
        K_p_static = self.K_p.copy()
        K_p_static[0, 0] += KS
        Y[:3] = np.linalg.solve(
            K_p_static, self.F_p_eff + np.array([KS * u_c_0, 0.0, 0.0])
        )

        Kc0 = np.zeros((self.n_dof, self.n_dof))
        Kc0[0, 0] = KS
        Kc0[0, 3:] = -KS * phi_0
        Kc0[3:, 0] = -KS * phi_0
        Kc0[3:, 3:] = KS * np.outer(phi_0, phi_0)
        self._Y0 = Y
        self._V0 = np.zeros(self.n_dof)
        self._A0 = np.linalg.solve(self.M_sys, self.F_base - (self.K_sys + Kc0) @ Y)

    def reset(
        self,
        speed_kmh: float,
        wear_amplitude: float,
    ):

        self.wear_amplitude = float(wear_amplitude)

        speed_kmh = float(speed_kmh)
        v = speed_kmh / 3.6
        n_steps = int(np.floor(self.LS / v / self.dt)) + 1
        t_vec = np.arange(n_steps, dtype=float) * self.dt
        x_vec = v * t_vec
        k_start = int(np.searchsorted(x_vec, self.skip_spans * self.L, side="left"))
        k_end = int(
            np.searchsorted(x_vec, self.LS - self.skip_spans * self.L, side="right")
        )

        self.speed_kmh = speed_kmh
        self.v = v
        self.t_vec = t_vec
        self.x_vec = x_vec
        self.k_start = k_start
        self.k_end = k_end
        force_N = uplift_force(speed_kmh)
        if not np.isclose(self.F0, force_N):
            self._set_uplift_force(force_N)

        self.Y = self._Y0.copy()
        self.V = self._V0.copy()
        self.A = self._A0.copy()
        # 推进指针：0 已初始化，下一步从 1 开始
        self.k = 1
        # x=0 处磨耗深度为 0，与是否启用磨耗无关
        phi_0 = self.phi_at(0.0)
        u_c_0 = float(phi_0 @ self.Y[3:])
        rel = contact_penetration(self.Y[0], u_c_0, 0.0)
        self.fc = KS * rel if rel > 0.0 else 0.0

    def phi_at(self, x: float) -> np.ndarray:
        return self.norm_factor * np.sin(self.modes * np.pi * x / self.LS)

    def current_observation(self) -> np.ndarray:
        # 弓头/上框架/下框架加速度，弓头−下框架位移，车速
        return np.array(
            [self.A[0], self.A[1], self.A[2], self.Y[0] - self.Y[2], self.v],
            dtype=np.float64,
        )

    def advance(self, n_steps: int, a: float = 0.0) -> dict:
        n_steps = int(n_steps)

        a = float(a)

        F_base = self.F_base.copy()
        F_base[2] += a

        k0 = self.k
        contact_force = np.empty(n_steps)
        signed_force = np.empty(n_steps)

        for i in range(n_steps):
            if self.k >= self.k_end:
                # 到达终点，截断返回
                return self._history_slice(k0, i, contact_force, signed_force)

            xc = self.x_vec[self.k]
            phi = self.phi_at(xc)
            w_cw = (
                contact_wire_wear(xc, self.wear_amplitude, self.wear_wavelength)
                if self.irregularity
                else 0.0
            )

            Ft_base = (
                F_base
                + self.M_sys @ (self.a0 * self.Y + self.a2 * self.V + self.a3 * self.A)
                + self.C_sys @ (self.a1 * self.Y + self.a4 * self.V + self.a5 * self.A)
            )

            # Newton / 有效集迭代
            Y_new = (
                self.Y
                + self.dt * self.V
                + (0.5 - self.beta_nm) * self.dt * self.dt * self.A
            )
            in_contact = contact_penetration(Y_new[0], phi @ Y_new[3:], w_cw) > 0.0
            z = None

            for _ in range(self.max_newton_iter):
                if in_contact:
                    self.w_buf[3:] = -phi
                    if w_cw != 0.0:
                        Ft = Ft_base.copy()
                        Ft[0] += KS * w_cw
                        Ft[3:] -= KS * phi * w_cw
                    else:
                        Ft = Ft_base
                    if z is None:
                        z = cho_solve(self.cP, self.w_buf, check_finite=True)
                    u = cho_solve(self.cP, Ft, check_finite=True)
                    Y_new = (
                        u - KS * (self.w_buf @ u) / (1.0 + KS * (self.w_buf @ z)) * z
                    )
                else:
                    Y_new = cho_solve(self.cP, Ft_base, check_finite=True)

                gap = contact_penetration(Y_new[0], phi @ Y_new[3:], w_cw)
                in_contact_new = gap > 0.0
                if in_contact == in_contact_new:
                    break
                in_contact = in_contact_new
            else:
                raise FloatingPointError(
                    f"contact active-set failed to converge at step k={self.k} "
                    f"after {self.max_newton_iter} iterations"
                )

            u_c_new = phi @ Y_new[3:]
            A_new = self.a0 * (Y_new - self.Y) - self.a2 * self.V - self.a3 * self.A
            self.V = self.V + self.a6 * self.A + self.a7 * A_new
            self.A = A_new
            self.Y = Y_new

            rel = contact_penetration(self.Y[0], u_c_new, w_cw)
            signed = KS * rel
            fc = max(0.0, signed)
            self.fc = fc

            contact_force[i] = fc
            signed_force[i] = signed

            self.k += 1

        return self._history_slice(k0, n_steps, contact_force, signed_force)

    def _history_slice(
        self,
        k0: int,
        n_actual: int,
        contact_force: np.ndarray,
        signed_force: np.ndarray,
    ) -> dict:
        return {
            "n_actual": n_actual,
            "contact_force": contact_force[:n_actual],
            "contact_force_signed": signed_force[:n_actual],
            "time_s": self.t_vec[k0 : k0 + n_actual].copy(),
            "position_m": self.x_vec[k0 : k0 + n_actual].copy(),
        }

    def done(self) -> bool:
        return self.k >= self.k_end
