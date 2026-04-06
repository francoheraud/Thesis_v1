import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import cont2discrete
import casadi as ca
import do_mpc


# Disturbance / setpoint / renewable profiles

# gaussians
def T_ext_func(t, ave=33.0, amp1=0.1, amp2=8.0):
    return ave + amp1 * np.sin(2 * np.pi * t * 0.6) + amp2 * np.exp(-0.05 * (t - 12.0) ** 2)

def Q_rad_func(t):
    return 5.0 * np.exp(-0.02 * (t - 12.0) ** 2)

def Q_conv_func(t):
    return 2.0 * np.exp(-0.02 * (t - 12.0) ** 2)

def T_set_func(t):
    return 24.0

def P_pv_func(t):
    return 8.0 * np.exp(-0.08 * (t - 12.0) ** 2)


# Continuous-time plant model
def build_matrices():
    C_w    = 1.0
    C_in   = 1.0
    C_int  = 1.0

    R_e1   = 1.0
    R_e2   = 1.0
    R_e3   = 1.0
    R_int1 = 1.0
    R_int2 = 1.0
    R_win  = 1.0

    A = np.array([
        [-(1/(C_w*R_e1) + 1/(C_w*R_e2)),   1/(C_w*R_e2),                         0,                        0,                        0],
        [ 1/(C_w*R_e2),                   -(1/(C_w*R_e2) + 1/(C_w*R_e3)),       1/(C_w*R_e3),             0,                        0],
        [ 0,                               1/(C_in*R_e3),                      -(1/(C_in*R_e3) + 1/(C_in*R_int1) + 1/(C_in*R_win)),  1/(C_in*R_int1),         0],
        [ 0,                               0,                                    1/(C_int*R_int1),        -(1/(C_int*R_int1) + 1/(C_int*R_int2)),  1/(C_int*R_int2)],
        [ 0,                               0,                                    0,                        1/(C_int*R_int2),        -1/(C_int*R_int2)]
    ], dtype=float)

    # Full input vector:
    # [T_ext, T_ext_f, Q_rad, Q_conv, Q_hc]
    B = np.array([
        [1/(C_w*R_e1),   0,                 0,         0,         0],
        [0,              0,                 0,         0,         0],
        [0,              1/(C_in*R_win),    0,         1/C_in,    1/C_in],
        [0,              0,                 1/C_int,   0,         0],
        [0,              0,                 1/C_int,   0,         0]
    ], dtype=float)

    return A, B


# Fast discrete plant for baseline controllers
def build_discrete_plant(A, B, t_step):
    Ad, Bd, _, _, _ = cont2discrete(
        (A, B, np.eye(A.shape[0]), np.zeros((A.shape[0], B.shape[1]))),
        t_step
    )
    return Ad, Bd



def build_do_mpc_model(A, B, cop=3.0):
    model = do_mpc.model.Model('continuous')

    # States
    Te1   = model.set_variable('_x', 'Te1')
    Te2   = model.set_variable('_x', 'Te2')
    Tin   = model.set_variable('_x', 'Tin')
    Tint1 = model.set_variable('_x', 'Tint1')
    Tint2 = model.set_variable('_x', 'Tint2')

    x = ca.vertcat(Te1, Te2, Tin, Tint1, Tint2)

    # Manipulated variable
    Q_hc = model.set_variable('_u', 'Q_hc')

    # Time-varying parameters
    T_ext   = model.set_variable('_tvp', 'T_ext')
    T_ext_f = model.set_variable('_tvp', 'T_ext_f')
    Q_rad   = model.set_variable('_tvp', 'Q_rad')
    Q_conv  = model.set_variable('_tvp', 'Q_conv')
    T_set   = model.set_variable('_tvp', 'T_set')
    P_pv    = model.set_variable('_tvp', 'P_pv')

    d = ca.vertcat(T_ext, T_ext_f, Q_rad, Q_conv, Q_hc)
    rhs = ca.mtimes(A, x) + ca.mtimes(B, d)

    model.set_rhs('Te1',   rhs[0])
    model.set_rhs('Te2',   rhs[1])
    model.set_rhs('Tin',   rhs[2])
    model.set_rhs('Tint1', rhs[3])
    model.set_rhs('Tint2', rhs[4])

    Q_hc_abs = ca.fabs(Q_hc)
    P_elec = Q_hc_abs / cop
    P_grid = ca.fmax(P_elec - P_pv, 0.0)

    model.set_expression('T_error', Tin - T_set)
    model.set_expression('Q_hc_abs', Q_hc_abs)
    model.set_expression('P_elec', P_elec)
    model.set_expression('P_grid', P_grid)

    model.setup()
    return model


# -----------------------------
# MPC setup
# -----------------------------
def build_mpc(model, t_step=0.05, n_horizon=230):
    mpc = do_mpc.controller.MPC(model)

    setup_mpc = {
        'n_horizon': n_horizon,
        't_step': t_step,
        'state_discretization': 'collocation',
        'collocation_type': 'radau',
        'collocation_deg': 2,
        'collocation_ni': 2,
        'store_full_solution': True,
    }
    mpc.set_param(**setup_mpc)

    Tin = model.x['Tin']
    P_grid = model.aux['P_grid']
    P_elec = model.aux['P_elec']

    # Comfort band
    T_lo = 23.0
    T_hi = 25.0

    # Soft comfort violation penalties
    too_hot = ca.fmax(Tin - T_hi, 0.0)
    too_cold = ca.fmax(T_lo - Tin, 0.0)

    # Multi-objective stage cost:
    # 1) stay in comfort band
    # 2) reduce grid import
    # 3) avoid gratuitous total energy use
    lterm = (
        7000.0 * too_hot**2 +
         500.0 * too_cold**2 +
          100.0 * P_grid +
           1.0 * P_elec
    )

    # Terminal cost: just keep final state comfortable
    mterm = (
        1000.0 * too_hot**2 +
         500.0 * too_cold**2
    )

    mpc.set_objective(mterm=mterm, lterm=lterm)

    # Small move penalty
    mpc.set_rterm(Q_hc=0.0)

    # set bounds of cooling hvac input
    mpc.bounds['lower', '_u', 'Q_hc'] = -30.0
    mpc.bounds['upper', '_u', 'Q_hc'] = 0.0

    tvp_template = mpc.get_tvp_template()

    def tvp_fun(t_now):
        for k in range(n_horizon + 1):
            t_pred = t_now + k * t_step
            tvp_template['_tvp', k, 'T_ext'] = T_ext_func(t_pred)
            tvp_template['_tvp', k, 'T_ext_f'] = T_ext_func(t_pred)
            tvp_template['_tvp', k, 'Q_rad'] = Q_rad_func(t_pred)
            tvp_template['_tvp', k, 'Q_conv'] = Q_conv_func(t_pred)
            tvp_template['_tvp', k, 'T_set'] = T_set_func(t_pred)
            tvp_template['_tvp', k, 'P_pv'] = P_pv_func(t_pred)
        return tvp_template

    mpc.set_tvp_fun(tvp_fun)
    mpc.setup()
    return mpc

# Simulator setup
def build_simulator(model, t_step=0.05):
    simulator = do_mpc.simulator.Simulator(model)
    simulator.set_param(t_step=t_step)

    tvp_template = simulator.get_tvp_template()

    def tvp_fun(t_now):
        tvp_template['T_ext'] = T_ext_func(t_now)
        tvp_template['T_ext_f'] = T_ext_func(t_now)
        tvp_template['Q_rad'] = Q_rad_func(t_now)
        tvp_template['Q_conv'] = Q_conv_func(t_now)
        tvp_template['T_set'] = T_set_func(t_now)
        tvp_template['P_pv'] = P_pv_func(t_now)
        return tvp_template

    simulator.set_tvp_fun(tvp_fun)
    simulator.setup()
    return simulator


# On/off baseline (fast discrete-time)
def simulate_onoff_fast(Ad, Bd, x0, t_final, t_step, Tin_ref=24.0):
    n_steps = int(t_final / t_step)

    t_hist = [0.0]
    x_hist = [x0.copy()]
    u_hist = []

    x = x0.copy()

    for k in range(n_steps):
        t_now = k * t_step
        Tin = x[2]

        Q_hc = -30.0 if Tin > Tin_ref else 0.0

        u_vec = np.array([
            T_ext_func(t_now),
            T_ext_func(t_now),
            Q_rad_func(t_now),
            Q_conv_func(t_now),
            Q_hc
        ], dtype=float)

        x = Ad @ x + Bd @ u_vec

        u_hist.append(Q_hc)
        x_hist.append(x.copy())
        t_hist.append((k + 1) * t_step)

    return np.array(t_hist), np.array(x_hist), np.array(u_hist)


# -----------------------------
# PID baseline (fast discrete-time)
# -----------------------------
def simulate_pid_fast(
    Ad, Bd, x0, t_final, t_step, Tin_ref=24.0,
    kp=36.0, ki=40.0, kd=1.0,
    umin=-30.0, umax=0.0,
    integral_min=-200.0, integral_max=200.0
):
    n_steps = int(t_final / t_step)

    t_hist = [0.0]
    x_hist = [x0.copy()]
    u_hist = []

    x = x0.copy()
    integral = 0.0
    prev_err = Tin_ref - x[2]

    for k in range(n_steps):
        t_now = k * t_step
        Tin = x[2]

        err = Tin_ref - Tin

        integral += err * t_step
        integral = np.clip(integral, integral_min, integral_max)

        derivative = (err - prev_err) / t_step

        Q_hc_unsat = kp * err + ki * integral + kd * derivative
        Q_hc = np.clip(Q_hc_unsat, umin, umax)

        if (Q_hc == umin and err < 0) or (Q_hc == umax and err > 0):
            integral -= err * t_step

        u_vec = np.array([
            T_ext_func(t_now),
            T_ext_func(t_now),
            Q_rad_func(t_now),
            Q_conv_func(t_now),
            Q_hc
        ], dtype=float)

        x = Ad @ x + Bd @ u_vec

        u_hist.append(Q_hc)
        x_hist.append(x.copy())
        t_hist.append((k + 1) * t_step)

        prev_err = err

    return np.array(t_hist), np.array(x_hist), np.array(u_hist)


# -----------------------------
# do-mpc closed-loop simulation
# -----------------------------
def simulate_dompc(model, mpc, simulator, x0, t_final=24.0, t_step=0.05):
    n_steps = int(t_final / t_step)

    x0_col = x0.reshape(-1, 1)
    mpc.x0 = x0_col
    simulator.x0 = x0_col
    mpc.set_initial_guess()

    t_hist = [0.0]
    x_hist = [x0.copy()]
    u_hist = []

    x_current = x0_col

    for k in range(n_steps):
        u = mpc.make_step(x_current)
        x_next = simulator.make_step(u)

        u_hist.append(float(u[0, 0]))
        x_hist.append(x_next.flatten())
        t_hist.append((k + 1) * t_step)

        x_current = x_next

    return np.array(t_hist), np.array(x_hist), np.array(u_hist)


# -----------------------------
# Performance metrics
# -----------------------------
def compute_tracking_metrics(t, Tin, T_set=24.0):
    err = Tin - T_set
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))
    iae = np.trapz(np.abs(err), t)
    max_dev = np.max(np.abs(err))
    return mae, rmse, iae, max_dev

def compute_energy_metrics(t, u, cop=3.0):
    P_elec = np.abs(u) / cop
    E_elec = np.trapz(P_elec, t)
    return P_elec, E_elec

def compute_grid_metrics(t, P_elec):
    P_pv = np.array([P_pv_func(tt) for tt in t])
    P_grid = np.maximum(P_elec - P_pv, 0.0)
    E_grid = np.trapz(P_grid, t)
    return P_pv, P_grid, E_grid

def cumulative_energy_from_power(t, p):
    return np.concatenate([[0.0], np.cumsum(p * np.diff(t))])


# -----------------------------
# Main
# -----------------------------
def main():
    COP = 3.0
    T_FINAL = 24.0
    T_STEP = 0.1
    T_SET = 24.0

    A, B = build_matrices()
    x0 = np.array([25.0, 24.0, 23.0, 23.0, 23.0], dtype=float)

    # Fast discrete plant for baselines
    Ad_base, Bd_base = build_discrete_plant(A, B, T_STEP)

    # do-mpc
    model = build_do_mpc_model(A, B, cop=COP)
    mpc = build_mpc(model, t_step=T_STEP, n_horizon=120)
    simulator = build_simulator(model, t_step=T_STEP)

    t_mpc, x_mpc, u_mpc = simulate_dompc(model, mpc, simulator, x0, t_final=T_FINAL, t_step=T_STEP)
    Tin_mpc = x_mpc[:, 2]

    # On/off
    t_onoff, x_onoff, u_onoff = simulate_onoff_fast(
        Ad_base, Bd_base, x0, t_final=T_FINAL, t_step=T_STEP, Tin_ref=T_SET
    )
    Tin_onoff = x_onoff[:, 2]

    # PID
    t_pid, x_pid, u_pid = simulate_pid_fast(
        Ad_base, Bd_base, x0, t_final=T_FINAL, t_step=T_STEP, Tin_ref=T_SET,
        kp=10.0, ki=5.0, kd=0.0
    )
    Tin_pid = x_pid[:, 2]

    # Profiles on common plotting base
    T_ext_prof = np.array([T_ext_func(t) for t in t_onoff])
    Q_rad_prof = np.array([Q_rad_func(t) for t in t_onoff])
    Q_conv_prof = np.array([Q_conv_func(t) for t in t_onoff])
    Q_dist_prof = Q_rad_prof + Q_conv_prof
    P_pv_prof = np.array([P_pv_func(t) for t in t_onoff])

    # Tracking metrics
    mae_mpc, rmse_mpc, iae_mpc, maxdev_mpc = compute_tracking_metrics(t_mpc, Tin_mpc, T_SET)
    mae_onoff, rmse_onoff, iae_onoff, maxdev_onoff = compute_tracking_metrics(t_onoff, Tin_onoff, T_SET)
    mae_pid, rmse_pid, iae_pid, maxdev_pid = compute_tracking_metrics(t_pid, Tin_pid, T_SET)

    # Electrical energy metrics
    Pelec_mpc, Eelec_mpc = compute_energy_metrics(t_mpc[:-1], u_mpc, cop=COP)
    Pelec_onoff, Eelec_onoff = compute_energy_metrics(t_onoff[:-1], u_onoff, cop=COP)
    Pelec_pid, Eelec_pid = compute_energy_metrics(t_pid[:-1], u_pid, cop=COP)

    Ecum_mpc = cumulative_energy_from_power(t_mpc, np.abs(u_mpc) / COP)
    Ecum_onoff = cumulative_energy_from_power(t_onoff, np.abs(u_onoff) / COP)
    Ecum_pid = cumulative_energy_from_power(t_pid, np.abs(u_pid) / COP)

    # Grid metrics on matching controller time bases
    _, Pgrid_mpc, Egrid_mpc = compute_grid_metrics(t_mpc[:-1], Pelec_mpc)
    _, Pgrid_onoff, Egrid_onoff = compute_grid_metrics(t_onoff[:-1], Pelec_onoff)
    _, Pgrid_pid, Egrid_pid = compute_grid_metrics(t_pid[:-1], Pelec_pid)

    Egrid_cum_mpc = cumulative_energy_from_power(t_mpc, Pgrid_mpc)
    Egrid_cum_onoff = cumulative_energy_from_power(t_onoff, Pgrid_onoff)
    Egrid_cum_pid = cumulative_energy_from_power(t_pid, Pgrid_pid)

    print("=== TRACKING METRICS ===")
    print(f"do-mpc : MAE = {mae_mpc:.4f}, RMSE = {rmse_mpc:.4f}, IAE = {iae_mpc:.4f}, MaxDev = {maxdev_mpc:.4f}")
    print(f"On/Off : MAE = {mae_onoff:.4f}, RMSE = {rmse_onoff:.4f}, IAE = {iae_onoff:.4f}, MaxDev = {maxdev_onoff:.4f}")
    print(f"PID    : MAE = {mae_pid:.4f}, RMSE = {rmse_pid:.4f}, IAE = {iae_pid:.4f}, MaxDev = {maxdev_pid:.4f}")

    print("\n=== ESTIMATED ELECTRICAL ENERGY ===")
    print(f"do-mpc : {Eelec_mpc:.4f}")
    print(f"On/Off : {Eelec_onoff:.4f}")
    print(f"PID    : {Eelec_pid:.4f}")

    print("\n=== ESTIMATED GRID ENERGY ===")
    print(f"do-mpc : {Egrid_mpc:.4f}")
    print(f"On/Off : {Egrid_onoff:.4f}")
    print(f"PID    : {Egrid_pid:.4f}")

    fig, axs = plt.subplots(3, 3, figsize=(18, 12))
    axs = axs.flatten()

    # 1. Indoor temperature
    axs[0].plot(t_onoff, Tin_onoff, label='Tin (On/Off)', linewidth=2)
    axs[0].plot(t_pid, Tin_pid, label='Tin (PID)', linewidth=2)
    axs[0].plot(t_mpc, Tin_mpc, label='Tin (do-mpc)', linewidth=2)
    axs[0].axhline(24.0, linestyle='--', label='Setpoint')
    axs[0].axhline(23.0, linestyle=':', color='gray', label='Comfort band')
    axs[0].axhline(25.0, linestyle=':', color='gray')
    axs[0].set_title('Indoor Temperature')
    axs[0].set_xlabel('Time (hours)')
    axs[0].set_ylabel('Temperature')
    axs[0].grid(True)
    axs[0].legend()

    # 2. HVAC input
    axs[1].plot(t_onoff[:-1], u_onoff, label='On/Off')
    axs[1].plot(t_pid[:-1], u_pid, label='PID')
    axs[1].step(t_mpc[:-1], u_mpc, where='post', label='do-mpc')
    axs[1].set_title('HVAC Input')
    axs[1].set_xlabel('Time (hours)')
    axs[1].set_ylabel('Cooling input')
    axs[1].grid(True)
    axs[1].legend()

    # 3. Disturbances
    axs[2].plot(t_onoff, T_ext_prof, label='T_ext')
    axs[2].plot(t_onoff, Q_rad_prof, label='Q_rad')
    axs[2].plot(t_onoff, Q_conv_prof, label='Q_conv')
    axs[2].plot(t_onoff, Q_dist_prof, linewidth=2, label='Total gain')
    axs[2].set_title('Disturbances')
    axs[2].set_xlabel('Time (hours)')
    axs[2].set_ylabel('Magnitude')
    axs[2].grid(True)
    axs[2].legend()

    # 4. Renewable availability
    axs[3].plot(t_onoff, P_pv_prof, label='PV availability')
    axs[3].set_title('Renewable Availability')
    axs[3].set_xlabel('Time (hours)')
    axs[3].set_ylabel('PV power')
    axs[3].grid(True)
    axs[3].legend()

    # 5. Cumulative electrical energy
    axs[4].plot(t_mpc, Ecum_mpc, label='do-mpc')
    axs[4].plot(t_onoff, Ecum_onoff, label='On/Off')
    axs[4].plot(t_pid, Ecum_pid, label='PID')
    axs[4].set_title('Cumulative Electrical Energy')
    axs[4].set_xlabel('Time (hours)')
    axs[4].set_ylabel('Energy')
    axs[4].grid(True)
    axs[4].legend()

    # 6. Instantaneous grid power
    axs[5].plot(t_mpc[:-1], Pgrid_mpc, label='MPC')
    axs[5].plot(t_pid[:-1], Pgrid_pid, label='PID')
    axs[5].plot(t_onoff[:-1], Pgrid_onoff, label='On/Off')
    axs[5].set_title('Grid Power Usage')
    axs[5].set_xlabel('Time (hours)')
    axs[5].set_ylabel('Grid power')
    axs[5].grid(True)
    axs[5].legend()

    # 7. Cumulative grid energy
    axs[6].plot(t_mpc, Egrid_cum_mpc, label='MPC')
    axs[6].plot(t_pid, Egrid_cum_pid, label='PID')
    axs[6].plot(t_onoff, Egrid_cum_onoff, label='On/Off')
    axs[6].set_title('Cumulative Grid Energy')
    axs[6].set_xlabel('Time (hours)')
    axs[6].set_ylabel('Grid energy')
    axs[6].grid(True)
    axs[6].legend()

    # 8. Metrics panel
    axs[7].axis('off')
    metrics_text = (
        f"MPC:\n"
        f"MAE = {mae_mpc:.3f}\nRMSE = {rmse_mpc:.3f}\n"
        f"Elec = {Eelec_mpc:.3f}\nGrid = {Egrid_mpc:.3f}\n\n"
        f"On/Off:\n"
        f"MAE = {mae_onoff:.3f}\nRMSE = {rmse_onoff:.3f}\n"
        f"Elec = {Eelec_onoff:.3f}\nGrid = {Egrid_onoff:.3f}\n\n"
        f"PID:\n"
        f"MAE = {mae_pid:.3f}\nRMSE = {rmse_pid:.3f}\n"
        f"Elec = {Eelec_pid:.3f}\nGrid = {Egrid_pid:.3f}"
    )
    axs[7].text(0.05, 0.2, metrics_text, fontsize=12)

    # 9. Leave empty
    axs[8].axis('off')

    fig.suptitle('Renewable-Aware MPC vs On/Off vs PID', fontsize=16)
    plt.tight_layout()
    plt.show()

    print("First 20 PID inputs:", u_pid[:20])
    print("PID input min/max:", np.min(u_pid), np.max(u_pid))


if __name__ == "__main__":
    main()