import numpy as np
from dataclasses import dataclass
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec
import pygame

@dataclass
class ThamSoQuad:
    # Khối lượng và trọng trường
    m: float = 1.2
    g: float = 9.8

    # Tay đòn từ tâm đến motor (m)
    L: float = 0.31

    # Mô men quán tính 
    Ix: float = 0.02
    Iy: float = 0.02
    Iz: float = 0.04


@dataclass
class GainDieuKhien:
    # Điều khiển độ cao (PD)
    kp_z: float = 3.0
    kd_z: float = 2.0

    # Điều khiển góc (PD)
    kp_phi: float = 6.0
    kd_phi: float = 2.0

    kp_theta: float = 6.0
    kd_theta: float = 2.0

    # Điều khiển yaw (PD)
    kp_psi: float = 2.0
    kd_psi: float = 0.6

# Ma trận quay Euler (ZYX)
def ma_tran_quay_zyx(phi, theta, psi):
    """
    Ma trận quay từ hệ thân (body) sang hệ quán tính (world)
    theo thứ tự: yaw (psi) -> pitch (theta) -> roll (phi)
    """
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)

    return np.array([
        [cps * cth, cps * sth * sph - sps * cph, cps * sth * cph + sps * sph],
        [sps * cth, sps * sth * sph + cps * cph, sps * sth * cph - cps * sph],
        [-sth,      cth * sph,                  cth * cph]
    ], dtype=float)

# Động lực học (quy ước Z hướng lên)
def gia_toc_tinh_tien(phi, theta, psi, u1, p: ThamSoQuad):
    """
    Quy ước Z hướng lên (ENU):
      zdd = -g + (cos(phi)*cos(theta))*u1/m
    Các thành phần x,y lấy theo dạng phổ biến từ ma trận quay.
    """
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth,  sth  = np.cos(theta), np.sin(theta)
    cps,  sps  = np.cos(psi), np.sin(psi)

    xdd = +(cphi * sth * cps + sphi * sps) * (u1 / p.m)
    ydd = +(cphi * sth * sps - sphi * cps) * (u1 / p.m)
    zdd = -p.g + (cphi * cth) * (u1 / p.m)
    return xdd, ydd, zdd


def gia_toc_goc(phid, thetad, psid, u2, u3, u4, p: ThamSoQuad):
    """
    Dạng gần giống tài liệu (Euler angle second derivatives).
    u2,u3,u4 là moment điều khiển roll/pitch/yaw.
    """
    phidd   = thetad * psid * ((p.Iy - p.Iz) / p.Ix) + (p.L / p.Ix) * u2
    thetadd = phid   * psid * ((p.Iz - p.Ix) / p.Iy) + (p.L / p.Iy) * u3
    psidd   = phid * thetad * ((p.Ix - p.Iy) / p.Iz) + (1.0 / p.Iz) * u4
    return phidd, thetadd, psidd


# Trạng thái: [x,y,z, xd,yd,zd, phi,theta,psi, phid,thetad,psid]
def ham_dong_luc(state, u, p: ThamSoQuad):
    x, y, z, xd, yd, zd, phi, theta, psi, phid, thetad, psid = state
    u1, u2, u3, u4 = u

    xdd, ydd, zdd = gia_toc_tinh_tien(phi, theta, psi, u1, p)
    phidd, thetadd, psidd = gia_toc_goc(phid, thetad, psid, u2, u3, u4, p)

    return np.array([
        xd, yd, zd,
        xdd, ydd, zdd,
        phid, thetad, psid,
        phidd, thetadd, psidd
    ], dtype=float)


def buoc_rk4(state, u, dt, p: ThamSoQuad):
    """Tích phân RK4 cho 1 bước thời gian dt."""
    k1 = ham_dong_luc(state, u, p)
    k2 = ham_dong_luc(state + 0.5 * dt * k1, u, p)
    k3 = ham_dong_luc(state + 0.5 * dt * k2, u, p)
    k4 = ham_dong_luc(state + dt * k3, u, p)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

# Joystick 
def khoi_tao_joystick():
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise RuntimeError("Không phát hiện joystick. Hãy cắm tay cầm rồi chạy lại.")
    js = pygame.joystick.Joystick(0)
    js.init()
    print("Đã kết nối tay cầm:", js.get_name())
    print(f"Số axis: {js.get_numaxes()} | Số nút: {js.get_numbuttons()} | Số hat: {js.get_numhats()}")
    return js

def deadzone(v, dz=0.08):
    return 0.0 if abs(v) < dz else v


def chon_map_axis_joystick(js):
    """Chọn mapping axis theo tên tay cầm (ưu tiên đúng cho Xbox)."""
    ten = (js.get_name() or "").lower()

    # 1) Ưu tiên Xbox/XInput (tránh bị nhận nhầm là "gamepad"/"usb" rồi đổi sang mapping generic)
    if ("xbox" in ten) or ("xinput" in ten) or ("microsoft" in ten):
        return {"lx": 0, "ly": 1, "rx": 2, "ry": 3}

    # 2) DualShock / DualSense hay hiện là "Wireless Controller"
    # (pygame thường: rx=2, ry=5; triggers ở 3,4)
    if ("wireless controller" in ten) or ("dualshock" in ten) or ("dualsense" in ten) or ("ps4" in ten) or ("ps5" in ten):
        return {"lx": 0, "ly": 1, "rx": 2, "ry": 5}

    # 3) Generic gamepad (nhiều loại: rx=2, ry=3)
    if ("generic" in ten) or ("gamepad" in ten) or ("usb" in ten):
        if js.get_numaxes() >= 4:
            return {"lx": 0, "ly": 1, "rx": 2, "ry": 3}

    # 4) Fallback an toàn: kiểu Xbox phổ biến
    return {"lx": 0, "ly": 1, "rx": 2, "ry": 3}



def doc_can(js, offsets=None, axis_map=None):
    """
    Đọc joystick với mapping có thể thay đổi theo tay cầm.
    axis_map: dict {lx,ly,rx,ry} -> index axis
    """
    pygame.event.pump()
    if offsets is None:
        offsets = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}
    if axis_map is None:
        axis_map = {"lx":0, "ly":1, "rx":2, "ry":3}

    lx_raw = js.get_axis(axis_map["lx"]) - offsets.get("lx", 0.0)
    ly_raw = js.get_axis(axis_map["ly"]) - offsets.get("ly", 0.0)
    rx_raw = js.get_axis(axis_map["rx"]) - offsets.get("rx", 0.0)
    ry_raw = js.get_axis(axis_map["ry"]) - offsets.get("ry", 0.0)

    lx = deadzone(lx_raw)
    ly = deadzone(ly_raw)
    rx = deadzone(rx_raw)
    ry = deadzone(ry_raw)
    return lx, ly, rx, ry


# 5) Điều khiển: joystick
def bo_dieu_khien(state, sticks, p: ThamSoQuad, g: GainDieuKhien, refs):
    """
    refs giữ giá trị đặt:
      z_ref: độ cao mong muốn
      phi_ref, theta_ref: góc mong muốn
      psi_ref: yaw mong muốn
    """
    lx, ly, rx, ry = sticks
    x, y, z, xd, yd, zd, phi, theta, psi, phid, thetad, psid = state

    # 1) Từ joystick tạo setpoint
    cho_phep = bool(refs.get("cho_phep_dieu_khien", True))
    if not cho_phep:
        # Giữ nguyên setpoint (để tránh tự bay/trôi ngay khi vừa ARM)
        lx = ly = rx = ry = 0.0

    if cho_phep:
        z_rate_cmd = -ly * 0.8  # m/s (đẩy lên thường là ly âm)
        refs["z_ref"] += z_rate_cmd * refs["dt"]
        refs["z_ref"] = float(np.clip(refs["z_ref"], 0.0, 30.0))
    else:
        z_rate_cmd = 0.0

    # Roll/Pitch setpoint
    refs["phi_ref"] = float(lx * np.deg2rad(15))       # roll
    refs["theta_ref"] = float(rx * np.deg2rad(15))    # pitch (cần phải trục X)

    # Yaw: điều khiển theo tốc độ quay, rồi tích phân ra psi_ref
    yaw_rate = ry * np.deg2rad(45)  # rad/s (yaw chuyển sang cần phải trục Y)
    if cho_phep:
        refs["psi_ref"] += yaw_rate * refs["dt"]

    # 2) PD độ cao -> lực u1
    ez = refs["z_ref"] - z
    edz = 0.0 - zd
    u1 = p.m * p.g + (g.kp_z * ez + g.kd_z * edz) * p.m

    # 3) PD góc -> moment u2,u3,u4
    u2 = g.kp_phi * (refs["phi_ref"] - phi) + g.kd_phi * (0.0 - phid)        # roll
    u3 = g.kp_theta * (refs["theta_ref"] - theta) + g.kd_theta * (0.0 - thetad)  # pitch
    u4 = g.kp_psi * (refs["psi_ref"] - psi) + g.kd_psi * (0.0 - psid)        # yaw

    # 4) Giới hạn để tránh nổ số
    u1 = float(np.clip(u1, 0.0, 3.0 * p.m * p.g))
    u2 = float(np.clip(u2, -2.0, 2.0))
    u3 = float(np.clip(u3, -2.0, 2.0))
    u4 = float(np.clip(u4, -1.0, 1.0))

    return (u1, u2, u3, u4)

# 6) Vẽ quadrotor 3D 
def vi_tri_motor_body(L):
    """
    Quy ước thân: +x tiến, +y trái, z=0 trên mặt phẳng cánh
      Motor 1: trước (ĐẦU)  -> màu đỏ
      Motor 2: sau  (ĐUÔI)  -> màu xanh lá
      Motor 3: trái
      Motor 4: phải
    """
    m1 = np.array([+L,  0.0, 0.0])  # đầu
    m2 = np.array([-L,  0.0, 0.0])  # đuôi
    m3 = np.array([0.0, +L, 0.0])   # trái
    m4 = np.array([0.0, -L, 0.0])   # phải
    return m1, m2, m3, m4


def set_truc_theo_tam(ax, center, span=3.0):
    cx, cy, cz = center
    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy - span, cy + span)
    ax.set_zlim(max(0.0, cz - span), cz + span)

# 7) Chương trình chính 
def main():
    p = ThamSoQuad()
    gain = GainDieuKhien()

    # Kết nối joystick
    js = khoi_tao_joystick()
    axis_map = chon_map_axis_joystick(js)
    print(f"[JOYSTICK] Ten: {js.get_name()} | axes={js.get_numaxes()} | mapping={axis_map}")


    # Nút ARM/DISARM (A=0).
    ARM_BUTTON = 0

    # Trạng thái ban đầu: đứng yên
    state = np.zeros(12, dtype=float)
    state[2] = 0.0                     # z ban đầu
    state[6] = np.deg2rad(2.0)         # nhiễu nhỏ để thấy ổn định
    state[7] = np.deg2rad(-2.0)

    dt = 0.02  # 50Hz
    refs = {
        "dt": dt,
        "z_ref": 0.0,       # lúc DISARM giữ ở 0
        "phi_ref": 0.0,
        "theta_ref": 0.0,
        "psi_ref": 0.0,
        "cho_phep_dieu_khien": False,
    }

    # Cờ ARM
    armed = False
    prev_arm_btn = 0

    # Offset joystick để khử lệch tâm (calibrate khi ARM)
    js_offsets = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0}

    # Chỉ bắt đầu nhận lệnh điều khiển khi người dùng thật sự gạt cần
    da_bat_dau_dieu_khien = False

    # GIAO DIỆN: 3D bên trái + bảng thông tin bên phải
    fig = plt.figure(figsize=(11, 6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[4.2, 1.4], wspace=0.05)

    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    ax_info = fig.add_subplot(gs[0, 1])

    #Thiết lập trục 3D 
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z (cao lên)")
    ax3d.set_title("Mô phỏng Quadrotor 3D (Joystick)")

    # Bảng bên phải
    ax_info.axis("off")
    ax_info.set_title("Thông số", pad=10)

    # Text hiển thị ARM/DISARM (trên vùng 3D)
    status_text = ax3d.text2D(0.02, 0.95, "TRẠNG THÁI: DISARM", transform=ax3d.transAxes)

    # Text hiển thị thông số (trên vùng info)
    info_text = ax_info.text(
        0.05, 0.95, "",
        va="top", ha="left",
        fontsize=11,
        family="monospace"
    )
    # Kích cỡ quadrotor khi vẽ 3D
    ti_le_ve_3d = 4.5  # tăng lên 3.5 / 4.0 nếu muốn to hơn nữa
    L_ve = p.L * ti_le_ve_3d

    # Độ dày/size để nhìn rõ
    arm_lw = 7
    motor_size = 150

    traj_x, traj_y, traj_z = [], [], []
    traj_line, = ax3d.plot([], [], [], lw=1)

    # 2 tay đòn
    arm1, = ax3d.plot([], [], [], lw=arm_lw)
    arm2, = ax3d.plot([], [], [], lw=arm_lw)

    # 4 motor: vẽ riêng từng điểm để đặt màu khác nhau
    m_front = ax3d.scatter([], [], [], s=motor_size)  # đỏ
    m_rear  = ax3d.scatter([], [], [], s=motor_size)  # xanh
    m_left  = ax3d.scatter([], [], [], s=motor_size)  # xám
    m_right = ax3d.scatter([], [], [], s=motor_size)  # xám

    # Vạch định hướng: từ tâm ra đầu/đuôi
    line_front, = ax3d.plot([], [], [], lw=4)
    line_rear,  = ax3d.plot([], [], [], lw=4)

    # Màu sắc: đúng yêu cầu
    m_front.set_color("red")
    m_rear.set_color("limegreen")
    m_left.set_color("dimgray")
    m_right.set_color("dimgray")
    line_front.set_color("red")
    line_rear.set_color("limegreen")

    m1b, m2b, m3b, m4b = vi_tri_motor_body(L_ve)  

    def update(_frame):
        nonlocal state, armed, prev_arm_btn, js_offsets, da_bat_dau_dieu_khien

        # 1) Đọc joystick
        pygame.event.pump()
        arm_btn = js.get_button(ARM_BUTTON)

        # 2) Toggle ARM khi nhấn (bắt cạnh lên)
        if arm_btn == 1 and prev_arm_btn == 0:
            armed = not armed

            if armed:
                # Khi vừa ARM: giữ nguyên độ cao hiện tại (không tự bay lên)
                refs["z_ref"] = float(state[2])
                refs["phi_ref"] = 0.0
                refs["theta_ref"] = 0.0
                refs["psi_ref"] = float(state[8])
                refs["cho_phep_dieu_khien"] = False

                # Calibrate offset joystick để tránh lệch tâm gây trôi
                pygame.event.pump()
                js_offsets["lx"] = float(js.get_axis(axis_map["lx"]))
                js_offsets["ly"] = float(js.get_axis(axis_map["ly"]))
                js_offsets["rx"] = float(js.get_axis(axis_map["rx"]))
                js_offsets["ry"] = float(js.get_axis(axis_map["ry"]))
                da_bat_dau_dieu_khien = False

                # Xóa quỹ đạo cũ để tránh xuất hiện đường cong ngay khi ARM
                traj_x.clear(); traj_y.clear(); traj_z.clear()
                traj_x.append(float(state[0])); traj_y.append(float(state[1])); traj_z.append(float(state[2]))

                status_text.set_text("TRẠNG THÁI: ARM (đang chờ gạt cần)")
            else:
                # DISARM: dừng và reset vận tốc để đứng yên
                state[3:6] = 0.0    # xd,yd,zd
                state[9:12] = 0.0   # phid,thetad,psid
                refs["z_ref"] = 0.0
                refs["phi_ref"] = 0.0
                refs["theta_ref"] = 0.0
                refs["cho_phep_dieu_khien"] = False
                da_bat_dau_dieu_khien = False
                status_text.set_text("TRẠNG THÁI: DISARM (đứng yên)")

        prev_arm_btn = arm_btn

        # 3) Nếu ARM thì mới cập nhật trạng thái (tích phân)
        if armed:
            sticks = doc_can(js, js_offsets, axis_map)

            # Nếu người dùng gạt cần (vượt deadzone) thì mới bắt đầu nhận điều khiển
            if (not da_bat_dau_dieu_khien) and (abs(sticks[0]) > 0.001 or abs(sticks[1]) > 0.001 or abs(sticks[2]) > 0.001 or abs(sticks[3]) > 0.001):
                da_bat_dau_dieu_khien = True
                refs["cho_phep_dieu_khien"] = True
                status_text.set_text("TRẠNG THÁI: ARM (đang chạy)")

            u = bo_dieu_khien(state, sticks, p, gain, refs)
            state = buoc_rk4(state, u, dt, p)
        else:
            sticks = (0.0, 0.0, 0.0, 0.0)

        # 4) Cập nhật vẽ
        x, y, z = state[0], state[1], state[2]
        phi, theta, psi = state[6], state[7], state[8]

        # Lưu quỹ đạo (chỉ lưu khi ARM)
        if armed:
            traj_x.append(x); traj_y.append(y); traj_z.append(z)

        r = np.array([x, y, z])
        R = ma_tran_quay_zyx(phi, theta, psi)

        m1w = r + R @ m1b  # đầu
        m2w = r + R @ m2b  # đuôi
        m3w = r + R @ m3b  # trái
        m4w = r + R @ m4b  # phải

        # 2 tay đòn
        arm1.set_data([m1w[0], m2w[0]], [m1w[1], m2w[1]])
        arm1.set_3d_properties([m1w[2], m2w[2]])

        arm2.set_data([m3w[0], m4w[0]], [m3w[1], m4w[1]])
        arm2.set_3d_properties([m3w[2], m4w[2]])

        # Motor (scatter từng điểm để tô màu riêng)
        m_front._offsets3d = ([m1w[0]], [m1w[1]], [m1w[2]])
        m_rear._offsets3d  = ([m2w[0]], [m2w[1]], [m2w[2]])
        m_left._offsets3d  = ([m3w[0]], [m3w[1]], [m3w[2]])
        m_right._offsets3d = ([m4w[0]], [m4w[1]], [m4w[2]])

        # Vạch định hướng: từ tâm đến đầu/đuôi
        line_front.set_data([r[0], m1w[0]], [r[1], m1w[1]])
        line_front.set_3d_properties([r[2], m1w[2]])

        line_rear.set_data([r[0], m2w[0]], [r[1], m2w[1]])
        line_rear.set_3d_properties([r[2], m2w[2]])

        # Quỹ đạo
        traj_line.set_data(traj_x, traj_y)
        traj_line.set_3d_properties(traj_z)

        # Canh khung nhìn theo tâm (span tăng chút vì drone vẽ to hơn)
        set_truc_theo_tam(ax3d, (x, y, z), span=3.8)

        # 5) Cập nhật bảng thông tin
        roll_deg  = np.rad2deg(phi)
        pitch_deg = np.rad2deg(theta)
        yaw_deg   = np.rad2deg(psi)

        info_text.set_text(
            "Roll  : %7.2f °\n"
            "Pitch : %7.2f °\n"
            "Yaw   : %7.2f °\n"
            "Alt   : %7.2f m\n" % (roll_deg, pitch_deg, yaw_deg, z)
        )

        return (traj_line, arm1, arm2, m_front, m_rear, m_left, m_right,
                line_front, line_rear, status_text, info_text)

    ani = FuncAnimation(fig, update, interval=int(dt * 1000), blit=False)
    plt.show()


if __name__ == "__main__":
    main()
