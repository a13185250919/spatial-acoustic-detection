"""
传声器坐标生成模块

生成半圆线阵或球面螺旋分布的三维坐标，
参考《传声器阵列灵活配置技术手册》
"""
import numpy as np
from config.array_config import ArrayConfig, ArrayType, generate_elevation_angles


def semi_circle_coordinates(config: ArrayConfig) -> np.ndarray:
    """
    半圆线阵坐标生成

    所有传声器位于 XY 平面（赤道平面）的一个半圆拱架上，
    方位角固定为 0°，通过旋转台旋转乐器实现全空间覆盖。

    参数：
        config: ArrayConfig 实例

    返回：
        coords: shape (N, 3)，列 [x, y, z]，单位 m
    """
    theta_deg = generate_elevation_angles(config.num_mics)
    theta_rad = np.radians(theta_deg)
    r = config.radius

    # x = r * sin(θ)，z = r * cos(θ)，y = 0（方位角固定为0°）
    x = r * np.sin(theta_rad)
    y = np.zeros(config.num_mics)
    z = r * np.cos(theta_rad)

    return np.column_stack((x, y, z))


def sphere_spiral_coordinates(num_mics: int, radius: float) -> np.ndarray:
    """
    球面螺旋分布坐标（斐波那契球）

    传声器在球面上均匀分布，无需旋转即可覆盖全空间 4π。

    参数：
        num_mics: 传声器数量
        radius: 阵列半径（m）

    返回：
        coords: shape (N, 3)，列 [x, y, z]，单位 m
    """
    k = np.arange(num_mics)
    # 极角：从 +Z 轴（正上方）开始
    theta = np.arccos(1 - 2 * k / (num_mics - 1))
    # 方位角：黄金角
    phi = np.pi * (1 + np.sqrt(5)) * k

    x = radius * np.sin(theta) * np.cos(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(theta)

    return np.column_stack((x, y, z))


def circle_horizontal_coordinates(num_mics: int, radius: float) -> np.ndarray:
    """
    水平圆周阵列坐标

    所有传声器位于赤道平面（仰角 = 90°），仅测水平面指向性。

    参数：
        num_mics: 传声器数量
        radius: 阵列半径（m）

    返回：
        coords: shape (N, 3)，列 [x, y, z]，单位 m
    """
    phi_deg = np.linspace(0, 360, num_mics, endpoint=False)
    phi_rad = np.radians(phi_deg)

    x = radius * np.cos(phi_rad)
    y = radius * np.sin(phi_rad)
    z = np.zeros(num_mics)

    return np.column_stack((x, y, z))


def multi_layer_circle_coordinates(num_mics: int, radius: float,
                                   layers: int = 3) -> np.ndarray:
    """
    多层圆周阵列坐标

    每层一个水平圆周，分布于不同仰角，兼顾经纬度覆盖。

    参数：
        num_mics: 总传声器数量
        radius: 阵列半径（m）
        layers: 层数（仰角平面数）

    返回：
        coords: shape (N, 3)，列 [x, y, z]，单位 m
    """
    per_layer = num_mics // layers
    coords_list = []

    # 仰角：从中层开始，向上下对称分布
    elevation_angles = np.linspace(-60, 60, layers)

    for el_deg in elevation_angles:
        el_rad = np.radians(el_deg)
        phi_deg = np.linspace(0, 360, per_layer, endpoint=False)
        phi_rad = np.radians(phi_deg)

        x = radius * np.cos(el_rad) * np.cos(phi_rad)
        y = radius * np.cos(el_rad) * np.sin(phi_rad)
        z = radius * np.sin(el_rad)

        coords_list.append(np.column_stack((x, y, z)))

    # 处理剩余传声器（不足整除时）
    remainder = num_mics - per_layer * layers
    if remainder > 0:
        phi_deg = np.linspace(0, 360, remainder, endpoint=False)
        phi_rad = np.radians(phi_deg)
        x = radius * np.cos(phi_rad)
        y = radius * np.sin(phi_rad)
        z = np.zeros(remainder)
        coords_list.append(np.column_stack((x, y, z)))

    return np.vstack(coords_list)


def build_mic_positions(config: ArrayConfig) -> np.ndarray:
    """
    通用坐标生成入口

    参数：
        config: ArrayConfig 实例

    返回：
        coords: shape (N, 3)，列 [x, y, z]，单位 m
    """
    if config.array_type == ArrayType.SEMI_CIRCLE:
        return semi_circle_coordinates(config)
    elif config.array_type == ArrayType.SPHERE_SPIRAL:
        return sphere_spiral_coordinates(config.num_mics, config.radius)
    else:
        raise ValueError(f"不支持的阵列类型：{config.array_type}")


def elevation_angles_from_coords(coords: np.ndarray) -> np.ndarray:
    """
    从三维坐标反算仰角（与 +Z 轴夹角）

    参数：
        coords: shape (N, 3)，列 [x, y, z]

    返回：
        仰角数组（度），shape (N,)
    """
    r = np.linalg.norm(coords, axis=1)
    # 与 +Z 轴夹角：cos(θ) = z / r
    cos_theta = coords[:, 2] / r
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.degrees(np.arccos(cos_theta))
    return theta


def azimuth_angles_from_coords(coords: np.ndarray) -> np.ndarray:
    """
    从三维坐标反算方位角（在 XY 平面内，从 +X 逆时针）

    参数：
        coords: shape (N, 3)，列 [x, y, z]

    返回：
        方位角数组（度），shape (N,)
    """
    return np.degrees(np.arctan2(coords[:, 1], coords[:, 0]))


def save_positions_csv(coords: np.ndarray, filepath: str,
                       radii: np.ndarray = None):
    """
    保存传声器坐标到 CSV 文件

    参数：
        coords: shape (N, 3)
        filepath: 保存路径
        radii: 可选，各传声器到原点距离（m）
    """
    n = coords.shape[0]
    if radii is None:
        radii = np.linalg.norm(coords, axis=1)

    theta = elevation_angles_from_coords(coords)
    phi = azimuth_angles_from_coords(coords)

    lines = ["mic_id,theta_deg,phi_deg,r_m,x_m,y_m,z_m"]
    for i in range(n):
        lines.append(
            f"{i+1},{theta[i]:.2f},{phi[i]:.2f},"
            f"{radii[i]:.3f},{coords[i,0]:.6f},"
            f"{coords[i,1]:.6f},{coords[i,2]:.6f}"
        )

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))