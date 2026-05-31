"""
传声器阵列配置模块

根据传声器数量（N=8~32）生成标准仰角坐标，
参考《传声器阵列灵活配置技术手册 LAB-MIC-CONFIG-001 v1.1》
"""
import numpy as np
from dataclasses import dataclass
from enum import Enum


class ArrayType(Enum):
    SEMI_CIRCLE = "semi_circle"       # 半圆线阵（方位角固定=0°，需旋转台）
    SPHERE_SPIRAL = "sphere_spiral"   # 球面螺旋分布（全包围）


@dataclass
class ArrayConfig:
    """传声器阵列配置"""
    num_mics: int          # 传声器数量，范围 8~32
    radius: float          # 阵列半径（米），推荐 0.5m 或 1.0m
    array_type: ArrayType = ArrayType.SEMI_CIRCLE
    # 方位角步长（仅半圆线阵，用于模拟旋转台）
    azimuth_step: float = 10.0   # °，默认每步10°
    num_azimuth_steps: int = 36   # 默认36步 = 360°/10°

    def __post_init__(self):
        if not (8 <= self.num_mics <= 32):
            raise ValueError(f"传声器数量必须在 8~32 之间，当前值：{self.num_mics}")
        if self.radius <= 0:
            raise ValueError(f"阵列半径必须为正数，当前值：{self.radius}")


def generate_elevation_angles(num_mics: int) -> np.ndarray:
    """
    生成标准仰角分布（覆盖 -90° ~ +90°）

    θ_i = -90° + (i-1) × Δθ,  Δθ = 180°/(N-1)

    参数：
        num_mics: 传声器数量（8~32）

    返回：
        仰角数组（度），shape (N,)
    """
    delta = 180.0 / (num_mics - 1)
    theta = np.linspace(-90.0, 90.0, num_mics)
    return theta


def generate_semi_circle_coords(config: ArrayConfig) -> np.ndarray:
    """
    生成半圆线阵传声器三维坐标（方位角固定=0°）

    坐标系统：
        原点(0,0,0) = 乐器声学中心
        +X = 乐器正前方
        +Y = 乐器左侧
        +Z = 乐器正上方
        右手坐标系

    参数：
        config: ArrayConfig 实例

    返回：
        坐标数组，shape (N, 3)，列顺序 [x, y, z]，单位：米
    """
    theta_deg = generate_elevation_angles(config.num_mics)
    theta_rad = np.radians(theta_deg)
    r = config.radius

    x = r * np.sin(theta_rad)
    y = np.zeros(config.num_mics)
    z = r * np.cos(theta_rad)

    coords = np.column_stack((x, y, z))
    return coords


def generate_sphere_spiral_coords(num_mics: int, radius: float) -> np.ndarray:
    """
    生成球面螺旋分布传声器三维坐标（斐波那契球）

    参数：
        num_mics: 传声器数量
        radius: 阵列半径（米）

    返回：
        坐标数组，shape (N, 3)，列顺序 [x, y, z]，单位：米
    """
    indices = np.arange(num_mics)
    theta = np.arccos(1 - 2 * (indices + 0.5) / num_mics)
    phi = np.pi * (1 + np.sqrt(5)) * indices

    x = radius * np.sin(theta) * np.cos(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(theta)

    coords = np.column_stack((x, y, z))
    return coords


def generate_coords(config: ArrayConfig) -> np.ndarray:
    """
    根据配置类型生成传声器坐标

    参数：
        config: ArrayConfig 实例

    返回：
        坐标数组，shape (N, 3)
    """
    if config.array_type == ArrayType.SEMI_CIRCLE:
        return generate_semi_circle_coords(config)
    elif config.array_type == ArrayType.SPHERE_SPIRAL:
        return generate_sphere_spiral_coords(config.num_mics, config.radius)
    else:
        raise ValueError(f"未知的阵列类型：{config.array_type}")


def compute_sensitivity_deviation(rng, nominal: float = 50.0, max_dev: float = 0.02) -> np.ndarray:
    """
    为每个通道生成灵敏度偏差（模拟真实个体差异）

    参数：
        rng: numpy.random.Generator 实例
        nominal: 标称灵敏度（mV/Pa），默认 50.0
        max_dev: 最大偏差比例，默认 ±2%

    返回：
        各通道灵敏度数组（mV/Pa）
    """
    return nominal * (1 + max_dev * rng.uniform(-1, 1, None))


def get_array_summary(config: ArrayConfig) -> dict:
    """
    返回当前阵列配置摘要（用于报告）

    返回：
        包含关键参数的字典
    """
    delta_theta = 180.0 / (config.num_mics - 1)
    total_positions = config.num_mics * config.num_azimuth_steps

    return {
        "阵列形式": config.array_type.value,
        "传声器数量": config.num_mics,
        "阵列半径": config.radius,
        "仰角间隔": f"{delta_theta:.2f}°",
        "方位角步长": f"{config.azimuth_step}°",
        "总测量位置数": total_positions,
        "仰角覆盖": "-90° ~ +90°",
    }