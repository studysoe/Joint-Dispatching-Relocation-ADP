"""按实际秒数折现的平台利润 ADP；原训练脚本保留在 train_adp_nhpp.py。

gamma_n = exp(-beta_per_second * (t_next - t_current)).
默认每分钟保留 0.99 权重，仅为可调整的示例参数。beta_per_second=0 为未折现利润。
收入在派单时确认，调位成本在调位开始时确认（沿用原模型的利润确认口径）。
区间自动派单利润逐笔折现到当前决策时刻，终止转移不自举。
乘客按 OD 效用分类：c=gamma+beta，行为容忍阈值 epsilon=4；
ln(theta)~N(-1.7,0.6^2)，服务质量为快车60、专车100。
"""

# ========== 第一部分：核心数据结构 ==========

import heapq
import random
import math
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict, Deque, Any
from enum import Enum
import numpy as np
from collections import deque, defaultdict  # 添加defaultdict
import logging  # 添加日志模块
import csv
import json
from pathlib import Path
import importlib.util
import sys


DEFAULT_BETA_PER_SECOND = -math.log(0.99) / 60.0
DEFAULT_BEHAVIORAL_EPSILON = 4.0


def _validate_beta(beta_per_second: float) -> float:
    beta = float(beta_per_second)
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("beta_per_second 必须为有限非负数，单位为每秒")
    return beta


def time_discount(beta_per_second: float, elapsed_seconds: float) -> float:
    """将未来 elapsed_seconds 秒的利润折现到当前时刻；零间隔折扣为 1。"""
    beta = _validate_beta(beta_per_second)
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ValueError("elapsed_seconds 必须为有限非负秒数")
    return math.exp(-beta * elapsed)


def discount_metadata(beta_per_second: float) -> Dict[str, Any]:
    return {
        'discount_mode': 'continuous_time_exponential',
        'beta_per_second': beta_per_second,
        'discount_time_unit': 'seconds',
        'gamma_per_minute': time_discount(beta_per_second, 60.0),
        'discount_formula': 'exp(-beta_per_second * elapsed_seconds)',
        'profit_recognition': 'dispatch_revenue_at_dispatch; relocation_cost_at_start',
        'transition_reward_basis': 'profit_events_discounted_to_current_decision_time',
        'discounted_profit_basis': 'profit_events_discounted_to_episode_start',
    }


def _vehicle_runtime():
    """Load the sibling runtime for both direct execution and file-based imports."""
    name = '_adp_nhpp_vehicle_time_discount_runtime'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).parent / '_cuda_runtime.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]

# ========== 1. 枚举类型定义 ==========

class PassengerType(Enum):
    """乘客类型枚举"""
    EXPRESS = "E"     # 快车专用乘客
    DUAL = "D"        # 双类型兼容乘客
    PREMIUM = "P"     # 专车专用乘客

class CarState(Enum):
    """车辆状态枚举"""
    IDLE = "idle"              # 空闲
    OCCUPIED = "occupied"      # 占用中（载客）
    RELOCATING = "relocating"  # 重新调度中（空驶）

class DecisionType(Enum):
    """决策类型枚举"""
    DISPATCHING = "dispatching"    # 派单决策
    REBALANCING = "rebalancing"    # 重新平衡决策

# ========== 2. 数据类定义 ==========

@dataclass
class Passenger:
    """乘客数据类"""
    passenger_id: int           # 乘客ID
    arrival_logic_time: float   # 到达逻辑时间（秒）
    origin: int                # 起点区域
    destination: int           # 终点区域
    passenger_type: PassengerType  # 乘客类型
    
    def __str__(self) -> str:
        return (f"Passenger {self.passenger_id}: Type={self.passenger_type.value}, "
                f"Origin={self.origin}, Destination={self.destination}, "
                f"ArrivalTime={self.arrival_logic_time:.2f}s")

@dataclass
class CarOnTheWay:
    """在途车辆数据类（用于优先队列）"""
    arrival_logic_time: float   # 到达逻辑时间
    origin: int                # 起点
    destination: int           # 终点
    vehicle_type: str          # 车辆类型："E"=快车，"P"=专车
    car_state: CarState        # 车辆状态
    
    def __lt__(self, other):
        # 用于优先队列排序：到达时间越早，优先级越高
        return self.arrival_logic_time < other.arrival_logic_time
    
    def __str__(self) -> str:
        return (f"CarOnTheWay: Type={self.vehicle_type}, State={self.car_state.value}, "
                f"Origin={self.origin}, Destination={self.destination}, "
                f"ArrivalTime={self.arrival_logic_time:.2f}s")

@dataclass
class NetworkStats:
    """网络统计信息数据类"""
    total_express_idle: int      # 空闲快车总数
    total_premium_idle: int      # 空闲专车总数
    total_express_occupied: int  # 占用快车总数
    total_premium_occupied: int  # 占用专车总数
    total_express_relocating: int  # 重新调度快车总数
    total_premium_relocating: int  # 重新调度专车总数
    arrival_queue_size: int      # 在途车辆队列大小

# ========== 3. 状态类定义 ==========

@dataclass
class PreDecisionState:
    """Event-specific pre-decision state record.

    `get_state_vector()` packs the flat [S_m^1 (passenger request), S_m^5 (vehicle
    completion), S_m^2 (vehicle counts)] observation vector. The remaining
    operational horizon S_m^3, in-transit remaining travel times S_m^4, and
    sampled candidate durations are tracked directly by the environment and
    incorporated into each post-decision state S_m^a fed to V_psi.
    """
    state_type: DecisionType     # 决策类型
    passenger_info: Optional[Tuple[int, int]] = None  # 乘客信息：(起点, 终点)，仅用于派单决策
    vehicle_completion_info: Optional[Tuple[int, str]] = None  # 车辆完成信息：(区域, 车辆类型)，仅用于重新平衡决策
    passenger_travel_time_seconds: Optional[float] = None  # 当前订单的已知载客用时
    
    def get_state_vector(self, network) -> np.ndarray:
        """Pack flat observation components [S_m^1, S_m^5, S_m^2]."""
        n_nodes = network.n_nodes
        vector = []
        
        # 1. Passenger request indicator S_m^1
        if self.passenger_info:
            origin, destination = self.passenger_info
            od_vector = np.zeros(n_nodes * n_nodes)
            index = origin * n_nodes + destination
            od_vector[index] = 1
            vector.extend(od_vector)
        else:
            vector.extend([0] * (n_nodes * n_nodes))
        
        # 2. Vehicle completion indicator S_m^5 (length 2*|I|)
        if self.vehicle_completion_info:
            zone, vehicle_type = self.vehicle_completion_info
            completion_vector = np.zeros(2 * n_nodes)
            if vehicle_type == "E":
                completion_vector[zone] = 1.0  # Express部分
            else:  # "P"
                completion_vector[n_nodes + zone] = 1.0  # Premium部分
            vector.extend(completion_vector)
        else:
            vector.extend([0] * (2 * n_nodes))
        
        # 3. Vehicle distribution vector S_m^2
        vehicle_dist_vector = network.get_vehicle_distribution_vector()
        vector.extend(vehicle_dist_vector)
        
        return np.array(vector, dtype=np.float32)
    
    def __str__(self) -> str:
        info = f"PreDecisionState: Type={self.state_type.value}"
        if self.passenger_info:
            origin, destination = self.passenger_info
            info += f", Passenger: O={origin}, D={destination}"
        if self.vehicle_completion_info:
            zone, v_type = self.vehicle_completion_info
            info += f", VehicleCompletion: Zone={zone}, Type={v_type}"
        return info

@dataclass(frozen=True)
class PostStateFeatureSpec:
    """后状态编码：数量 + 剩余仿真秒数 + 按目的地区域组织的逐车三列数据。

    沿用本脚本的观测假设：候选用时在动作选择前可见，选中样本用于真实排程。
    每辆在途车保留车型、载客/调位状态和剩余到达秒数；网络内部学习集合编码。
    """
    n_nodes: int
    horizon_seconds: float
    window_start_minutes: float = 1020.0  # 需求窗口起点；倒计时特征不使用日内时刻
    version: str = field(default="adp_per_vehicle_eta_v3", init=False)

    def __post_init__(self):
        if self.n_nodes <= 0:
            raise ValueError("区域数必须为正")
        if not math.isfinite(self.horizon_seconds) or self.horizon_seconds <= 0:
            raise ValueError("运营时域必须是有限正数")
        if not math.isfinite(self.window_start_minutes):
            raise ValueError("运营窗口起点必须是有限数")

    vehicle_embedding_dim: int = 16

    @property
    def vehicle_count_dim(self) -> int:
        return 2 * self.n_nodes + 4 * self.n_nodes ** 2

    @property
    def input_dim(self) -> int:
        return self.vehicle_count_dim + 1 + self.n_nodes * self.vehicle_embedding_dim

    def clock_features(self, current_time: float) -> np.ndarray:
        remaining_seconds = max(0.0, self.horizon_seconds - current_time)
        return np.array([remaining_seconds], dtype=np.float32)

    def metadata(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "n_nodes": self.n_nodes,
            "input_dim": self.input_dim,
            "vehicle_count_dim": self.vehicle_count_dim,
            "horizon_seconds": self.horizon_seconds,
            "window_start_minutes": self.window_start_minutes,
            "clock_order": ["remaining_horizon_seconds"],
            "clock_unit": "seconds",
            "in_transit_row_order": ["vehicle_type", "trip_mode", "remaining_arrival_seconds"],
            "vehicle_type_encoding": {"E": 0, "P": 1},
            "trip_mode_encoding": {"occupied": 0, "relocating": 1},
            "in_transit_grouping": "destination_region",
            "in_transit_length": "variable_no_padding_no_truncation",
            "vehicle_embedding_dim": self.vehicle_embedding_dim,
            "vehicle_encoder": "shared_mlp_3_32_embedding_then_sum_by_destination",
            "remaining_time_unit": "seconds_in_state_divided_by_horizon_in_batch",
            "duration_information": "sampled_before_choice_and_known_until_completion",
            "normalization": "LayerNorm_counts_only_then_concat_remaining_seconds_and_vehicle_set_encoding",
        }


@dataclass(frozen=True)
class PostDecisionState:
    """动作后不可变快照；每个目的地区域保存任意数量的三列在途车辆记录。"""
    vehicle_distribution_vector: np.ndarray
    clock_features: np.ndarray
    in_transit_by_destination: Tuple[np.ndarray, ...]
    horizon_seconds: float

    def __post_init__(self):
        n_nodes = len(self.in_transit_by_destination)
        expected_counts = 2 * n_nodes + 4 * n_nodes ** 2
        if n_nodes < 1 or not math.isfinite(self.horizon_seconds) or self.horizon_seconds <= 0:
            raise ValueError("逐车状态必须具有有效区域数和仿真时域")
        for name, shape in (("vehicle_distribution_vector", (expected_counts,)), ("clock_features", (1,))):
            values = np.array(getattr(self, name), dtype=np.float32, copy=True)
            if values.shape != shape or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} 的形状或数值无效")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        groups = []
        for records in self.in_transit_by_destination:
            records = np.asarray(records, dtype=np.float32)
            if records.ndim != 2 or records.shape[1] != 3:
                raise ValueError("每辆在途车必须为三列：[车型、载客/调位、剩余到达秒数]")
            groups.append(records)
        # Concatenation owns the snapshot. Validate its rows once instead of making
        # and checking nine temporary copies; no input vehicle is dropped or shared.
        vehicle_rows = np.concatenate(groups, axis=0)
        categories = vehicle_rows[:, :2]
        if (not np.all(np.isfinite(vehicle_rows)) or np.any(vehicle_rows[:, 2] < 0)
                or np.any((categories != 0) & (categories != 1))):
            raise ValueError("在途车辆的类别或剩余时间无效")
        vehicle_rows.setflags(write=False)
        offset = 0
        views = []
        for records in groups:
            view = vehicle_rows[offset:offset + len(records)]
            view.setflags(write=False)
            views.append(view)
            offset += len(records)
        object.__setattr__(self, "in_transit_by_destination", tuple(views))
        object.__setattr__(self, "_vehicle_rows", vehicle_rows)

    @property
    def n_in_transit(self) -> int:
        return len(self._vehicle_rows)

    @property
    def in_transit_vehicle_features(self) -> np.ndarray:
        """按目的地区域顺序连接的 N×3 原始数据；剩余用时单位为秒。"""
        return np.concatenate(self.in_transit_by_destination, axis=0)

    def copy(self):
        return PostDecisionState(self.vehicle_distribution_vector, self.clock_features,
                                 self.in_transit_by_destination, self.horizon_seconds)

    def _copy_validated(self):
        """Clone an already validated immutable replay snapshot without revalidating its rows."""
        if (self.vehicle_distribution_vector.flags.writeable or self.clock_features.flags.writeable
                or self._vehicle_rows.flags.writeable):
            return self.copy()  # External writable/deep-copied arrays retain full validation.
        result = object.__new__(PostDecisionState)
        for name in ('vehicle_distribution_vector', 'clock_features', '_vehicle_rows'):
            values = getattr(self, name).copy()
            values.setflags(write=False)
            object.__setattr__(result, name, values)
        offset, groups = 0, []
        for records in self.in_transit_by_destination:
            groups.append(result._vehicle_rows[offset:offset+len(records)])
            offset += len(records)
        object.__setattr__(result, 'in_transit_by_destination', tuple(groups))
        object.__setattr__(result, 'horizon_seconds', self.horizon_seconds)
        return result

    def get_state_vector(self) -> np.ndarray:
        """可变长核查序列：数量、倒计时、各目的地车辆数、所有逐车三列。

        此序列用于检查和导出；价值网络通过 PostStateBatch 接收结构化快照。
        """
        sizes = np.array([len(records) for records in self.in_transit_by_destination], dtype=np.float32)
        return np.concatenate((self.vehicle_distribution_vector, self.clock_features, sizes,
                               self.in_transit_vehicle_features.reshape(-1)))

    def __str__(self) -> str:
        return f"PostDecisionState: in_transit={self.n_in_transit}, row_features=3"

# ========== 4. 收益计算器类 ==========

class RevenueCalculator:
    """收益计算器类"""
    
    def __init__(self, pricing_config=None):
        self.express_base_fare = float(getattr(pricing_config, 'express_base_fare', 10.0))
        self.premium_base_fare = float(getattr(pricing_config, 'premium_base_fare', 15.0))
        self.express_rate_per_km = float(getattr(pricing_config, 'express_rate_per_km', 2.40))
        self.premium_rate_per_km = float(getattr(pricing_config, 'premium_rate_per_km', 3.60))
        self.average_speed = float(getattr(pricing_config, 'average_speed_kmh', 25.0))
        self.relocation_cost_factor = float(getattr(pricing_config, 'relocation_cost_factor', 0.2))
        
        # 添加日志记录器
        self.logger = logging.getLogger('environment')
        
    def calculate_trip_revenue(self, 
                            origin: int, 
                            destination: int, 
                            vehicle_type: str,
                            travel_time_seconds: float) -> float:
        """
        计算行程收益 - 使用实际行程时间
        
        Args:
            origin: 起点区域
            destination: 终点区域
            vehicle_type: 车辆类型 ("E"或"P")
            travel_time_seconds: 实际行程时间（秒），应该>0
            
        Returns:
            行程收益（元）
        """
        # 只检查负值，不检查0值（因为即使是区域内出行，时间也应该>0）
        if travel_time_seconds < 0:
            self.logger.warning(f"警告：行程时间为负值 {travel_time_seconds:.1f}s，收益设为0")
            return 0.0
            
        # 将行程时间转换为小时
        travel_time_hours = travel_time_seconds / 3600.0
        
        # 计算行程距离（公里）: 距离 = 速度 × 时间
        distance_km = self.average_speed * travel_time_hours
        
        # 计算收益
        if vehicle_type == "E":  # 快车
            revenue = self.express_base_fare + self.express_rate_per_km * distance_km
            self.logger.debug(f"快车收益计算: 时间={travel_time_hours:.3f}h, 距离={distance_km:.2f}km, "
                            f"收益=¥{self.express_base_fare:.1f} + ¥{self.express_rate_per_km:.2f}*{distance_km:.2f} = ¥{revenue:.2f}")
        else:  # 专车
            revenue = self.premium_base_fare + self.premium_rate_per_km * distance_km
            self.logger.debug(f"专车收益计算: 时间={travel_time_hours:.3f}h, 距离={distance_km:.2f}km, "
                            f"收益=¥{self.premium_base_fare:.1f} + ¥{self.premium_rate_per_km:.2f}*{distance_km:.2f} = ¥{revenue:.2f}")
        
        # 确保收益非负
        revenue = max(0.0, revenue)
        
        # 记录区域内出行的情况
        if origin == destination:
            self.logger.debug(f"区域内出行收益计算: 区域{origin}, 行程时间={travel_time_seconds:.1f}s, 收益=¥{revenue:.2f}")
        
        return revenue 
    
    def calculate_relocation_cost(self,
                                origin: int,
                                destination: int,
                                vehicle_type: str,
                                travel_time_seconds: float) -> float:
        """
        计算重新平衡成本 - 使用实际行程时间
        
        注意：重新平衡时，如果起终点相同，成本应该为0（留在原地没有成本）
        
        Args:
            origin: 起点区域
            destination: 目标区域
            vehicle_type: 车辆类型 ("E"或"P")
            travel_time_seconds: 实际行程时间（秒）
                
        Returns:
            重新平衡成本（元），负值表示成本
        """
        if origin == destination:
            # 留在原地：没有行程时间，也没有成本
            return 0.0
            
        # 只检查负值
        if travel_time_seconds < 0:
            self.logger.warning(f"警告：行程时间为负值 {travel_time_seconds:.1f}s，成本设为0")
            return 0.0
                
        # 重新平衡成本 = 重新平衡系数 × 对应行程收益
        trip_revenue = self.calculate_trip_revenue(
            origin, destination, vehicle_type, travel_time_seconds
        )
        cost = -self.relocation_cost_factor * trip_revenue
        
        # 记录区域内出行的情况
        if origin == destination:
            self.logger.debug(f"区域内出行重新平衡成本: 区域{origin}, 行程时间={travel_time_seconds:.1f}s, "
                            f"收益=¥{trip_revenue:.2f}, 成本=¥{cost:.2f}")
        
        return cost


class UtilityPassengerChoice:
    """按训练期 OD 平均票价比较效用；不读取未来实际行程时间。"""

    def __init__(self, travel_matrix: np.ndarray, revenue_calculator: RevenueCalculator,
                 behavioral_epsilon: float = DEFAULT_BEHAVIORAL_EPSILON,
                 passenger_choice_config=None):
        self.travel_matrix = np.array(travel_matrix, dtype=float, copy=True)
        if (self.travel_matrix.ndim != 2
                or self.travel_matrix.shape[0] != self.travel_matrix.shape[1]
                or not np.isfinite(self.travel_matrix).all()
                or (self.travel_matrix <= 0).any()):
            raise ValueError("travel_matrix must be a finite strictly positive square matrix (minutes)")
        self.behavioral_epsilon = float(
            getattr(passenger_choice_config, 'behavioral_epsilon', behavioral_epsilon)
            if passenger_choice_config is not None else behavioral_epsilon
        )
        if not math.isfinite(self.behavioral_epsilon) or self.behavioral_epsilon < 0:
            raise ValueError("behavioral_epsilon must be finite and nonnegative")
        self.log_theta_mean = float(getattr(passenger_choice_config, 'log_theta_mean', -1.7))
        self.log_theta_sd = float(getattr(passenger_choice_config, 'log_theta_sd', 0.6))
        self.quality_express = float(getattr(passenger_choice_config, 'quality_express', 60.0))
        self.quality_premium = float(getattr(passenger_choice_config, 'quality_premium', 100.0))
        self.revenue_calculator = revenue_calculator
        self.refresh_fares()

    def refresh_fares(self):
        """gamma 是派单收益；calculate_relocation_cost 返回负 beta。"""
        self.express_fares = np.empty_like(self.travel_matrix)
        self.premium_fares = np.empty_like(self.travel_matrix)
        calc = self.revenue_calculator
        for i, j in np.ndindex(self.travel_matrix.shape):
            seconds = float(self.travel_matrix[i, j]) * 60.0
            for kind, target in (("E", self.express_fares), ("P", self.premium_fares)):
                gamma = calc.calculate_trip_revenue(i, j, kind, seconds)
                beta = -calc.calculate_relocation_cost(i, j, kind, seconds)
                target[i, j] = gamma + beta  # 区域内 beta=0，与原定价代码一致。
        if (not np.isfinite(self.express_fares).all()
                or not np.isfinite(self.premium_fares).all()
                or (self.express_fares < 0).any()
                or (self.premium_fares < self.express_fares).any()):
            raise ValueError("效用分类票价必须满足 0 <= c_E <= c_P")

    def classify_preferences(self, origins, destinations, theta) -> np.ndarray:
        """返回 E=0、D=1、P=2；等于正负阈值时属于双兼容乘客。"""
        origins, destinations, theta = np.broadcast_arrays(
            np.asarray(origins, dtype=int), np.asarray(destinations, dtype=int),
            np.asarray(theta, dtype=float))
        if not np.isfinite(theta).all() or (theta <= 0).any():
            raise ValueError("乘客偏好 theta 必须为有限正数")
        quality_gap = self.quality_premium - self.quality_express
        fare_gap = self.premium_fares[origins, destinations] - self.express_fares[origins, destinations]
        utility_difference = quality_gap * theta - fare_gap  # U_P - U_E
        return np.where(utility_difference < -self.behavioral_epsilon, 0,
                        np.where(utility_difference > self.behavioral_epsilon, 2, 1)).astype(np.int8)

    def sample_types(self, origins, destinations) -> np.ndarray:
        self.refresh_fares()
        theta = np.random.lognormal(self.log_theta_mean, self.log_theta_sd, size=len(origins))
        return self.classify_preferences(origins, destinations, theta)

    def metadata(self) -> Dict[str, Any]:
        calc = self.revenue_calculator
        return {
            'model': 'od_utility_lognormal_v1',
            'behavioral_epsilon': self.behavioral_epsilon,
            'log_theta_mean': self.log_theta_mean, 'log_theta_sd': self.log_theta_sd,
            'quality_express': self.quality_express, 'quality_premium': self.quality_premium,
            'fare_definition': 'c=gamma+beta; beta_ii=0',
            'fare_basis': 'ex_ante_training_OD_mean_minutes; no_future_sampled_travel_times',
            'travel_matrix_minutes': self.travel_matrix.tolist(),
            'pricing': {name: float(getattr(calc, name)) for name in (
                'express_base_fare', 'premium_base_fare', 'express_rate_per_km',
                'premium_rate_per_km', 'average_speed', 'relocation_cost_factor')},
            'classification': 'E if U_P-U_E < -epsilon; P if > epsilon; otherwise D',
            'outside_option': False,
        }


# ========== 5. 动作评估结果类 ==========

@dataclass(frozen=True)
class ActionEvaluation:
    """动作评估结果，包含Q值计算所需的所有信息"""
    action: Any  # 具体动作
    travel_time_seconds: float  # 生成的行程时间
    estimated_immediate_reward: float  # 估计的即时收益/成本
    post_decision_state: PostDecisionState  # 决策后状态 S_t^a
    
    def __str__(self) -> str:
        return (f"ActionEvaluation: TravelTime={self.travel_time_seconds:.1f}s, "
                f"ImmediateReward={self.estimated_immediate_reward:.2f}")

# ========== 6. 经验回放数据类 ==========

@dataclass
class Experience:
    """后决策状态转移：区间利润已折现到 t_n，elapsed_seconds=t_next-t_n。

    间隔终点为下一次受控决策或运营截止时间，并非本次动作的行程完成时间。
    相同时刻顺序处理的事件允许 elapsed_seconds=0。
    """
    post_state: PostDecisionState  # 决策后状态 S_t^a
    elapsed_seconds: float
    transition_reward: float = 0.0  # sum_m exp(-beta*(tau_m-t_n))*r_m
    next_action_evals: Optional[List[Tuple[float, PostDecisionState]]] = None  # S_{t+1}所有可行动作的 (R_inst, post_state_vector)
    done: bool = False  # 是否结束

    def __post_init__(self):
        self.elapsed_seconds = float(self.elapsed_seconds)
        if not math.isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0.0:
            raise ValueError("经验的 elapsed_seconds 必须为有限非负秒数")
    
    def __str__(self) -> str:
        n_next = len(self.next_action_evals) if self.next_action_evals else 0
        return (f"Experience: TransReward={self.transition_reward:.2f}, "
                f"Elapsed={self.elapsed_seconds:.3f}s, NextActions={n_next}, Done={self.done}")

# ========== 以下为第二个代码中的EfficientNHPPPassengerGenerator类 ==========
# 注意：这里先声明类，但实际的完整类定义将在第三部分完全替换

class EfficientNHPPPassengerGenerator:
    """高效NHPP乘客生成器 - 使用nhpp包生成非齐次泊松过程"""
    pass  # 具体实现在第三部分完全替换

# ========== 第二部分：Network类 ==========

class Network:
    """网络类，管理节点间的行程时间和车辆状态"""
    
    def __init__(self, n_nodes: int, express_num: int, premium_num: int, travel_matrix: np.ndarray,
                 *, horizon_seconds: float = 7200.0, window_start_minutes: float = 1020.0,
                 pricing_config=None):
        """
        初始化网络模型
        
        Args:
            n_nodes: 区域数量
            express_num: 快车数量
            premium_num: 专车数量
            travel_matrix: 行程时间矩阵（分钟），包括对角线上区域内行程时间
        """
        self.n_nodes = n_nodes
        self.express_num = express_num
        self.premium_num = premium_num
        self.total_cars = express_num + premium_num
        self.feature_spec = PostStateFeatureSpec(n_nodes, horizon_seconds, window_start_minutes)
        
        # 行程时间矩阵（分钟）- 包括对角线上区域内行程时间
        self.travel_matrix = travel_matrix
        
        # 行程率参数存储（用于时间生成）
        self.travel_rates = {}
        for i in range(self.n_nodes):
            for j in range(self.n_nodes):
                # 存储平均行程时间（分钟），包括i=j的情况
                self.travel_rates[(i, j)] = self.travel_matrix[i][j]
        
        # 收益计算器
        self.revenue_calculator = RevenueCalculator(pricing_config=pricing_config)
        
        # 添加日志记录器
        self.logger = logging.getLogger('environment')
        
        # 初始化车辆状态
        self._initialize_vehicle_distribution()
        
        # 使用优先队列维护在途车辆，按到达逻辑时间排序
        self.arrival_queue = []
        
        # 统计信息
        self.total_revenue = 0.0
        self.total_relocation_cost = 0.0
        self.served_passengers = 0
        self.rejected_passengers = 0
        self.served_by_vehicle_type = {"E": 0, "P": 0}

    def _initialize_vehicle_distribution(self):
        """初始化车辆分布"""
        # 初始化快车分布 - 均匀分配到各个区域
        express_cars = [self.express_num // self.n_nodes] * self.n_nodes
        remaining_express = self.express_num % self.n_nodes
        for i in range(remaining_express):
            express_cars[random.randint(0, self.n_nodes - 1)] += 1
        
        # 初始化专车分布 - 均匀分配到各个区域
        premium_cars = [self.premium_num // self.n_nodes] * self.n_nodes
        remaining_premium = self.premium_num % self.n_nodes
        for i in range(remaining_premium):
            premium_cars[random.randint(0, self.n_nodes - 1)] += 1
        
        # 初始化车辆状态字典
        self.express_idle_num = {i: express_cars[i] for i in range(self.n_nodes)}
        self.premium_idle_num = {i: premium_cars[i] for i in range(self.n_nodes)}
        
        # 初始化占用和重新调度车辆数量
        self.express_occupy_num = {(i, j): 0 for i in range(self.n_nodes) for j in range(self.n_nodes)}
        self.premium_occupy_num = {(i, j): 0 for i in range(self.n_nodes) for j in range(self.n_nodes)}
        self.express_relocation_num = {(i, j): 0 for i in range(self.n_nodes) for j in range(self.n_nodes)}
        self.premium_relocation_num = {(i, j): 0 for i in range(self.n_nodes) for j in range(self.n_nodes)}
        
        # 初始化收益统计
        self.revenue_by_type = {"express": 0.0, "premium": 0.0}
        self.cost_by_type = {"express": 0.0, "premium": 0.0}

       
    def update_express_from_relocation_to_idle(self, origin: int, destination: int) -> bool:
        """更新快车从重新调度到空闲状态"""
        key = (origin, destination)
        if key in self.express_relocation_num and self.express_relocation_num[key] > 0:
            self.express_relocation_num[key] -= 1
            self.express_idle_num[destination] += 1
            return True
        return False

    def update_premium_from_relocation_to_idle(self, origin: int, destination: int) -> bool:
        """更新专车从重新调度到空闲状态"""
        key = (origin, destination)
        if key in self.premium_relocation_num and self.premium_relocation_num[key] > 0:
            self.premium_relocation_num[key] -= 1
            self.premium_idle_num[destination] += 1
            return True
        return False

    def update_express_from_occupied_to_idle(self, origin: int, destination: int) -> bool:
        """更新快车从占用到空闲状态"""
        key = (origin, destination)
        if key in self.express_occupy_num and self.express_occupy_num[key] > 0:
            self.express_occupy_num[key] -= 1
            self.express_idle_num[destination] += 1
            return True
        return False

    def update_premium_from_occupied_to_idle(self, origin: int, destination: int) -> bool:
        """更新专车从占用到空闲状态"""
        key = (origin, destination)
        if key in self.premium_occupy_num and self.premium_occupy_num[key] > 0:
            self.premium_occupy_num[key] -= 1
            self.premium_idle_num[destination] += 1
            return True
        return False

    def print_vehicle_statistics(self):
        """记录车辆统计信息到日志"""
        stats = self.get_network_statistics()
        self.logger.info(f"车辆统计:")
        self.logger.info(f"  空闲快车: {stats.total_express_idle}")
        self.logger.info(f"  空闲专车: {stats.total_premium_idle}")
        self.logger.info(f"  占用快车: {stats.total_express_occupied}")
        self.logger.info(f"  占用专车: {stats.total_premium_occupied}")
        self.logger.info(f"  调度快车: {stats.total_express_relocating}")
        self.logger.info(f"  调度专车: {stats.total_premium_relocating}")
        self.logger.info(f"  在途队列: {stats.arrival_queue_size}")

    # ========== 队列操作方法 ==========
    
    def insert_arrival_queue(self, origin: int, destination: int, vehicle_type: str, car_state: CarState, arrival_logic_time: float):
        """
        按照 arrival_logic_time 升序插入到优先队列中
        
        Args:
            origin: 起点区域
            destination: 终点区域
            vehicle_type: 车辆类型 ("E"或"P")
            car_state: 车辆状态
            arrival_logic_time: 到达逻辑时间
        """
        car_on_the_way = CarOnTheWay(
            arrival_logic_time=arrival_logic_time,
            origin=origin,
            destination=destination,
            vehicle_type=vehicle_type,
            car_state=car_state
        )
        heapq.heappush(self.arrival_queue, car_on_the_way)
    
    def pop_arrival_queue(self) -> Optional[CarOnTheWay]:
        """删除并返回到达逻辑时间最早的车辆记录"""
        if self.arrival_queue:
            return heapq.heappop(self.arrival_queue)
        return None
            
    def peek_arrival_queue(self) -> Optional[CarOnTheWay]:
        """查看但不删除到达逻辑时间最早的车辆记录"""
        if self.arrival_queue:
            return self.arrival_queue[0]
        return None

    def get_earliest_arrival_time(self) -> float:
        """获取最早的车辆到达逻辑时间，如果没有则返回无穷大"""
        if self.arrival_queue:
            return self.arrival_queue[0].arrival_logic_time
        return float('inf')

    # ========== 核心方法：动作评估 ==========

    @staticmethod
    def _vehicle_record(vehicle_type: str, car_state: CarState, remaining_seconds: float):
        if vehicle_type not in ("E", "P") or car_state not in (CarState.OCCUPIED, CarState.RELOCATING):
            raise ValueError("在途车辆必须为E/P车型及载客/调位状态")
        return (0.0 if vehicle_type == "E" else 1.0,
                0.0 if car_state == CarState.OCCUPIED else 1.0, float(remaining_seconds))

    def in_transit_vehicle_records(self, current_time: float) -> Tuple[np.ndarray, ...]:
        """只读扫描队列，逐车保留三列，并按目的地组织；不取平均或截断ETA。"""
        groups = [[] for _ in range(self.n_nodes)]
        for car in self.arrival_queue:
            groups[car.destination].append(self._vehicle_record(
                car.vehicle_type, car.car_state, max(0.0, car.arrival_logic_time - current_time)))
        return tuple(np.asarray(sorted(rows), dtype=np.float32).reshape(-1, 3) for rows in groups)

    def build_post_decision_state(
        self, current_time: float, vehicle_vector: Optional[np.ndarray] = None,
        *, pending_trip: Optional[Tuple[int, str, CarState, float]] = None,
        vehicle_records: Optional[Tuple[np.ndarray, ...]] = None,
    ) -> PostDecisionState:
        """候选加入一辆虚拟在途车；实际执行从队列取得相同逐车数据。"""
        if vehicle_vector is None:
            vehicle_vector = self.get_vehicle_distribution_vector()
        if vehicle_records is None:
            vehicle_records = self.in_transit_vehicle_records(current_time)
        groups = list(vehicle_records)
        if pending_trip is not None:
            destination, vehicle_type, car_state, duration = pending_trip
            # 与实际排程先加再减的浮点运算一致，便于逐字段核查候选与执行快照。
            remaining = max(0.0, (current_time + duration) - current_time)
            record = self._vehicle_record(vehicle_type, car_state, remaining)
            rows = [tuple(row) for row in groups[destination]] + [record]
            groups[destination] = np.asarray(sorted(rows), dtype=np.float32).reshape(-1, 3)
        return PostDecisionState(vehicle_vector, self.feature_spec.clock_features(current_time),
                                 tuple(groups), self.feature_spec.horizon_seconds)
    
    def evaluate_dispatching_action(
        self, origin: int, destination: int, vehicle_type: str,
        travel_time_seconds: Optional[float] = None,
        *, current_time: float,
        vehicle_records: Optional[Tuple[np.ndarray, ...]] = None,
        base_vehicle_vector: Optional[np.ndarray] = None,
    ) -> ActionEvaluation:
        """
        评估派单动作 - 使用订单行程时间计算即时收益和决策后状态
        
        Args:
            origin: 起点区域
            destination: 终点区域
            vehicle_type: 车辆类型 ("E"或"P")
            travel_time_seconds: 订单的载客用时。单车自动派单可在此抽样一次。
            
        Returns:
            ActionEvaluation 包含行程时间、估计即时收益和决策后状态
        """
        if travel_time_seconds is None:
            travel_time_seconds = self.get_travel_time(origin, destination)
        
        # 2. 计算估计即时收益
        estimated_revenue = self.revenue_calculator.calculate_trip_revenue(
            origin, destination, vehicle_type, travel_time_seconds
        )
        
        # 3. 构建动作表示
        action = 0 if vehicle_type == "E" else 1  # 0=快车, 1=专车
        
        # 4. 模拟执行动作，生成决策后状态 S_t^a
        post_state_vector = self._simulate_dispatching_action(
            origin, destination, vehicle_type, base_vehicle_vector=base_vehicle_vector)
        post_decision_state = self.build_post_decision_state(
            current_time, post_state_vector,
            pending_trip=(destination, vehicle_type, CarState.OCCUPIED, travel_time_seconds),
            vehicle_records=vehicle_records,
        )
        
        return ActionEvaluation(
            action=action,
            travel_time_seconds=travel_time_seconds,
            estimated_immediate_reward=estimated_revenue,
            post_decision_state=post_decision_state
        )
    
    def evaluate_rebalancing_action(
        self, origin: int, destination: int, vehicle_type: str, *, current_time: float,
        vehicle_records: Optional[Tuple[np.ndarray, ...]] = None,
        base_vehicle_vector: Optional[np.ndarray] = None,
    ) -> ActionEvaluation:
        """
        评估重新平衡动作 - 生成行程时间、计算即时成本、并生成决策后状态
        
        Args:
            origin: 起点区域（车辆当前位置）
            destination: 目标区域
            vehicle_type: 车辆类型 ("E"或"P")
            
        Returns:
            ActionEvaluation 包含行程时间、估计即时成本和决策后状态
        """
        if origin == destination:
            # 留在原地：没有行程时间，没有成本
            travel_time_seconds = 0
            estimated_cost = 0.0
        else:
            # 正常重新平衡调度：计算行程时间和成本
            travel_time_seconds = self.get_travel_time(origin, destination)
            estimated_cost = self.revenue_calculator.calculate_relocation_cost(
                origin, destination, vehicle_type, travel_time_seconds
            )
        
        # 3. 构建动作表示
        action = destination  # 目标区域编号
        
        # 4. 模拟执行动作，生成决策后状态 S_t^a
        post_state_vector = self._simulate_rebalancing_action(
            origin, destination, vehicle_type, base_vehicle_vector=base_vehicle_vector)
        pending_trip = None if origin == destination else (
            destination, vehicle_type, CarState.RELOCATING, travel_time_seconds)
        post_decision_state = self.build_post_decision_state(
            current_time, post_state_vector, pending_trip=pending_trip, vehicle_records=vehicle_records)
        
        return ActionEvaluation(
            action=action,
            travel_time_seconds=travel_time_seconds,
            estimated_immediate_reward=estimated_cost,  # 注意：重新平衡时是成本，可能是负值
            post_decision_state=post_decision_state
        )
    
    def _simulate_dispatching_action(self, origin: int, destination: int, vehicle_type: str,
                                    *, base_vehicle_vector: Optional[np.ndarray] = None) -> np.ndarray:
        """
        模拟派单动作，返回决策后状态向量（不实际修改网络状态）
        
        Args:
            origin: 起点区域
            destination: 终点区域
            vehicle_type: 车辆类型 ("E"或"P")
            
        Returns:
            模拟执行动作后的车辆分布向量
        """
        if base_vehicle_vector is not None:
            vector = base_vehicle_vector.copy()
            premium = vehicle_type != 'E'
            idle = self.premium_idle_num if premium else self.express_idle_num
            if idle[origin] > 0:
                vector[premium*self.n_nodes + origin] -= 1
                offset = 2*self.n_nodes + premium*self.n_nodes**2
                vector[offset + origin*self.n_nodes + destination] += 1
            return vector
        # 创建当前车辆分布的深拷贝
        express_idle_copy = self.express_idle_num.copy()
        premium_idle_copy = self.premium_idle_num.copy()
        express_occupy_copy = self.express_occupy_num.copy()
        premium_occupy_copy = self.premium_occupy_num.copy()
        
        # 模拟状态更新（不区分origin==destination的情况）
        if vehicle_type == "E":
            if express_idle_copy[origin] > 0:
                express_idle_copy[origin] -= 1
                express_occupy_copy[(origin, destination)] += 1
        else:  # Premium
            if premium_idle_copy[origin] > 0:
                premium_idle_copy[origin] -= 1
                premium_occupy_copy[(origin, destination)] += 1
        
        # 从模拟状态构建向量
        return self._build_vehicle_distribution_vector(
            express_idle_copy, premium_idle_copy,
            express_occupy_copy, premium_occupy_copy,
            self.express_relocation_num, self.premium_relocation_num
        )
    
    def _simulate_rebalancing_action(self, origin: int, destination: int, vehicle_type: str,
                                    *, base_vehicle_vector: Optional[np.ndarray] = None) -> np.ndarray:
        """
        模拟重新平衡动作，返回决策后状态向量（不实际修改网络状态）
        
        Args:
            origin: 起点区域
            destination: 目标区域
            vehicle_type: 车辆类型 ("E"或"P")
            
        Returns:
            模拟执行动作后的车辆分布向量
        """
        if base_vehicle_vector is not None:
            vector = base_vehicle_vector.copy()
            if origin != destination:
                premium = vehicle_type != 'E'
                idle = self.premium_idle_num if premium else self.express_idle_num
                if idle[origin] > 0:
                    vector[premium*self.n_nodes + origin] -= 1
                    offset = 2*self.n_nodes + (2+premium)*self.n_nodes**2
                    vector[offset + origin*self.n_nodes + destination] += 1
            return vector
        if origin == destination:
            return self.get_vehicle_distribution_vector()

        # 创建当前车辆分布的深拷贝
        express_idle_copy = self.express_idle_num.copy()
        premium_idle_copy = self.premium_idle_num.copy()
        express_relocation_copy = self.express_relocation_num.copy()
        premium_relocation_copy = self.premium_relocation_num.copy()
        
        # 模拟跨区域调位
        if vehicle_type == "E":
            if express_idle_copy[origin] > 0:
                express_idle_copy[origin] -= 1
                express_relocation_copy[(origin, destination)] += 1
        else:  # Premium
            if premium_idle_copy[origin] > 0:
                premium_idle_copy[origin] -= 1
                premium_relocation_copy[(origin, destination)] += 1
        
        # 从模拟状态构建向量
        return self._build_vehicle_distribution_vector(
            express_idle_copy, premium_idle_copy,
            self.express_occupy_num, self.premium_occupy_num,
            express_relocation_copy, premium_relocation_copy
        )
    
    def _build_vehicle_distribution_vector(self, 
                                          express_idle: Dict,
                                          premium_idle: Dict,
                                          express_occupy: Dict,
                                          premium_occupy: Dict,
                                          express_relocation: Dict,
                                          premium_relocation: Dict) -> np.ndarray:
        """从给定的状态字典构建车辆分布向量"""
        vector = []
        
        # 1. 空闲车辆数量
        for i in range(self.n_nodes):
            vector.append(express_idle[i])
        for i in range(self.n_nodes):
            vector.append(premium_idle[i])
        
        # 2. 占用车辆数量（按OD对，包括origin==destination的情况）
        for i in range(self.n_nodes):
            for j in range(self.n_nodes):
                vector.append(express_occupy[(i, j)])
        for i in range(self.n_nodes):
            for j in range(self.n_nodes):
                vector.append(premium_occupy[(i, j)])
        
        # 3. 重新调度车辆数量（按OD对，包括origin==destination的情况）
        for i in range(self.n_nodes):
            for j in range(self.n_nodes):
                vector.append(express_relocation[(i, j)])
        for i in range(self.n_nodes):
            for j in range(self.n_nodes):
                vector.append(premium_relocation[(i, j)])
        
        return np.array(vector, dtype=np.float32)

    # ========== 核心方法：动作执行 ==========
    
    def execute_dispatching_action(self, origin: int, destination: int, vehicle_type: str, 
                                travel_time_seconds: float, current_time: float,
                                *, capture_post_state: bool = True) -> Tuple[bool, float, Optional[PostDecisionState]]:
        """
        执行派单动作 - 使用之前评估时生成的行程时间
        
        Args:
            origin: 起点区域
            destination: 终点区域
            vehicle_type: 车辆类型 ("E"或"P")
            travel_time_seconds: 当前订单的载客用时（包括起终点相同的订单）
            current_time: 当前逻辑时间
            capture_post_state: 自动派单调用方不使用快照时，可省去该数据构造
            
        Returns:
            (success, actual_revenue, post_decision_state)
        """
        success = False
        actual_revenue = 0.0
        post_decision_state = None
        
        if vehicle_type == "E":
            if self.express_idle_num[origin] > 0:
                # 更新车辆状态（包括origin==destination的情况）
                self.express_idle_num[origin] -= 1
                self.express_occupy_num[(origin, destination)] += 1
                
                # 计算实际收益（基于实际行程时间）
                actual_revenue = self.revenue_calculator.calculate_trip_revenue(
                    origin, destination, "E", travel_time_seconds
                )
                
                # 添加到在途队列（包括origin==destination的情况）
                arrival_time = current_time + travel_time_seconds
                self.insert_arrival_queue(origin, destination, "E", CarState.OCCUPIED, arrival_time)
                
                # 获取真实的决策后状态 S_t^a
                if capture_post_state:
                    post_state_vector = self.get_vehicle_distribution_vector()
                    post_decision_state = self.build_post_decision_state(current_time, post_state_vector)
                
                # 更新统计
                self.total_revenue += actual_revenue
                self.revenue_by_type["express"] += actual_revenue
                self.served_passengers += 1
                self.served_by_vehicle_type["E"] += 1
                
                # 记录区域内出行
                if origin == destination:
                    self.logger.info(f"区域内出行派单: 快车服务区域内出行{origin}，行程时间{travel_time_seconds:.1f}s，收益¥{actual_revenue:.2f}")
                
                success = True
        else:  # Premium
            if self.premium_idle_num[origin] > 0:
                # 更新车辆状态（包括origin==destination的情况）
                self.premium_idle_num[origin] -= 1
                self.premium_occupy_num[(origin, destination)] += 1
                
                # 计算实际收益
                actual_revenue = self.revenue_calculator.calculate_trip_revenue(
                    origin, destination, "P", travel_time_seconds
                )
                
                # 添加到在途队列（包括origin==destination的情况）
                arrival_time = current_time + travel_time_seconds
                self.insert_arrival_queue(origin, destination, "P", CarState.OCCUPIED, arrival_time)
                
                # 获取真实的决策后状态 S_t^a
                if capture_post_state:
                    post_state_vector = self.get_vehicle_distribution_vector()
                    post_decision_state = self.build_post_decision_state(current_time, post_state_vector)
                
                # 更新统计
                self.total_revenue += actual_revenue
                self.revenue_by_type["premium"] += actual_revenue
                self.served_passengers += 1
                self.served_by_vehicle_type["P"] += 1
                
                # 记录区域内出行
                if origin == destination:
                    self.logger.info(f"区域内出行派单: 专车服务区域内出行{origin}，行程时间{travel_time_seconds:.1f}s，收益¥{actual_revenue:.2f}")
                
                success = True
        
        return success, actual_revenue, post_decision_state
    
    def execute_rebalancing_action(self, origin: int, destination: int, vehicle_type: str,
                                travel_time_seconds: float, current_time: float) -> Tuple[bool, float, PostDecisionState]:
        """
        执行重新平衡动作 - 使用之前评估时生成的行程时间
        
        Args:
            origin: 起点区域
            destination: 目标区域
            vehicle_type: 车辆类型 ("E"或"P")
            travel_time_seconds: 之前评估时生成的行程时间
            current_time: 当前逻辑时间
            
        Returns:
            (success, actual_cost, post_decision_state)
        """
        success = False
        actual_cost = 0.0
        post_decision_state = None
        
        if origin == destination:
            # 留在原地：不更新车辆状态，不添加到队列，立即返回
            post_state_vector = self.get_vehicle_distribution_vector()
            post_decision_state = self.build_post_decision_state(current_time, post_state_vector)
            return True, 0.0, post_decision_state
            
        # 正常重新平衡调度
        if vehicle_type == "E":
            if self.express_idle_num[origin] > 0:
                # 更新车辆状态
                self.express_idle_num[origin] -= 1
                self.express_relocation_num[(origin, destination)] += 1
                
                # 计算实际成本（负值）
                actual_cost = self.revenue_calculator.calculate_relocation_cost(
                    origin, destination, "E", travel_time_seconds
                )
                
                # 添加到在途队列
                arrival_time = current_time + travel_time_seconds
                self.insert_arrival_queue(origin, destination, "E", CarState.RELOCATING, arrival_time)
                
                # 获取真实的决策后状态 S_t^a
                post_state_vector = self.get_vehicle_distribution_vector()
                post_decision_state = self.build_post_decision_state(current_time, post_state_vector)
                
                # 更新统计
                self.total_relocation_cost += actual_cost
                self.cost_by_type["express"] += actual_cost
                
                success = True
        else:  # Premium
            if self.premium_idle_num[origin] > 0:
                # 更新车辆状态
                self.premium_idle_num[origin] -= 1
                self.premium_relocation_num[(origin, destination)] += 1
                
                # 计算实际成本
                actual_cost = self.revenue_calculator.calculate_relocation_cost(
                    origin, destination, "P", travel_time_seconds
                )
                
                # 添加到在途队列
                arrival_time = current_time + travel_time_seconds
                self.insert_arrival_queue(origin, destination, "P", CarState.RELOCATING, arrival_time)
                
                # 获取真实的决策后状态 S_t^a
                post_state_vector = self.get_vehicle_distribution_vector()
                post_decision_state = self.build_post_decision_state(current_time, post_state_vector)
                
                # 更新统计
                self.total_relocation_cost += actual_cost
                self.cost_by_type["premium"] += actual_cost
                
                success = True
        
        return success, actual_cost, post_decision_state

    # ========== 行程时间生成 ==========
    
    def get_travel_time(self, origin: int, destination: int) -> float:
        """
        根据指数分布生成行程时间（逻辑时间，单位：秒）
        
        Args:
            origin: 起点区域
            destination: 终点区域
            
        Returns:
            行程时间（秒）
        """
        # 获取平均行程时间（分钟），包括origin==destination的情况
        mean_travel_time_minutes = self.travel_rates[(origin, destination)]
        
        # 确保平均行程时间至少为0.1分钟（6秒），避免数值问题
        if mean_travel_time_minutes <= 0:
            self.logger.warning(f"行程时间矩阵中({origin}, {destination})的值为{mean_travel_time_minutes}，设为0.1分钟")
            mean_travel_time_minutes = 0.1
        
        # 对于指数分布，λ = 1/平均时间
        travel_rate = 1.0 / mean_travel_time_minutes
        
        # 生成指数分布的行程时间（分钟）
        u = random.random()
        travel_time_minutes = -math.log(1 - u) / travel_rate
        
        # 确保生成的行程时间至少为0.01分钟（0.6秒）
        travel_time_minutes = max(travel_time_minutes, 0.01)
        
        # 转换为秒（因为环境中使用秒作为逻辑时间单位）
        travel_time_seconds = travel_time_minutes * 60
        
        # 记录起终点相同的情况
        if origin == destination:
            self.logger.debug(f"区域内出行时间生成: 区域{origin}, "
                            f"平均时间={mean_travel_time_minutes:.2f}min, "
                            f"生成时间={travel_time_minutes:.2f}min = {travel_time_seconds:.1f}s")
        
        return travel_time_seconds
    
    # ========== 状态向量获取 ==========
    
    def get_vehicle_distribution_vector(self) -> np.ndarray:
        """获取当前实际的车辆分布向量"""
        return self._build_vehicle_distribution_vector(
            self.express_idle_num, self.premium_idle_num,
            self.express_occupy_num, self.premium_occupy_num,
            self.express_relocation_num, self.premium_relocation_num
        )
    
    # ========== 其他方法 ==========
    
    def get_idle_vehicles_at_node(self, node: int, vehicle_type: str = None) -> int:
        """获取指定节点的空闲车辆数量"""
        if vehicle_type == "E":
            return self.express_idle_num.get(node, 0)
        elif vehicle_type == "P":
            return self.premium_idle_num.get(node, 0)
        else:
            return self.express_idle_num.get(node, 0) + self.premium_idle_num.get(node, 0)
    
    def has_idle_vehicles_at_node(self, node: int, vehicle_type: str = None) -> bool:
        """检查指定节点是否有空闲车辆"""
        return self.get_idle_vehicles_at_node(node, vehicle_type) > 0
    
    def get_total_idle_vehicles(self, vehicle_type: str = None) -> int:
        """获取总的空闲车辆数量"""
        if vehicle_type == "E":
            return sum(self.express_idle_num.values())
        elif vehicle_type == "P":
            return sum(self.premium_idle_num.values())
        else:
            return sum(self.express_idle_num.values()) + sum(self.premium_idle_num.values())
    
    def get_total_occupied_vehicles(self, vehicle_type: str = None) -> int:
        """获取总的占用车辆数量"""
        if vehicle_type == "E":
            return sum(self.express_occupy_num.values())
        elif vehicle_type == "P":
            return sum(self.premium_occupy_num.values())
        else:
            return sum(self.express_occupy_num.values()) + sum(self.premium_occupy_num.values())
    
    def get_total_relocation_vehicles(self, vehicle_type: str = None) -> int:
        """获取总的调度车辆数量"""
        if vehicle_type == "E":
            return sum(self.express_relocation_num.values())
        elif vehicle_type == "P":
            return sum(self.premium_relocation_num.values())
        else:
            return sum(self.express_relocation_num.values()) + sum(self.premium_relocation_num.values())
    
    def get_network_statistics(self) -> NetworkStats:
        """获取网络统计信息"""
        return NetworkStats(
            total_express_idle=self.get_total_idle_vehicles("E"),
            total_premium_idle=self.get_total_idle_vehicles("P"),
            total_express_occupied=self.get_total_occupied_vehicles("E"),
            total_premium_occupied=self.get_total_occupied_vehicles("P"),
            total_express_relocating=self.get_total_relocation_vehicles("E"),
            total_premium_relocating=self.get_total_relocation_vehicles("P"),
            arrival_queue_size=len(self.arrival_queue)
        )
    
    def get_financial_statistics(self) -> Dict[str, float]:
        """获取财务统计信息"""
        total_profit = self.total_revenue + self.total_relocation_cost
        
        return {
            "total_revenue": self.total_revenue,
            "total_relocation_cost": self.total_relocation_cost,
            "total_profit": total_profit,
            "revenue_express": self.revenue_by_type["express"],
            "revenue_premium": self.revenue_by_type["premium"],
            "cost_express": self.cost_by_type["express"],
            "cost_premium": self.cost_by_type["premium"],
            "avg_revenue_per_trip": self.total_revenue / max(1, self.served_passengers)
        }
    
    def get_service_statistics(self) -> Dict[str, Any]:
        """获取服务统计信息"""
        total_passengers = self.served_passengers + self.rejected_passengers
        return {
            "served_passengers": self.served_passengers,
            "rejected_passengers": self.rejected_passengers,
            "total_passengers": total_passengers,
            "service_rate": self.served_passengers / max(1, total_passengers),
            "express_utilization": self.get_total_occupied_vehicles("E") / max(1, self.express_num),
            "premium_utilization": self.get_total_occupied_vehicles("P") / max(1, self.premium_num)
        }
    
    def validate_vehicle_count(self) -> bool:
        """验证车辆总数是否保持不变"""
        total_express = (self.get_total_idle_vehicles("E") + 
                        self.get_total_occupied_vehicles("E") + 
                        self.get_total_relocation_vehicles("E"))
        total_premium = (self.get_total_idle_vehicles("P") + 
                        self.get_total_occupied_vehicles("P") + 
                        self.get_total_relocation_vehicles("P"))
        total = total_express + total_premium
        
        is_valid = total == self.total_cars
        return is_valid
    
    def reset(self):
        """重置网络状态（用于新的episode）"""
        # 重新初始化车辆分布
        self._initialize_vehicle_distribution()
        
        # 清空在途队列
        self.arrival_queue = []
        
        # 重置统计信息
        self.total_revenue = 0.0
        self.total_relocation_cost = 0.0
        self.revenue_by_type = {"express": 0.0, "premium": 0.0}
        self.cost_by_type = {"express": 0.0, "premium": 0.0}
        self.served_passengers = 0
        self.rejected_passengers = 0
        self.served_by_vehicle_type = {"E": 0, "P": 0}
# ========== 第三部分：使用nhpp包的高效NHPP乘客生成器 ==========

import numpy as np
import random
import time
from collections import deque, defaultdict
from typing import Optional, Dict, List, Tuple

try:
    from nhpp import NonHomogeneousPoissonProcess
    NHPP_AVAILABLE = True
except ImportError:
    NHPP_AVAILABLE = False


def expected_passenger_count(coefficients, horizon):
    """对非负到达强度 max(0, λ(t)) 积分。"""
    polynomial = np.polynomial.Polynomial(coefficients)
    roots = polynomial.roots()
    points = sorted([0.0, horizon, *(float(r.real) for r in roots
                                     if np.isreal(r) and 0 < r.real < horizon)])
    integral = polynomial.integ()
    return sum(float(integral(right) - integral(left))
               for left, right in zip(points, points[1:])
               if polynomial((left + right) / 2) > 0)

class EfficientNHPPPassengerGenerator:
    """
    高效NHPP乘客生成器 - 使用nhpp包生成非齐次泊松过程
    """
    
    def __init__(self, n_nodes: int, passenger_generation_logic_time: float, 
                 nhpp_parameters: dict, use_nhpp_package: bool = True,
                 legacy_passenger_generation: bool = False, *,
                 travel_matrix: Optional[np.ndarray] = None,
                 revenue_calculator: Optional[RevenueCalculator] = None,
                 behavioral_epsilon: float = DEFAULT_BEHAVIORAL_EPSILON,
                 passenger_choice_config=None):
        """
        初始化高效NHPP乘客生成器
        
        Args:
            n_nodes: 节点数量（应为9，对应9个区域）
            passenger_generation_logic_time: 乘客生成的逻辑时间限制（秒）
            nhpp_parameters: NHPP参数字典，格式为{(i,j): (coeff, lambda_max)}
                            coeff: [a0, a1, a2, a3] 对应 λ(t) = a0 + a1·t + a2·t² + a3·t³
                            lambda_max: 最大到达率（乘客/秒）
            use_nhpp_package: 是否使用nhpp包（如果可用）
            travel_matrix: 训练期 OD 平均行程时间矩阵（分钟），用于事前效用分类
            revenue_calculator: 与环境共用的收益/调度成本计算器
            behavioral_epsilon: 乘客效用容忍阈值，默认4；不是智能体探索率
        """
        self.n_nodes = n_nodes
        self.passenger_generation_logic_time = float(passenger_generation_logic_time)
        if not math.isfinite(self.passenger_generation_logic_time) or self.passenger_generation_logic_time < 0:
            raise ValueError("乘客生成时间必须为有限的非负数")
        self.nhpp_parameters = nhpp_parameters
        self.legacy_passenger_generation = bool(legacy_passenger_generation)
        self.passenger_generation_mode = 'legacy' if self.legacy_passenger_generation else 'corrected'
        
        # 分离系数和λ_max
        self.coefficients_dict = {}
        self.lambda_max_dict = {}
        
        for (i, j), (coeff, lambda_max) in nhpp_parameters.items():
            coeff = np.asarray(coeff, dtype=float)
            if coeff.shape != (4,) or not np.all(np.isfinite(coeff)):
                raise ValueError(f"OD({i}→{j}) 的需求系数必须为四个有限数")
            if not math.isfinite(lambda_max) or lambda_max < 0:
                raise ValueError(f"OD({i}→{j}) 的到达率上界无效")
            if self.legacy_passenger_generation:
                # 旧版利润对照：保留表内上界，不按多项式极值修正。
                self.coefficients_dict[(i, j)] = coeff
                self.lambda_max_dict[(i, j)] = lambda_max
                continue
            polynomial = np.polynomial.Polynomial(coeff)
            horizon = self.passenger_generation_logic_time
            points = [0.0, horizon, *(float(r.real) for r in polynomial.deriv().roots()
                                      if np.isreal(r) and 0 < r.real < horizon)]
            bound = max(lambda_max, float(np.max(polynomial(points))))
            if not math.isfinite(bound):
                raise ValueError(f"OD({i}→{j}) 的到达强度不是有限数")
            self.coefficients_dict[(i, j)] = coeff
            self.lambda_max_dict[(i, j)] = bound * (1 + 1e-10)
        
        # 检查nhpp包是否可用
        # 旧训练记录实际使用备用 thinning；不随当前是否安装 nhpp 改变生成方式。
        self.use_nhpp = use_nhpp_package and NHPP_AVAILABLE and not self.legacy_passenger_generation
        
        # 每个 OD 按效用划分类型，行为 epsilon 与智能体探索率分开。
        if travel_matrix is None or np.shape(travel_matrix) != (n_nodes, n_nodes):
            raise ValueError("按效用生成乘客需要提供对应区域的 travel_matrix（分钟）")
        self.utility_choice = UtilityPassengerChoice(
            travel_matrix, revenue_calculator if revenue_calculator is not None else RevenueCalculator(),
            behavioral_epsilon, passenger_choice_config=passenger_choice_config)
        
        # 乘客队列
        self.passenger_queue = deque()
        self.next_id = 0
        
        # 生成统计
        self.generation_stats = {
            'total_generated': 0,
            'express_count': 0,
            'dual_count': 0, 
            'premium_count': 0,
            'same_origin_destination_count': 0,
            'od_counts': defaultdict(int),
            'expected_total_passengers': 0.0,
            'actual_total_passengers': 0,
            'generation_time': 0.0,
            'od_generation_counts': defaultdict(int),
            'total_lambda_max': sum(lambda_max for lambda_max in self.lambda_max_dict.values()),
            'same_od_details': {},
            'using_nhpp_package': self.use_nhpp
        }
        
        # 添加日志记录器
        import logging
        self.logger = logging.getLogger('environment')
        
        self.logger.info(f"高效NHPP乘客生成器初始化完成")
        self.logger.info(f"乘客生成模式: {self.passenger_generation_mode}")
        self.logger.info("乘客类型按效用确定：行为 epsilon=%.1f，c=gamma+beta，质量60/100",
                         self.utility_choice.behavioral_epsilon)
        self.logger.info(f"使用{'nhpp包' if self.use_nhpp else '备用thinning算法'}")
        self.logger.info(f"OD对数量: {len(self.coefficients_dict)}")
        self.logger.info(f"总λ_max: {self.generation_stats['total_lambda_max']:.6f} 乘客/秒")
        self.logger.info(f"乘客期望数上界: {self.generation_stats['total_lambda_max'] * self.passenger_generation_logic_time:.0f}")
        
        if not self.use_nhpp and use_nhpp_package:
            self.logger.info("nhpp 接口不可用，使用本地 thinning 算法")
    
    def _create_lambda_function(self, coeff):
        """创建λ(t)函数"""
        a0, a1, a2, a3 = coeff
        
        def lambda_func(t):
            # λ(t) = a0 + a1·t + a2·t² + a3·t³
            return max(0.0, a0 + a1*t + a2*t*t + a3*t*t*t)
        
        return lambda_func
    
    def _generate_with_nhpp_package(self, i: int, j: int) -> np.ndarray:
        """
        使用nhpp包生成NHPP事件
        
        Args:
            i: 起点区域索引
            j: 终点区域索引
            
        Returns:
            事件时间数组（秒）
        """
        coeff = self.coefficients_dict.get((i, j))
        if coeff is None:
            return np.array([])
        
        # 创建λ(t)函数
        lambda_func = self._create_lambda_function(coeff)
        
        try:
            # 使用nhpp包生成事件
            nhpp = NonHomogeneousPoissonProcess(
                lambda_func, 
                t_min=0, 
                t_max=self.passenger_generation_logic_time
            )
            
            events = nhpp.generate()
            
            # 确保返回的是numpy数组
            if isinstance(events, list):
                events = np.array(events)
            elif events is None:
                events = np.array([])
            
            return events
            
        except Exception as e:
            raise RuntimeError(f"使用nhpp包生成OD({i}→{j})失败") from e
    
    def _generate_with_backup_thinning(self, i: int, j: int) -> np.ndarray:
        """
        备用thinning算法生成NHPP事件
        
        Args:
            i: 起点区域索引
            j: 终点区域索引
            
        Returns:
            事件时间数组（秒）
        """
        if self.legacy_passenger_generation:
            return self._generate_with_legacy_thinning(i, j)

        coeff = self.coefficients_dict.get((i, j))
        lambda_max = self.lambda_max_dict.get((i, j), 0.0)
        
        if coeff is None or lambda_max <= 0:
            return np.array([])
        
        # 创建λ(t)函数
        lambda_func = self._create_lambda_function(coeff)
        
        # 简单thinning算法
        events = []
        t = 0.0
        
        while True:
            t += np.random.exponential(1.0 / lambda_max)
            
            if t >= self.passenger_generation_logic_time:
                break
            
            # 计算接受概率
            lambda_current = lambda_func(t)
            accept_prob = lambda_current / lambda_max
            if accept_prob > 1.0:
                raise RuntimeError(f"OD({i}→{j}) 在 {t:.3f}s 的到达率超过上界")
            
            if np.random.random() < accept_prob:
                events.append(t)
        
        return np.array(events)
    
    def _generate_with_legacy_thinning(self, i: int, j: int) -> np.ndarray:
        """复现修复前的随机数变换、迭代上限和接受概率截断，仅用于旧版对照。"""
        coeff = self.coefficients_dict.get((i, j))
        lambda_max = self.lambda_max_dict.get((i, j), 0.0)
        if coeff is None or lambda_max <= 0:
            return np.array([])
        lambda_func = self._create_lambda_function(coeff)
        events = []
        t = 0.0
        max_iterations = int(lambda_max * self.passenger_generation_logic_time * 3)
        for _ in range(max_iterations):
            u = np.random.random()
            interval = -np.log(1 - u) / lambda_max
            t += interval
            if t >= self.passenger_generation_logic_time:
                break
            lambda_current = lambda_func(t)
            accept_prob = lambda_current / lambda_max if lambda_max > 0 else 0
            accept_prob = min(1.0, max(0.0, accept_prob))
            if np.random.random() < accept_prob:
                events.append(t)
        return np.array(events)

    def _compute_expected_passengers(self):
        """计算各 OD 的乘客期望数和其中的区域内出行。"""
        expected_by_od = {
            od: expected_passenger_count(coeff, self.passenger_generation_logic_time)
            for od, coeff in self.coefficients_dict.items()
        }
        total_expected = sum(expected_by_od.values())
        same_od_expected = sum(count for (i, j), count in expected_by_od.items() if i == j)
        self.generation_stats['expected_total_passengers'] = total_expected
        self.generation_stats['expected_same_od_passengers'] = same_od_expected
        self.generation_stats['same_od_proportion'] = same_od_expected / total_expected if total_expected > 0 else 0
        
        self.logger.info(f"计算期望乘客数: {total_expected:.1f}")
        self.logger.info(f"其中区域内出行期望: {same_od_expected:.1f} ({self.generation_stats['same_od_proportion']*100:.1f}%)")
    
    def generate_nhpp_passengers_fast(self) -> int:
        """
        快速生成NHPP乘客
        
        Returns:
            生成的乘客总数
        """
        start_time = time.time()
        
        self.logger.info(f"开始生成NHPP乘客 (时间范围: {self.passenger_generation_logic_time:.1f}s)")
        self.logger.info(f"使用{'nhpp包' if self.use_nhpp else '备用thinning算法'}")
        self.logger.info(f"总λ_max: {self.generation_stats['total_lambda_max']:.6f} 乘客/秒")
        
        # 清空队列和统计
        self.passenger_queue = deque()
        self.next_id = 0
        self._reset_statistics()
        
        # 计算期望值
        self._compute_expected_passengers()
        
        # 并行处理OD对（使用线程池）
        try:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            
            all_arrivals = []
            od_keys = list(self.coefficients_dict.keys())
            
            # 使用线程池并行生成
            with ThreadPoolExecutor(max_workers=max(1, min(8, len(od_keys)))) as executor:
                # 提交所有任务
                future_to_od = {}
                for od_key in od_keys:
                    i, j = od_key
                    if self.use_nhpp:
                        future = executor.submit(self._generate_with_nhpp_package, i, j)
                    else:
                        future = executor.submit(self._generate_with_backup_thinning, i, j)
                    future_to_od[future] = od_key
                
                # 收集结果
                for future in as_completed(future_to_od):
                    od_key = future_to_od[future]
                    i, j = od_key
                    try:
                        arrivals = future.result()
                        if arrivals is not None and len(arrivals) > 0:
                            # 转换为(时间, i, j)格式
                            for t in arrivals:
                                all_arrivals.append((t, i, j))
                            
                            self.generation_stats['od_generation_counts'][od_key] = len(arrivals)
                            
                            # 记录生成较多的OD对
                            if len(arrivals) > 5:
                                lambda_max = self.lambda_max_dict.get((i, j), 0)
                                self.logger.debug(f"OD({i}→{j}): λ_max={lambda_max:.6f}, 生成{len(arrivals)}名乘客")
                    except Exception as e:
                        raise RuntimeError(f"生成OD({i}→{j})失败") from e
        except ImportError:
            # 如果没有concurrent.futures，使用串行生成
            self.logger.warning("未找到concurrent.futures，使用串行生成")
            all_arrivals = []
            
            for (i, j) in self.coefficients_dict.keys():
                if self.use_nhpp:
                    arrivals = self._generate_with_nhpp_package(i, j)
                else:
                    arrivals = self._generate_with_backup_thinning(i, j)
                
                if arrivals is not None and len(arrivals) > 0:
                    for t in arrivals:
                        all_arrivals.append((t, i, j))
                    
                    self.generation_stats['od_generation_counts'][(i, j)] = len(arrivals)
                    
                    if len(arrivals) > 5:
                        lambda_max = self.lambda_max_dict.get((i, j), 0)
                        self.logger.debug(f"OD({i}→{j}): λ_max={lambda_max:.6f}, 生成{len(arrivals)}名乘客")
        
        # 按到达时间排序
        all_arrivals.sort(key=lambda x: x[0])
        
        self.logger.info(f"共生成{len(all_arrivals)}个候选到达时间，正在分配乘客类型...")
        
        # 所有到达先生成完，再独立抽取偏好；分类不使用车辆可用性或未来行程。
        labels = self.utility_choice.sample_types(
            [item[1] for item in all_arrivals], [item[2] for item in all_arrivals])
        kinds = (PassengerType.EXPRESS, PassengerType.DUAL, PassengerType.PREMIUM)
        for (arrival_time, origin, destination), label in zip(all_arrivals, labels):
            passenger_type = kinds[int(label)]
            
            # 创建乘客
            passenger = Passenger(
                passenger_id=self.next_id,
                arrival_logic_time=arrival_time,
                origin=origin,
                destination=destination,
                passenger_type=passenger_type
            )
            
            # 添加到队列
            self.passenger_queue.append(passenger)
            self.next_id += 1
            
            # 更新统计
            self._update_statistics(passenger)
        
        # 更新统计
        self.generation_stats['actual_total_passengers'] = len(self.passenger_queue)
        self.generation_stats['generation_time'] = time.time() - start_time
        
        # 记录结果
        self._log_generation_summary()
        
        return len(self.passenger_queue)
    
    def generate_nhpp_passengers(self) -> int:
        """主生成函数（向后兼容）"""
        return self.generate_nhpp_passengers_fast()
    
    def _update_statistics(self, passenger):
        """更新统计信息"""
        self.generation_stats['total_generated'] += 1
        
        # 乘客类型统计
        if passenger.passenger_type == PassengerType.EXPRESS:
            self.generation_stats['express_count'] += 1
        elif passenger.passenger_type == PassengerType.DUAL:
            self.generation_stats['dual_count'] += 1
        elif passenger.passenger_type == PassengerType.PREMIUM:
            self.generation_stats['premium_count'] += 1
        
        # OD对统计
        od_key = (passenger.origin, passenger.destination)
        self.generation_stats['od_counts'][od_key] += 1
        
        # 起终点相同的乘客统计
        if passenger.origin == passenger.destination:
            self.generation_stats['same_origin_destination_count'] += 1
            # 记录具体的区域内出行
            self.generation_stats['same_od_details'][passenger.origin] = \
                self.generation_stats['same_od_details'].get(passenger.origin, 0) + 1
    
    def _reset_statistics(self):
        """重置统计"""
        self.generation_stats = {
            'total_generated': 0,
            'express_count': 0,
            'dual_count': 0,
            'premium_count': 0,
            'same_origin_destination_count': 0,
            'od_counts': defaultdict(int),
            'expected_total_passengers': 0.0,
            'actual_total_passengers': 0,
            'generation_time': 0.0,
            'od_generation_counts': defaultdict(int),
            'total_lambda_max': self.generation_stats.get('total_lambda_max', 0),
            'same_od_details': {},
            'expected_same_od_passengers': 0.0,
            'same_od_proportion': 0.0,
            'using_nhpp_package': self.use_nhpp
        }
    
    def _log_generation_summary(self):
        """记录生成摘要"""
        total_gen = self.generation_stats['total_generated']
        expected = self.generation_stats['expected_total_passengers']
        actual = self.generation_stats['actual_total_passengers']
        gen_time = self.generation_stats['generation_time']
        total_lambda_max = self.generation_stats['total_lambda_max']
        same_od_count = self.generation_stats['same_origin_destination_count']
        
        self.logger.info("\n" + "="*60)
        self.logger.info(f"NHPP乘客生成完成 ({'使用nhpp包' if self.use_nhpp else '使用备用算法'})")
        self.logger.info("-"*60)
        self.logger.info(f"生成耗时: {gen_time:.3f}秒")
        self.logger.info(f"系统总λ_max: {total_lambda_max:.6f} 乘客/秒")
        self.logger.info(f"乘客期望数上界: {total_lambda_max * self.passenger_generation_logic_time:.0f}")
        self.logger.info(f"理论期望乘客数: {expected:.1f}")
        self.logger.info(f"实际生成乘客数: {actual}")
        
        if expected > 0:
            diff = actual - expected
            diff_percent = diff / expected * 100
            self.logger.info(f"差异: {diff:+.1f} ({diff_percent:+.2f}%)")
        
        if total_gen > 0:
            # 乘客类型分布
            express_count = self.generation_stats['express_count']
            dual_count = self.generation_stats['dual_count']
            premium_count = self.generation_stats['premium_count']
            
            self.logger.info(f"乘客类型分布:")
            self.logger.info(f"  快车专用: {express_count} ({express_count/total_gen*100:.1f}%)")
            self.logger.info(f"  双类型: {dual_count} ({dual_count/total_gen*100:.1f}%)")
            self.logger.info(f"  专车专用: {premium_count} ({premium_count/total_gen*100:.1f}%)")
            
            self.logger.info(f"起终点相同的乘客: {same_od_count} ({same_od_count/total_gen*100:.1f}%)")
            
            # 验证OD 0->0（区域237->237）
            if (0, 0) in self.generation_stats['od_generation_counts']:
                od_00_count = self.generation_stats['od_generation_counts'][(0, 0)]
                lambda_max_00 = self.lambda_max_dict.get((0, 0), 0)
                self.logger.info(f"验证OD 237->237 (索引0->0):")
                self.logger.info(f"  λ_max: {lambda_max_00:.6f} 乘客/秒")
                self.logger.info(f"  生成乘客数: {od_00_count}")
        
        self.logger.info(f"当前队列长度: {len(self.passenger_queue)}")
        self.logger.info("="*60)
    
    # 乘客队列操作方法
    def get_next_passenger(self) -> Optional[Passenger]:
        """获取下一个乘客"""
        if self.passenger_queue:
            return self.passenger_queue.popleft()
        return None
    
    def peek_next_passenger(self) -> Optional[Passenger]:
        """查看下一个乘客但不移除"""
        if self.passenger_queue:
            return self.passenger_queue[0]
        return None
    
    def get_queue_length(self) -> int:
        """获取队列长度"""
        return len(self.passenger_queue)
    
    def get_next_passenger_time(self) -> float:
        """获取下一个乘客的到达时间"""
        if self.passenger_queue:
            return self.passenger_queue[0].arrival_logic_time
        else:
            return float('inf')
    
    def print_statistics(self):
        """打印统计信息"""
        self._log_generation_summary()
    
    def reset(self):
        """重置生成器"""
        self.passenger_queue = deque()
        self.next_id = 0
        self._reset_statistics()
        self.logger.info("NHPP乘客生成器已重置")
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return self.generation_stats.copy()
    
    def get_lambda_max_for_od(self, i: int, j: int) -> float:
        """获取指定OD对的λ_max"""
        return self.lambda_max_dict.get((i, j), 0.0)
    
    def get_coefficients_for_od(self, i: int, j: int) -> Optional[np.ndarray]:
        """获取指定OD对的多项式系数"""
        return self.coefficients_dict.get((i, j)) 
# ========== 第四部分：强化学习环境 ==========

class EfficientNHPPRideHailingEnv:
    """Event-driven SMDP environment for heterogeneous ride-hailing."""
    
    def __init__(self, n_nodes: int, express_num: int, premium_num: int, 
                 travel_matrix: np.ndarray, nhpp_parameters: dict,
                 passenger_generation_time: float, use_nhpp_package: bool = False,
                 window_start_minutes: float = 1020.0,
                 legacy_passenger_generation: bool = False,
                 beta_per_second: float = DEFAULT_BETA_PER_SECOND,
                 behavioral_epsilon: float = DEFAULT_BEHAVIORAL_EPSILON,
                 pricing_config=None,
                 passenger_choice_config=None):
        """
        初始化环境（使用NHPP乘客生成器）
        
        Args:
            n_nodes: 区域数量
            express_num: 快车数量
            premium_num: 专车数量
            travel_matrix: 行程时间矩阵（包括对角线上的区域内行程时间）
            nhpp_parameters: NHPP参数字典，格式为{(i,j): (coeff, lambda_max)}
                            coeff: [a0, a1, a2, a3] 对应 λ(t) = a0 + a1·t + a2·t² + a3·t³
                            lambda_max: 最大到达率（乘客/秒）
            passenger_generation_time: 每回合的运营截止时间（秒）
            use_nhpp_package: 是否使用nhpp包（如果可用）
        """

        self.logger = logging.getLogger('environment')
        self.summary_logger = logging.getLogger('summary')

        self.n_nodes = n_nodes
        self.express_num = express_num
        self.premium_num = premium_num
        self.travel_matrix = travel_matrix
        self.nhpp_parameters = nhpp_parameters
        self.passenger_generation_time = passenger_generation_time
        self.beta_per_second = _validate_beta(beta_per_second)
        self.window_start_minutes = window_start_minutes
        self.legacy_passenger_generation = bool(legacy_passenger_generation)
        self.passenger_generation_mode = 'legacy' if self.legacy_passenger_generation else 'corrected'

        
        # 初始化网络
        self.network = Network(n_nodes, express_num, premium_num, travel_matrix,
                               horizon_seconds=passenger_generation_time,
                               window_start_minutes=window_start_minutes,
                               pricing_config=pricing_config)
        self.feature_spec = self.network.feature_spec
        self._invalidate_action_cache()
        
        # 初始化NHPP乘客生成器（替换原来的SimplePassengerGenerator）
        self.passenger_generator = EfficientNHPPPassengerGenerator(
            n_nodes=n_nodes,
            passenger_generation_logic_time=passenger_generation_time,
            nhpp_parameters=nhpp_parameters,
            use_nhpp_package=use_nhpp_package,
            legacy_passenger_generation=self.legacy_passenger_generation,
            travel_matrix=travel_matrix,
            revenue_calculator=self.network.revenue_calculator,
            behavioral_epsilon=behavioral_epsilon,
            passenger_choice_config=passenger_choice_config,
        )
        
        # 状态空间定义
        # 计算状态向量维度
        vehicle_dist_dim = self._get_vehicle_distribution_dim()
        # 注意：乘客信息S_t^1是n_nodes * n_nodes维，包括origin==destination的情况
        pre_state_dim = (n_nodes * n_nodes) + (2 * n_nodes) + vehicle_dist_dim
        
        self.pre_state_dim = pre_state_dim
        
        # 当前状态和统计
        self.current_time = 0.0
        self.current_pre_state = None
        self.current_passenger = None
        self.current_vehicle_completion = None
        self.episode_step = 0
        self.episode_reward = 0.0
        self.episode_discounted_profit = 0.0
        self.episode_revenue = 0.0
        self.episode_cost = 0.0
        self.episode_served = 0
        self.episode_rejected = 0
        self.episode_same_od_served = 0
        self.episode_same_od_rejected = 0
        self._reset_passenger_plot_stats()
        
        # 经验缓存（用于训练）
        self.current_experience = None
        
        self.logger.info(f"高效NHPP网约车环境初始化完成")
        self.logger.info(f"使用{'nhpp包' if self.passenger_generator.use_nhpp else '备用thinning算法'}")
        self.logger.info(f"NHPP参数数量: {len(nhpp_parameters)}")
        
    def _get_vehicle_distribution_dim(self) -> int:
        """计算车辆分布向量的维度"""
        n_nodes = self.n_nodes
        # 空闲车辆: n_nodes * 2 (快车+专车)
        # 占用车辆: n_nodes * n_nodes * 2 (所有OD对 × 2种车辆，包括origin==destination)
        # 调度车辆: n_nodes * n_nodes * 2 (所有OD对 × 2种车辆，包括origin==destination)
        return (n_nodes * 2) + (n_nodes * n_nodes * 2) + (n_nodes * n_nodes * 2)

    def _invalidate_action_cache(self):
        self._action_evals_cache = None
        self._action_cache_state = None
        self._action_cache_time = None
    
    def _get_next_event(self):
        """在回合截止时间前处理事件，截止时刻结束回合。"""
        horizon = self.passenger_generation_time
        next_passenger_time = self.passenger_generator.get_next_passenger_time()
        next_vehicle_time = self.network.get_earliest_arrival_time()

        if self.current_time >= horizon or min(next_passenger_time, next_vehicle_time) >= horizon:
            return horizon, 'episode_end'
        if next_passenger_time <= next_vehicle_time:
            return next_passenger_time, 'passenger_arrival'
        return next_vehicle_time, 'vehicle_arrival'

    def _reset_passenger_plot_stats(self):
        self.episode_served_by_type = {kind: 0 for kind in PassengerType}
        self.episode_rejected_by_type = {kind: 0 for kind in PassengerType}

    def _record_passenger_outcome(self, served: bool, same_od: bool,
                                  passenger_type: PassengerType):
        """每位乘客在实际服务或流失时计数，候选动作评估不计数。"""
        if served:
            self.episode_served += 1
            self.episode_same_od_served += int(same_od)
            self.episode_served_by_type[passenger_type] += 1
        else:
            self.episode_rejected += 1
            self.episode_same_od_rejected += int(same_od)
            self.episode_rejected_by_type[passenger_type] += 1
            self.network.rejected_passengers += 1

    def get_passenger_plot_statistics(self, validate: bool = False) -> Dict[str, Any]:
        """返回绘图原始计数；validate=True 用于完整回合结束后核对人数。"""
        labels = {
            PassengerType.EXPRESS: "express",
            PassengerType.PREMIUM: "premium",
            PassengerType.DUAL: "dual",
        }
        stats = {}
        for kind, label in labels.items():
            stats[f"served_{label}"] = self.episode_served_by_type[kind]
            stats[f"rejected_{label}"] = self.episode_rejected_by_type[kind]
            stats[f"generated_{label}"] = self.passenger_generator.generation_stats[f"{label}_count"]
        stats["served_by_express_vehicle"] = self.network.served_by_vehicle_type["E"]
        stats["served_by_premium_vehicle"] = self.network.served_by_vehicle_type["P"]
        # 车型口径包含由 P 车服务的 D 型乘客；另存乘客类型口径，避免混用。
        for name, count in (("premium_service_ratio", stats["served_by_premium_vehicle"]),
                            ("premium_passenger_ratio", stats["served_premium"])):
            ratio = count / self.episode_served if self.episode_served else None
            stats[name] = ratio
            stats[f"{name}_pct"] = ratio * 100.0 if ratio is not None else None
        if validate:
            if sum(self.episode_served_by_type.values()) != self.episode_served:
                raise RuntimeError("三类乘客的服务人数之和与服务总人数不一致")
            if sum(self.episode_rejected_by_type.values()) != self.episode_rejected:
                raise RuntimeError("三类乘客的流失人数之和与流失总人数不一致")
            if sum(self.network.served_by_vehicle_type.values()) != self.episode_served:
                raise RuntimeError("两种车型的服务人数之和与服务总人数不一致")
            if self.network.served_passengers != self.episode_served or self.network.rejected_passengers != self.episode_rejected:
                raise RuntimeError("网络与环境的服务或流失总人数不一致")
            for label in labels.values():
                if stats[f"served_{label}"] + stats[f"rejected_{label}"] != stats[f"generated_{label}"]:
                    raise RuntimeError(f"{label} 乘客的服务与流失人数未覆盖该回合全部到达乘客")
            if self.episode_served + self.episode_rejected != self.passenger_generator.generation_stats["actual_total_passengers"]:
                raise RuntimeError("服务与流失总人数未覆盖该回合全部到达乘客")
        return stats

    def _handle_passenger_arrival(self, passenger: Passenger) -> Tuple[PreDecisionState, bool]:
        """
        处理乘客到达事件
        
        Returns:
            (decision_state, need_decision)
        """
        origin = passenger.origin
        destination = passenger.destination
        passenger_type = passenger.passenger_type
        
        # 记录乘客信息（包括是否起终点相同）
        if origin == destination:
            self.logger.info(f"乘客{passenger.passenger_id}: 区域内出行（起终点相同）区域{origin}，类型={passenger_type.value}")
        
        # 根据乘客类型处理
        if passenger_type == PassengerType.EXPRESS:
            # 快车专用乘客
            if self.network.has_idle_vehicles_at_node(origin, "E"):
                # 有快车可用，自动分配
                travel_time_seconds = self.network.get_travel_time(origin, destination)
                success, revenue, post_state = self.network.execute_dispatching_action(
                    origin, destination, "E", 
                    travel_time_seconds,
                    self.current_time, capture_post_state=False
                )
                if success:
                    is_same = "（起终点相同）" if origin == destination else ""
                    self.logger.info(f"乘客{passenger.passenger_id}: 快车专用乘客{is_same}，自动分配快车，行程时间{travel_time_seconds:.1f}s，收益¥{revenue:.2f}")
                    self.episode_revenue += revenue
                    self._record_profit(revenue)
                    self._record_passenger_outcome(True, origin == destination, passenger_type)
                else:
                    self._record_passenger_outcome(False, origin == destination, passenger_type)
                return None, False
            else:
                # 无快车可用，乘客流失
                is_same = "（起终点相同）" if origin == destination else ""
                self.logger.info(f"乘客{passenger.passenger_id}: 快车专用乘客{is_same}，无快车可用，乘客流失")
                self._record_passenger_outcome(False, origin == destination, passenger_type)
                return None, False
                
        elif passenger_type == PassengerType.PREMIUM:
            # 专车专用乘客
            if self.network.has_idle_vehicles_at_node(origin, "P"):
                # 有专车可用，自动分配
                travel_time_seconds = self.network.get_travel_time(origin, destination)
                success, revenue, post_state = self.network.execute_dispatching_action(
                    origin, destination, "P", 
                    travel_time_seconds,
                    self.current_time, capture_post_state=False
                )
                if success:
                    is_same = "（起终点相同）" if origin == destination else ""
                    self.logger.info(f"乘客{passenger.passenger_id}: 专车专用乘客{is_same}，自动分配专车，行程时间{travel_time_seconds:.1f}s，收益¥{revenue:.2f}")
                    self.episode_revenue += revenue
                    self._record_profit(revenue)
                    self._record_passenger_outcome(True, origin == destination, passenger_type)
                else:
                    self._record_passenger_outcome(False, origin == destination, passenger_type)
                return None, False
            else:
                # 无专车可用，乘客流失
                is_same = "（起终点相同）" if origin == destination else ""
                self.logger.info(f"乘客{passenger.passenger_id}: 专车专用乘客{is_same}，无专车可用，乘客流失")
                self._record_passenger_outcome(False, origin == destination, passenger_type)
                return None, False
                
        else:  # PassengerType.DUAL
            # 双类型乘客
            has_express = self.network.has_idle_vehicles_at_node(origin, "E")
            has_premium = self.network.has_idle_vehicles_at_node(origin, "P")
            
            if has_express and has_premium:
                # 两种车都有，需要决策
                is_same = "（起终点相同）" if origin == destination else ""
                self.logger.info(f"乘客{passenger.passenger_id}: 双类型乘客{is_same}，两种车都可用，需要决策")
                self.current_passenger = passenger
                decision_state = PreDecisionState(
                    state_type=DecisionType.DISPATCHING,
                    passenger_info=(origin, destination),
                    passenger_travel_time_seconds=self.network.get_travel_time(origin, destination),
                )
                return decision_state, True
            elif has_express:
                # 只有快车可用，自动分配快车
                travel_time_seconds = self.network.get_travel_time(origin, destination)
                success, revenue, post_state = self.network.execute_dispatching_action(
                    origin, destination, "E", 
                    travel_time_seconds,
                    self.current_time, capture_post_state=False
                )
                if success:
                    is_same = "（起终点相同）" if origin == destination else ""
                    self.logger.info(f"乘客{passenger.passenger_id}: 双类型乘客{is_same}，只有快车可用，自动分配快车，行程时间{travel_time_seconds:.1f}s，收益¥{revenue:.2f}")
                    self.episode_revenue += revenue
                    self._record_profit(revenue)
                    self._record_passenger_outcome(True, origin == destination, passenger_type)
                else:
                    self._record_passenger_outcome(False, origin == destination, passenger_type)
                return None, False
            elif has_premium:
                # 只有专车可用，自动分配专车
                travel_time_seconds = self.network.get_travel_time(origin, destination)
                success, revenue, post_state = self.network.execute_dispatching_action(
                    origin, destination, "P", 
                    travel_time_seconds,
                    self.current_time, capture_post_state=False
                )
                if success:
                    is_same = "（起终点相同）" if origin == destination else ""
                    self.logger.info(f"乘客{passenger.passenger_id}: 双类型乘客{is_same}，只有专车可用，自动分配专车，行程时间{travel_time_seconds:.1f}s，收益¥{revenue:.2f}")
                    self.episode_revenue += revenue
                    self._record_profit(revenue)
                    self._record_passenger_outcome(True, origin == destination, passenger_type)
                else:
                    self._record_passenger_outcome(False, origin == destination, passenger_type)
                return None, False
            else:
                # 两种车都无，乘客流失
                is_same = "（起终点相同）" if origin == destination else ""
                self.logger.info(f"乘客{passenger.passenger_id}: 双类型乘客{is_same}，两种车都无，乘客流失")
                self._record_passenger_outcome(False, origin == destination, passenger_type)
                return None, False
    
    def _handle_vehicle_arrival(self, car: CarOnTheWay) -> Tuple[PreDecisionState, bool]:
        """
        处理车辆到达事件
        
        注意：不再对起终点相同的行程做特殊处理
        """
        origin = car.origin
        destination = car.destination
        vehicle_type = car.vehicle_type
        car_state = car.car_state
        
        # 记录是否起终点相同
        is_same = "（起终点相同）" if origin == destination else ""
        self.logger.info(f"车辆到达{is_same}: {vehicle_type}车从{origin}到{destination}, 状态={car_state.value}")
        
        # 根据车辆状态处理
        if car_state == CarState.RELOCATING:
            # 重新调度车辆到达，变为空闲
            if vehicle_type == "E":
                success = self.network.update_express_from_relocation_to_idle(origin, destination)
            else:
                success = self.network.update_premium_from_relocation_to_idle(origin, destination)
            
            if success:
                self.logger.info(f"  → {vehicle_type}车完成重新调度，变为空闲在区域{destination}")
                # 重新调度车辆到达后不触发重新平衡决策（no back-to-back relocation规则）
                return None, False
                
        elif car_state == CarState.OCCUPIED:
            # 载客车辆到达，完成行程 - TRIGGERS RELOCATION DECISION
            if vehicle_type == "E":
                success = self.network.update_express_from_occupied_to_idle(origin, destination)
            else:
                success = self.network.update_premium_from_occupied_to_idle(origin, destination)
            
            if success:
                is_same = "（起终点相同）" if origin == destination else ""
                self.logger.info(f"  → {vehicle_type}车完成乘客行程{is_same}，变为空闲在区域{destination}（触发重新平衡决策）")
                
                # 只有载客车辆完成行程时才触发重新平衡决策
                self.current_vehicle_completion = (destination, vehicle_type)
                decision_state = PreDecisionState(
                    state_type=DecisionType.REBALANCING,
                    vehicle_completion_info=(destination, vehicle_type)
                )
                return decision_state, True
        
        return None, False
    
    def _record_profit(self, amount: float):
        """在利润确认时点同时累计原始利润和折现到回合起点的利润。"""
        self.episode_reward += amount
        self.episode_discounted_profit += time_discount(self.beta_per_second, self.current_time) * amount

    def _transition_info(self, start_time: float, raw_reward_before: float) -> dict:
        info = self._get_info()
        elapsed = self.current_time - start_time
        info.update(elapsed_seconds=elapsed,
                    transition_discount=time_discount(self.beta_per_second, elapsed),
                    transition_reward_undiscounted=self.episode_reward - raw_reward_before)
        return info

    def step(self, action: Any, action_info: Optional[Dict] = None) -> Tuple[np.ndarray, float, bool, dict]:
        """返回 R_inst + U_beta，二者均以本次决策时刻计价；info 同时提供原始利润。"""
        if self.current_pre_state is None:
            raise ValueError("没有待处理的决策状态")
        self.current_experience = None
        if not isinstance(action, (int, np.integer)) or action not in self.get_valid_actions():
            raise ValueError(f"当前决策不支持动作 {action!r}")

        # 即使调用方省略 action_info，也只能执行本次决策缓存中的样本。
        selected_eval = next(ae for ae in self.evaluate_actions() if ae.action == action)
        supplied_duration = (action_info or {}).get('travel_time_seconds')
        if supplied_duration is not None and not math.isclose(
                float(supplied_duration), selected_eval.travel_time_seconds, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("执行用时与当前候选缓存不一致；请使用本次 evaluate_actions() 的结果")
        
        # 执行动作
        reward = 0.0
        post_state = None
        
        if self.current_pre_state.state_type == DecisionType.DISPATCHING:
            # 派单决策
            origin, destination = self.current_pre_state.passenger_info
            # 实际需决策的派单均为 D 型；兼容直接构建决策状态的调用方。
            passenger_type = (self.current_passenger.passenger_type
                              if self.current_passenger is not None else PassengerType.DUAL)
            
            # 记录是否区域内出行
            is_same = origin == destination
            
            # 从action解析车辆类型
            if action == 0:  # 派快车
                vehicle_type = "E"
            else:  # 派专车
                vehicle_type = "P"
            
            # 检查动作有效性
            if not self.network.has_idle_vehicles_at_node(origin, vehicle_type):
                # 动作无效：没有对应类型的车辆
                same_str = "（区域内出行）" if is_same else ""
                self.logger.warning(f"动作无效！区域{origin}没有{vehicle_type}车可用{same_str}")
                reward = 0.0
                self._record_passenger_outcome(False, origin == destination, passenger_type)
            else:
                travel_time_seconds = selected_eval.travel_time_seconds
                
                # 执行动作
                success, revenue, post_state = self.network.execute_dispatching_action(
                    origin, destination, vehicle_type,
                    travel_time_seconds,
                    self.current_time
                )
                
                if success:
                    reward = revenue
                    self.episode_revenue += revenue
                    self._record_passenger_outcome(True, origin == destination, passenger_type)
                    same_str = "（区域内出行）" if is_same else ""
                    self.logger.info(f"执行派单决策{same_str}: 派{vehicle_type}车服务乘客，行程时间{travel_time_seconds:.1f}s，收益¥{revenue:.2f}")
                else:
                    # 如果执行失败，乘客流失
                    reward = 0.0
                    self._record_passenger_outcome(False, origin == destination, passenger_type)
                    same_str = "（区域内出行）" if is_same else ""
                    self.logger.info(f"执行派单决策失败{same_str}: 无{vehicle_type}车可用，乘客流失")
        
        else:  # REBALANCING
            # 重新平衡决策
            zone, vehicle_type = self.current_pre_state.vehicle_completion_info
            destination = action  # 动作就是目标区域
            
            # 记录是否留在原地
            is_same = zone == destination
            
            # 检查动作有效性
            if not self.network.has_idle_vehicles_at_node(zone, vehicle_type):
                # 动作无效：没有对应类型的车辆
                same_str = "（留在原地）" if is_same else ""
                self.logger.warning(f"动作无效！区域{zone}没有{vehicle_type}车可用{same_str}")
                reward = 0.0
            else:
                # 执行动作
                travel_time_seconds = selected_eval.travel_time_seconds
                
                # 执行动作
                success, cost, post_state = self.network.execute_rebalancing_action(
                    zone, destination, vehicle_type,
                    travel_time_seconds,
                    self.current_time
                )
                
                if success:
                    reward = cost  # 注意：成本是负值
                    self.episode_cost += cost
                    if is_same:
                        self.logger.info(f"执行重新平衡决策: {vehicle_type}车保持在区域{zone}，无成本")
                    else:
                        self.logger.info(f"执行重新平衡决策: {vehicle_type}车从区域{zone}重新调度到区域{destination}，行程时间{travel_time_seconds:.1f}s，成本¥{cost:.2f}")
                else:
                    reward = 0.0
                    self.logger.info(f"执行重新平衡决策失败")
        
        # 更新总奖励
        self._record_profit(reward)
        self.episode_step += 1
        
        # 重置当前状态
        self._invalidate_action_cache()
        self.current_pre_state = None
        self.current_passenger = None
        self.current_vehicle_completion = None
        
        observation, transition_reward, done, info = self._advance_to_next_event()
        if post_state is not None:
            self.current_experience = Experience(
                post_state=post_state,
                elapsed_seconds=info['elapsed_seconds'],
                transition_reward=transition_reward,
                done=done,
            )
        info['current_experience'] = self.current_experience
        info['immediate_reward'] = reward
        info['transition_reward'] = transition_reward
        info['step_profit_undiscounted'] = reward + info['transition_reward_undiscounted']
        return observation, reward + transition_reward, done, info
    
    def _advance_to_next_event(self) -> Tuple[np.ndarray, float, bool, dict]:
        """
        推进到下一次受控决策或回合结束，逐笔折现期间自动派单利润到起点。
        初始 reset 的自动派单也计入 episode_discounted_profit。
        
        Returns:
            (observation, reward, done, info)
        """
        self._invalidate_action_cache()
        reward_before = self.episode_reward
        start_time = self.current_time
        transition_reward = 0.0
        while True:
            # 获取下一个事件
            next_event_time, event_type = self._get_next_event()
            
            # 更新时间
            time_elapsed = next_event_time - self.current_time
            self.current_time = next_event_time
            
            # 处理事件
            if event_type == 'episode_end':
                # 截止时保留车队快照，下一回合 reset() 一并重置车队和事件队列。
                self.current_pre_state = None
                self.current_passenger = None
                self.current_vehicle_completion = None
                self.current_experience = None
                done = True
                observation = self._get_observation(None)
                info = self._transition_info(start_time, reward_before)
                
                # 统计起终点相同的乘客服务情况
                total_same_od = self.passenger_generator.generation_stats.get('same_origin_destination_count', 0)
                self.logger.info(f"Episode结束: 当前时间={self.current_time:.2f}s, 已服务乘客={self.episode_served}")
                if total_same_od > 0:
                    self.logger.info(f"  其中起终点相同的乘客: 生成{total_same_od}个，服务{self.episode_same_od_served}个，流失{self.episode_same_od_rejected}个")
                
                # 将摘要信息输出到控制台
                self.summary_logger.debug(f"Episode结束: 服务={self.episode_served}, 流失={self.episode_rejected}, "
                                        f"收入={self.episode_revenue:.1f}, 成本={self.episode_cost:.1f}, "
                                        f"利润={self.episode_revenue + self.episode_cost:.1f}")
                return observation, transition_reward, done, info
                    
            elif event_type == 'passenger_arrival':
                # 乘客到达
                passenger = self.passenger_generator.get_next_passenger()
                event_profit_before = self.episode_reward
                decision_state, need_decision = self._handle_passenger_arrival(passenger)
                transition_reward += time_discount(self.beta_per_second, self.current_time - start_time) * (
                    self.episode_reward - event_profit_before)
                
                if need_decision:
                    # 需要决策
                    done = False
                    self.current_pre_state = decision_state
                    observation = self._get_observation(decision_state)
                    info = self._transition_info(start_time, reward_before)
                    return observation, transition_reward, done, info
                # 否则继续处理下一个事件
                
            elif event_type == 'vehicle_arrival':
                # 车辆到达
                car = self.network.pop_arrival_queue()
                event_profit_before = self.episode_reward
                decision_state, need_decision = self._handle_vehicle_arrival(car)
                transition_reward += time_discount(self.beta_per_second, self.current_time - start_time) * (
                    self.episode_reward - event_profit_before)
                
                if need_decision:
                    # 需要决策
                    done = False
                    self.current_pre_state = decision_state
                    observation = self._get_observation(decision_state)
                    info = self._transition_info(start_time, reward_before)
                    return observation, transition_reward, done, info
                # 否则继续处理下一个事件
            else:
                # 不应该到达这里，但为了安全起见
                self.logger.warning(f"未知的事件类型 '{event_type}'，结束episode")
                done = True
                observation = self._get_observation(None)
                info = self._transition_info(start_time, reward_before)
                return observation, transition_reward, done, info
        
    def _get_observation(self, decision_state: Optional[PreDecisionState]) -> np.ndarray:
        """获取观察（决策前状态向量）"""
        if decision_state is None:
            # 如果没有决策状态，返回零向量
            return np.zeros((self.pre_state_dim,), dtype=np.float32)
        else:
            return decision_state.get_state_vector(self.network)
    
    def _get_info(self) -> dict:
        """获取环境信息"""
        # 获取起终点相同乘客的统计
        total_same_od = self.passenger_generator.generation_stats.get('same_origin_destination_count', 0)
        same_od_stats = {
            'same_od_generated': total_same_od,
            'same_od_served': self.episode_same_od_served,
            'same_od_rejected': self.episode_same_od_rejected,
        }
        
        # 获取NHPP生成器的统计
        nhpp_stats = self.passenger_generator.generation_stats
        
        return {
            'current_time': self.current_time,
            'episode_step': self.episode_step,
            'episode_reward': self.episode_reward,
            'episode_discounted_profit': self.episode_discounted_profit,
            'beta_per_second': self.beta_per_second,
            'episode_revenue': self.episode_revenue,
            'episode_cost': self.episode_cost,
            'episode_served': self.episode_served,
            'episode_rejected': self.episode_rejected,
            'vehicle_stats': self.network.get_network_statistics(),
            'current_experience': self.current_experience,
            'same_od_stats': same_od_stats,
            'nhpp_stats': nhpp_stats,
            'total_lambda_max': nhpp_stats.get('total_lambda_max', 0),
            'expected_passengers': nhpp_stats.get('expected_total_passengers', 0)
        }
    
    def reset(self) -> np.ndarray:
        """
        重置环境
        
        Returns:
            observation: 初始观察
        """
        # 重置网络
        self._invalidate_action_cache()
        self.network.reset()
        
        # 重置NHPP乘客生成器（生成新的NHPP乘客）
        self.passenger_generator.reset()
        self.passenger_generator.utility_choice.revenue_calculator = self.network.revenue_calculator
        self.passenger_generator.generate_nhpp_passengers_fast()
        
        # 重置状态变量
        self.current_time = 0.0
        self.current_pre_state = None
        self.current_passenger = None
        self.current_vehicle_completion = None
        self.episode_step = 0
        self.episode_reward = 0.0
        self.episode_discounted_profit = 0.0
        self.episode_revenue = 0.0
        self.episode_cost = 0.0
        self.episode_served = 0
        self.episode_rejected = 0
        self.episode_same_od_served = 0
        self.episode_same_od_rejected = 0
        self._reset_passenger_plot_stats()
        self.current_experience = None
        
        # 将重置信息记录到日志
        self.logger.info("\n" + "="*60)
        self.logger.info("NHPP网约车环境已重置")
        self.logger.info(f"使用{'nhpp包' if self.passenger_generator.use_nhpp else '备用thinning算法'}")
        
        # 记录NHPP统计
        stats = self.passenger_generator.generation_stats
        self.logger.info(f"NHPP参数: {len(self.nhpp_parameters)}个OD对")
        self.logger.info(f"总λ_max: {stats.get('total_lambda_max', 0):.6f} 乘客/秒")
        self.logger.info(f"期望乘客数: {stats.get('expected_total_passengers', 0):.1f}")
        self.logger.info(f"实际生成乘客数: {stats.get('actual_total_passengers', 0)}")
        self.logger.info("="*60)
        
        # 推进到第一个事件
        observation, _, _, _ = self._advance_to_next_event()
        return observation
    
    def render(self, mode='human'):
        """渲染环境状态 - 记录到日志而不输出到控制台"""
        if mode == 'human':
            self.logger.info(f"\n当前时间: {self.current_time:.2f}s")
            self.logger.info(f"仿真进度: {self.current_time/self.passenger_generation_time*100:.1f}%")
            self.logger.info(f"步数: {self.episode_step}")
            self.logger.info(f"累计奖励: {self.episode_reward:.2f}")
            self.logger.info(f"累计收入: {self.episode_revenue:.2f}")
            self.logger.info(f"累计成本: {self.episode_cost:.2f}")
            self.logger.info(f"服务乘客: {self.episode_served}, 流失乘客: {self.episode_rejected}")
            
            # 显示NHPP乘客生成统计
            stats = self.passenger_generator.generation_stats
            remaining_passengers = self.passenger_generator.get_queue_length()
            total_generated = stats.get('actual_total_passengers', 0)
            if total_generated > 0:
                self.logger.info(f"NHPP生成: {total_generated}乘客, 剩余: {remaining_passengers}")
                self.logger.info(f"系统λ_max: {stats.get('total_lambda_max', 0):.6f}乘客/秒")
            
            if self.current_pre_state is not None:
                self.logger.info(f"当前决策状态: {self.current_pre_state}")
            
            # 调用network的print_vehicle_statistics方法，它现在会记录到日志
            self.network.print_vehicle_statistics()
            
            if self.current_experience is not None:
                self.logger.info(f"上一个经验: {self.current_experience}")
    
    def close(self):
        """关闭环境"""
        pass
    
    def get_valid_actions(self) -> List:
        """获取当前有效的动作列表"""
        if self.current_pre_state is None:
            return []
        
        if self.current_pre_state.state_type == DecisionType.DISPATCHING:
            # 派单决策：0=快车，1=专车
            return [0, 1]
        else:  # REBALANCING
            # 重新平衡决策：可以选择任何区域（包括当前区域）
            return list(range(self.n_nodes))
    
    def evaluate_actions(self) -> List[ActionEvaluation]:
        """
        评估所有可能的动作（供智能体调用）
        
        Returns:
            所有可能动作的评估结果列表
        """
        if self.current_pre_state is None:
            return []

        if (self._action_evals_cache is not None
                and self._action_cache_state is self.current_pre_state
                and self._action_cache_time == self.current_time):
            return list(self._action_evals_cache)
        
        action_evals = []
        vehicle_records = self.network.in_transit_vehicle_records(self.current_time)
        # Counts are integer fleet counts. Within float32's exact integer range,
        # copying one baseline and applying the same two count changes is exact.
        base_vehicle_vector = (self.network.get_vehicle_distribution_vector()
                               if self.network.total_cars < 2**24 else None)
        
        if self.current_pre_state.state_type == DecisionType.DISPATCHING:
            # 派单决策：评估派快车和派专车
            origin, destination = self.current_pre_state.passenger_info
            travel_time_seconds = self.current_pre_state.passenger_travel_time_seconds
            if travel_time_seconds is None:
                # 兼容调用方直接构造的派单状态，并保留首次抽样结果。
                travel_time_seconds = self.network.get_travel_time(origin, destination)
                self.current_pre_state.passenger_travel_time_seconds = travel_time_seconds
            
            # 评估派快车
            if self.network.has_idle_vehicles_at_node(origin, "E"):
                action_eval = self.network.evaluate_dispatching_action(
                    origin, destination, "E", travel_time_seconds,
                    current_time=self.current_time, vehicle_records=vehicle_records,
                    base_vehicle_vector=base_vehicle_vector,
                )
                action_evals.append(action_eval)
            
            # 评估派专车
            if self.network.has_idle_vehicles_at_node(origin, "P"):
                action_eval = self.network.evaluate_dispatching_action(
                    origin, destination, "P", travel_time_seconds,
                    current_time=self.current_time, vehicle_records=vehicle_records,
                    base_vehicle_vector=base_vehicle_vector,
                )
                action_evals.append(action_eval)
        
        else:  # REBALANCING
            # 重新平衡决策：评估所有目标区域（包括当前区域）
            zone, vehicle_type = self.current_pre_state.vehicle_completion_info
            
            if self.network.has_idle_vehicles_at_node(zone, vehicle_type):
                # 评估所有可能的区域（包括zone自身）
                for destination in range(self.n_nodes):
                    action_eval = self.network.evaluate_rebalancing_action(
                        zone, destination, vehicle_type, current_time=self.current_time,
                        vehicle_records=vehicle_records, base_vehicle_vector=base_vehicle_vector)
                    action_evals.append(action_eval)
        
        self._action_evals_cache = tuple(action_evals)
        self._action_cache_state = self.current_pre_state
        self._action_cache_time = self.current_time
        return list(self._action_evals_cache)
    
    def get_current_pre_state(self) -> Optional[PreDecisionState]:
        """获取当前的决策前状态"""
        return self.current_pre_state
    
    def get_experience(self) -> Optional[Experience]:
        """获取当前的经验（如果有的话）"""
        return self.current_experience

# 为了向后兼容，保留原类名（可选）
DualServiceRideHailingEnv = EfficientNHPPRideHailingEnv
# ========== 第五部分：智能体与神经网络 ==========

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque, namedtuple
import random
import numpy as np

# ========== 1. 神经网络定义 ==========

@dataclass
class PostStateBatch:
    """无补齐的批次：所有车辆行连接起来，group_indices标明所属样本和目的地。"""
    vehicle_counts: torch.Tensor
    clocks: torch.Tensor
    vehicles: torch.Tensor
    group_indices: torch.Tensor
    n_nodes: int
    vehicle_mask: Optional[torch.Tensor] = None  # Static GPU workspace only; inactive slots contribute zero.

    @classmethod
    def from_states(cls, states: List[PostDecisionState], device="cpu"):
        if not states or any(not isinstance(state, PostDecisionState) for state in states):
            raise ValueError("网络需要非空的逐车PostDecisionState列表，不能混用旧版扁平向量")
        n_nodes = len(states[0].in_transit_by_destination)
        if any(len(state.in_transit_by_destination) != n_nodes for state in states):
            raise ValueError("同一批次的区域数必须一致")
        group_sizes = np.array([[len(group) for group in state.in_transit_by_destination]
                                for state in states], dtype=np.int64)
        vehicle_rows = np.concatenate([state._vehicle_rows for state in states], axis=0)
        horizons = np.array([state.horizon_seconds for state in states], dtype=np.float32)
        if np.all(horizons == horizons[0]):
            vehicle_rows[:, 2] /= horizons[0]
        else:
            vehicle_rows[:, 2] /= np.repeat(horizons, group_sizes.sum(axis=1))
        group_indices = np.repeat(np.arange(len(states) * n_nodes, dtype=np.int64), group_sizes.ravel())
        return cls(
            torch.as_tensor(np.stack([s.vehicle_distribution_vector for s in states]), device=device),
            torch.as_tensor(np.stack([s.clock_features for s in states]), device=device),
            torch.as_tensor(vehicle_rows, device=device),
            torch.as_tensor(group_indices, dtype=torch.long, device=device), n_nodes)


class PostDecisionValueNetwork(nn.Module):
    """逐车共享MLP -> 目的地区域内求和 -> 与数量及倒计时拼接 -> 后状态价值。"""
    def __init__(self, input_dim: int, hidden_dims: Tuple[int, ...] = (256, 256, 256, 128),
                 *, vehicle_count_dim: int, n_nodes: int, vehicle_embedding_dim: int = 16):
        super(PostDecisionValueNetwork, self).__init__()
        self.input_dim = input_dim
        self.vehicle_count_dim = vehicle_count_dim
        self.n_nodes = n_nodes
        self.vehicle_embedding_dim = vehicle_embedding_dim
        if input_dim != vehicle_count_dim + 1 + n_nodes*vehicle_embedding_dim:
            raise ValueError("逐车编码后的价值网络维度不匹配")
        self.input_norm = nn.LayerNorm(vehicle_count_dim)
        self.vehicle_encoder = nn.Sequential(nn.Linear(3, 32), nn.ReLU(),
                                             nn.Linear(32, vehicle_embedding_dim), nn.ReLU())
        self.layers = nn.ModuleList([nn.Linear(input_dim, hidden_dims[0])])
        for i in range(1, len(hidden_dims)):
            self.layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        self.activation = nn.ReLU()
        self._initialize_weights()

    def _initialize_weights(self):
        for layer in list(self.layers) + list(self.vehicle_encoder):
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                nn.init.constant_(layer.bias, 0.0)
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.constant_(self.output_layer.bias, 0.0)

    def encode_vehicles(self, batch: PostStateBatch) -> torch.Tensor:
        if batch.n_nodes != self.n_nodes:
            raise ValueError("批次区域数与网络不符")
        batch_size = batch.vehicle_counts.shape[0]
        pooled = batch.vehicle_counts.new_zeros((batch_size*self.n_nodes, self.vehicle_embedding_dim))
        if batch.vehicles.shape[0]:
            encoded = self.vehicle_encoder(batch.vehicles)
            if batch.vehicle_mask is not None:
                encoded = encoded * batch.vehicle_mask.unsqueeze(1)
            pooled.index_add_(0, batch.group_indices, encoded)
        return pooled.reshape(batch_size, self.n_nodes*self.vehicle_embedding_dim)

    def forward(self, batch: PostStateBatch) -> torch.Tensor:
        if not isinstance(batch, PostStateBatch):
            raise ValueError("逐车网络需要PostStateBatch，旧版379维等扁平输入不兼容")
        if batch.vehicle_counts.shape[1] != self.vehicle_count_dim:
            raise ValueError("车辆数量块维度与网络不符")
        x = torch.cat((self.input_norm(batch.vehicle_counts), batch.clocks,
                       self.encode_vehicles(batch)), dim=-1)
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.output_layer(x)

# ========== 2. 经验回放缓冲区 ==========

class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, capacity: int, prepare_raw: bool = False):
        self.buffer = deque(maxlen=capacity)
        self.prepare_raw = prepare_raw
        self._prepared = {}
        self.generation = 0
        self.last_added = self.last_evicted = None

    def prepared_for(self, experience):
        runtime = _vehicle_runtime()
        key = id(experience)
        prepared = self._prepared.get(key)
        if prepared is None or prepared.signature != runtime.signature(experience):
            prepared = runtime.prepare_experience(experience)
            self._prepared[key] = prepared
        return prepared
    
    def add(self, experience: Experience):
        """回放保存逐车原始快照；学习时按当前网络重新编码，不缓存旧的神经特征。"""
        next_evals = None
        if experience.next_action_evals is not None:
            next_evals = [(float(reward), state._copy_validated())
                          for reward, state in experience.next_action_evals]
        owned = Experience(post_state=experience.post_state._copy_validated(),
                           elapsed_seconds=experience.elapsed_seconds,
                           transition_reward=float(experience.transition_reward),
                           next_action_evals=next_evals, done=bool(experience.done))
        prepared = _vehicle_runtime().prepare_experience(owned) if self.prepare_raw else None
        evicted = self.buffer[0] if len(self.buffer) == self.buffer.maxlen else None
        self.buffer.append(owned)
        if evicted is not None:
            self._prepared.pop(id(evicted), None)
        if prepared is not None:
            self._prepared[id(owned)] = prepared
        self.last_added, self.last_evicted = owned, evicted
    
    def sample(self, batch_size: int) -> List[Experience]:
        if len(self.buffer) < batch_size:
            return []
        return random.sample(self.buffer, batch_size)
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def clear(self):
        self.buffer.clear()
        self._prepared.clear()
        self.last_added = self.last_evicted = None
        self.generation += 1

# ========== 3. 神经网络ADP智能体 ==========

class _PinnedTensorPack:
    """One aligned pinned byte buffer and one device copy for mixed-dtype inputs."""
    def __init__(self, fields, device):
        offsets = []
        offset = 0
        for name, shape, dtype in fields:
            width = torch.empty((), dtype=dtype).element_size()
            offset = (offset + width - 1) // width * width
            size = math.prod(shape) * width
            offsets.append((name, shape, dtype, offset, size))
            offset += size
        self.host = torch.empty(offset, dtype=torch.uint8, pin_memory=True)
        self.device = torch.empty(offset, dtype=torch.uint8, device=device)
        self.arrays, self.tensors = {}, {}
        for name, shape, dtype, start, size in offsets:
            self.arrays[name] = self.host[start:start+size].view(dtype).reshape(shape).numpy()
            self.tensors[name] = self.device[start:start+size].view(dtype).reshape(shape)

    def copy(self):
        self.device.copy_(self.host, non_blocking=True)


class _CUDAVehicleADP:
    """GPU execution for the existing target-network-max ADP with ragged vehicle sets.

    Spare workspace rows are masked out of the sum and gradients; no real vehicle
    is truncated or binned. Empty current sets skip the encoder so Adam continues
    to distinguish absent encoder gradients from zero gradients.
    """
    def __init__(self, agent):
        self.agent = agent
        self.device = torch.device(agent.device)
        self.use_graph = agent.cuda_graphs
        self.graph = None
        self.capture_attempted = False
        self.capture_count = 0
        self.fallback_reason = None
        self.key = None
        self.inference_cache = {}
        self.inference_capture_count = 0

    @staticmethod
    def _capacity(rows):
        return 0 if rows == 0 else 1 << (rows - 1).bit_length()

    def _fields(self, prefix, size, rows):
        d = self.agent.env.feature_spec.vehicle_count_dim
        return [(prefix+'counts', (size, d), torch.float32),
                (prefix+'clocks', (size, 1), torch.float32),
                (prefix+'vehicles', (rows, 3), torch.float32),
                (prefix+'groups', (rows,), torch.int64),
                (prefix+'mask', (rows,), torch.float32)]

    def _batch(self, pack, prefix, empty=False):
        t = pack.tensors
        rows = 0 if empty else t[prefix+'vehicles'].shape[0]
        return PostStateBatch(t[prefix+'counts'], t[prefix+'clocks'],
            t[prefix+'vehicles'][:rows], t[prefix+'groups'][:rows],
            self.agent.env.n_nodes, t[prefix+'mask'][:rows])

    def _pack_states(self, pack, prefix, states, slots):
        a = pack.arrays
        a[prefix+'counts'].fill(0)
        a[prefix+'clocks'].fill(0)
        a[prefix+'mask'].fill(0)
        a[prefix+'vehicles'].fill(0)
        capacity = len(a[prefix+'groups'])
        groups = len(a[prefix+'counts']) * self.agent.env.n_nodes
        # Spread inactive zero additions instead of contending on one pooling index.
        a[prefix+'groups'][:] = np.arange(capacity, dtype=np.int64) % groups
        if not states:
            return
        batch = PostStateBatch.from_states(states, 'cpu')
        a[prefix+'counts'][slots] = batch.vehicle_counts.numpy()
        a[prefix+'clocks'][slots] = batch.clocks.numpy()
        rows = len(batch.vehicles)
        a[prefix+'vehicles'][:rows] = batch.vehicles.numpy()
        indices = batch.group_indices.numpy()
        n = self.agent.env.n_nodes
        a[prefix+'groups'][:rows] = slots[indices // n] * n + indices % n
        a[prefix+'mask'][:rows] = 1

    def _allocate(self, key):
        actions, current_rows, next_rows, empty, has_next = key
        b = self.agent.batch_size
        fields = self._fields('s_', b, current_rows) + self._fields('n_', b*actions, next_rows)
        fields += [('rewards', (b, actions), torch.float32),
                   ('transitions', (b,), torch.float32), ('counts', (b,), torch.float32),
                   ('discounts', (b,), torch.float32)]
        self.pack = _PinnedTensorPack(fields, self.device)
        self.current_batch = self._batch(self.pack, 's_', empty)
        self.next_batch = self._batch(self.pack, 'n_')
        self.columns = torch.arange(actions, device=self.device).unsqueeze(0)
        self.key = key
        self.graph = None
        self.capture_attempted = False

    def _step(self):
        agent = self.agent
        t = self.pack.tensors
        with torch.no_grad():
            if self.key[-1]:
                values = agent.target_network(self.next_batch).view(agent.batch_size, self.key[0])
                q = (values + t['rewards']).masked_fill(self.columns >= t['counts'].unsqueeze(1), -torch.inf)
                continuation = q.max(dim=1).values
                targets = torch.where(t['counts'] > 0,
                    t['transitions'] + t['discounts'] * continuation, t['transitions'])
            else:
                targets = t['transitions']
            self.targets = targets.unsqueeze(1)
        predicted = agent.value_network(self.current_batch)
        loss = F.smooth_l1_loss(predicted, self.targets, beta=agent.smooth_l1_beta)
        agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.value_network.parameters(), max_norm=agent.grad_clip_norm)
        agent.optimizer.step()
        self.loss = loss.detach()  # Retain the graph output storage without retaining autograd nodes.

    def _capture(self):
        # Warm-up and capture execute optimizer steps. Restore both parameters and Adam
        # moments/step tensors before the first real replay, including on failed capture.
        agent = self.agent
        parameters = list(agent.value_network.parameters())
        saved_parameters = [p.detach().clone() for p in parameters]
        saved_state = {p: {k: v.clone() if torch.is_tensor(v) else v
                           for k, v in agent.optimizer.state.get(p, {}).items()}
                       for p in parameters}
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        self.capture_attempted = True
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._step()
            self.graph = graph
            self.capture_count += 1
        except RuntimeError as error:
            self.graph = None
            self.use_graph = False
            self.fallback_reason = str(error)
            agent.logger.warning(f"CUDA Graph 不可用，使用 CUDA eager 更新: {error}")
        finally:
            torch.cuda.current_stream(self.device).wait_stream(stream)
            with torch.no_grad():
                for parameter, saved in zip(parameters, saved_parameters):
                    parameter.copy_(saved)
                    for key, value in agent.optimizer.state.get(parameter, {}).items():
                        if torch.is_tensor(value):
                            if key in saved_state[parameter]:
                                value.copy_(saved_state[parameter][key])
                            else:
                                value.zero_()


    def run(self, batch):
        required = max((len(exp.next_action_evals) for exp in batch
                        if not exp.done and exp.next_action_evals), default=0)
        actions = max(2, self.agent.env.n_nodes, required, self.key[0] if self.key else 0)
        next_states, slots = [], []
        for row, exp in enumerate(batch):
            if not exp.done and exp.next_action_evals:
                next_states.extend(state for _, state in exp.next_action_evals)
                slots.extend(range(row*actions, row*actions + len(exp.next_action_evals)))
        current_states = [exp.post_state for exp in batch]
        current_rows = sum(s.n_in_transit for s in current_states)
        next_rows = sum(s.n_in_transit for s in next_states)
        key = (actions, max(self._capacity(current_rows), self.key[1] if self.key else 0),
               max(self._capacity(next_rows), self.key[2] if self.key else 0),
               current_rows == 0, bool(next_states))
        if key != self.key:
            self._allocate(key)
        self._pack_states(self.pack, 's_', current_states, np.arange(len(batch)))
        self._pack_states(self.pack, 'n_', next_states, np.asarray(slots, dtype=np.int64))
        a = self.pack.arrays
        a['rewards'].fill(0)
        a['counts'].fill(0)
        for row, exp in enumerate(batch):
            a['transitions'][row] = self.agent._scale_reward(exp.transition_reward)
            a['discounts'][row] = self.agent.discount_factor(exp.elapsed_seconds)
            if not exp.done and exp.next_action_evals:
                count = len(exp.next_action_evals)
                a['counts'][row] = count
                a['rewards'][row, :count] = [self.agent._scale_reward(r) for r, _ in exp.next_action_evals]
        self.pack.copy()
        if self.use_graph and not self.capture_attempted:
            self._capture()
        if self.graph is None:
            self._step()
        else:
            self.graph.replay()
        return self.loss.item()

    @torch.no_grad()
    def values(self, states):
        count = len(states)
        rows = sum(s.n_in_transit for s in states)
        entry = self.inference_cache.get(count)
        if entry is None or rows > entry['capacity']:
            capacity = self._capacity(rows)
            pack = _PinnedTensorPack(self._fields('v_', count, capacity), self.device)
            entry = dict(pack=pack, capacity=capacity, graph=None, attempted=False)
            entry['batch'] = self._batch(pack, 'v_')
            self.inference_cache[count] = entry
        self._pack_states(entry['pack'], 'v_', states, np.arange(count))
        entry['pack'].copy()
        if self.use_graph and not entry['attempted']:
            entry['attempted'] = True
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            try:
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.agent.value_network(entry['batch'])
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    entry['output'] = self.agent.value_network(entry['batch']).squeeze(-1)
                entry['graph'] = graph
                self.inference_capture_count += 1
            except RuntimeError as error:
                self.agent.logger.warning('逐车推理图不可用，使用 eager CUDA: %s', error)
            finally:
                torch.cuda.current_stream(self.device).wait_stream(stream)
        if entry['graph'] is not None:
            entry['graph'].replay()
        else:
            entry['output'] = self.agent.value_network(entry['batch']).squeeze(-1)
        return entry['output'].cpu().numpy()


class NeuralADPAgent:
    """基于神经网络的近似动态规划智能体

    动作评分仍为 R_inst + V(post_state)，动作前后处于同一时刻。
    TD 自举项按经验内的实际秒数折现；区间利润由环境预先折现到同一时刻。
    CPU、CUDA eager/graph、共享编码与 GPU 驻留回放均使用相同目标。
    """
    
    # 奖励缩放因子
    REWARD_SCALE = 1.0
    
    def __init__(self, 
                 post_state_dim: int,
                 pre_state_dim: int,
                 env: DualServiceRideHailingEnv,
                 learning_rate: float = 3e-4,
                 beta_per_second: Optional[float] = None,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_capacity: int = 50000,
                 batch_size: int = 64,
                 target_update_freq: int = 100,
                 tau: float = 0.005,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 cuda_graphs: bool = True,
                 hidden_dims: Tuple[int, ...] = (256, 256, 256, 128),
                 shared_vehicle_encoding: bool = True,
                 gpu_replay: bool = True,
                 gpu_replay_memory_mb: float = 2048,
                 smooth_l1_beta: float = 500.0,
                 grad_clip_norm: float = 1.0):
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.grad_clip_norm = float(grad_clip_norm)
        if not hidden_dims or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in hidden_dims):
            raise ValueError('hidden_dims must contain positive integer layer widths')
        if not math.isfinite(gpu_replay_memory_mb) or gpu_replay_memory_mb < 0:
            raise ValueError('gpu_replay_memory_mb must be finite and nonnegative')
        self.hidden_dims = tuple(hidden_dims)
        self.architecture_tag = 'h' + 'x'.join(map(str, self.hidden_dims))
        self.shared_vehicle_encoding = bool(shared_vehicle_encoding)
        self.gpu_replay = bool(gpu_replay)
        self.gpu_replay_memory_mb = float(gpu_replay_memory_mb)
        self.post_state_dim = post_state_dim
        self.pre_state_dim = pre_state_dim
        self.env = env
        if post_state_dim != env.feature_spec.input_dim:
            raise ValueError(f"当前后状态编码需要 {env.feature_spec.input_dim} 维，不能使用 {post_state_dim} 维")
        self.feature_metadata = env.feature_spec.metadata()
        self.beta_per_second = _validate_beta(env.beta_per_second if beta_per_second is None else beta_per_second)
        if self.beta_per_second != env.beta_per_second:
            raise ValueError("智能体与环境的 beta_per_second 必须相同，以一致地折现区间利润和下一决策价值")
        self.discount_spec = discount_metadata(self.beta_per_second)
        self.discount_tag = f"beta{self.beta_per_second:.12g}s"
        self.objective = ("finite_horizon_total_profit" if self.beta_per_second == 0.0
                          else "finite_horizon_time_discounted_profit")
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.tau = tau
        self.device = device
        self.cuda_graphs = cuda_graphs and torch.device(device).type == "cuda"
        self._train_loss_sum = 0.0
        self._train_log_count = 0
        self._cuda_updater = None
        
        self.logger = logging.getLogger('agent')
        self.summary_logger = logging.getLogger('summary')
        
        # 初始化网络
        self.value_network = PostDecisionValueNetwork(
            post_state_dim, hidden_dims=self.hidden_dims, vehicle_count_dim=env.feature_spec.vehicle_count_dim,
            n_nodes=env.n_nodes, vehicle_embedding_dim=env.feature_spec.vehicle_embedding_dim).to(device)
        self.target_network = PostDecisionValueNetwork(
            post_state_dim, hidden_dims=self.hidden_dims, vehicle_count_dim=env.feature_spec.vehicle_count_dim,
            n_nodes=env.n_nodes, vehicle_embedding_dim=env.feature_spec.vehicle_embedding_dim).to(device)
        self.target_network.load_state_dict(self.value_network.state_dict())
        self.target_network.eval()
        
        # 优化器
        options = ({"fused": True, "capturable": self.cuda_graphs}
                   if torch.device(device).type == "cuda" else {})
        self.optimizer = optim.Adam(self.value_network.parameters(), lr=learning_rate, **options)
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(buffer_capacity, prepare_raw=(
            self.shared_vehicle_encoding and torch.device(device).type == 'cuda'))
        
        # 训练计数器 — 对应算法中的 C_update
        self.update_counter = 0
        self.train_step = 0
        self.total_reward = 0.0
        
        self.logger.info(f"智能体初始化完成，设备: {device}")
        self.summary_logger.info(f"智能体初始化: 状态维度(前{pre_state_dim}/后{post_state_dim}), 设备:{device}")
        self.logger.info("训练目标: %s, beta=%.12g /s, gamma(60s)=%.8f",
                         self.objective, self.beta_per_second, self.discount_factor(60.0))
        self.logger.info('价值网络: %s -> %s -> 1', post_state_dim, ' -> '.join(map(str, self.hidden_dims)))
        self.summary_logger.info(f"PyTorch: {torch.__version__}, CUDA runtime: {torch.version.cuda}")
        if torch.device(device).type == "cuda":
            self.summary_logger.info(f"GPU: {torch.cuda.get_device_name(device)}")
            self.summary_logger.info(f"CUDA Graph: {self.cuda_graphs}, fused Adam: True")

    def _cuda_engine(self):
        if self._cuda_updater is None:
            if self.shared_vehicle_encoding:
                self._cuda_updater = _vehicle_runtime().create_engine(
                    self, PostStateBatch, _PinnedTensorPack, _CUDAVehicleADP)
            else:
                self._cuda_updater = _CUDAVehicleADP(self)
        return self._cuda_updater
    
    def discount_factor(self, elapsed_seconds: float) -> float:
        return time_discount(self.beta_per_second, elapsed_seconds)

    def _scale_reward(self, reward: float) -> float:
        """奖励缩放"""
        return reward / self.REWARD_SCALE
    
    def select_action(self, current_pre_state: PreDecisionState) -> Tuple[Any, ActionEvaluation, Dict[Any, float]]:
        """
        选择动作（ε-greedy策略） - Algorithm 1 第5-11行
        
        对每个可行动作 a:
            Q̂(S_t, a; θ) = R_inst(S_t, a) + V_θ(S_t^a)
        然后按 ε-greedy 选择。
        
        注意：这里的 Q̂ 里 V_θ 不需要乘 γ，γ 只在 TD 目标中使用一次。
        """
        action_evals = self.env.evaluate_actions()
        if not action_evals:
            return None, None, {}
        
        # 批量计算所有动作的 Q̂ 值
        post_state_vectors = []
        for ae in action_evals:
            post_state_vectors.append(ae.post_decision_state)
        
        if torch.device(self.device).type == "cuda":
            values = self._cuda_engine().values(post_state_vectors)
        else:
            batch_tensor = PostStateBatch.from_states(post_state_vectors, self.device)
            with torch.no_grad():
                values = self.value_network(batch_tensor).squeeze(-1).cpu().numpy()
        
        all_q_values = {}
        for i, ae in enumerate(action_evals):
            # Q̂(S_t, a) = R_inst(S_t, a) + V_θ(S_t^a)  — 无 γ
            q = self._scale_reward(ae.estimated_immediate_reward) + values[i]
            all_q_values[ae.action] = q
        
        # ε-greedy
        if random.random() < self.epsilon:
            selected_action_eval = random.choice(action_evals)
            self.logger.debug("探索: 随机选择动作 %s", selected_action_eval.action)
        else:
            max_q = max(all_q_values.values())
            max_actions = [a for a, q in all_q_values.items() if q == max_q]
            selected_action_id = random.choice(max_actions)
            selected_action_eval = next(ae for ae in action_evals if ae.action == selected_action_id)
            self.logger.debug("利用: 选择动作 %s, Q=%.4f", selected_action_id, max_q)
        
        return selected_action_eval.action, selected_action_eval, all_q_values
    
    def store_experience(self, experience: Experience):
        """仅接收当前逐车状态格式，拒绝旧均值向量经验。"""
        states = [experience.post_state]
        states.extend(state for _, state in (experience.next_action_evals or []))
        if any(not isinstance(state, PostDecisionState)
               or len(state.in_transit_by_destination) != self.env.n_nodes
               or state.vehicle_distribution_vector.shape != (self.env.feature_spec.vehicle_count_dim,)
               or state.horizon_seconds != self.env.feature_spec.horizon_seconds for state in states):
            raise ValueError("经验格式与当前逐车网络不符")
        self.replay_buffer.add(experience)
        if self._cuda_updater is not None and hasattr(self._cuda_updater, 'on_insert'):
            self._cuda_updater.on_insert(self.replay_buffer.last_added, self.replay_buffer.last_evicted)
    
    def learn(self) -> Optional[float]:
        """y = U_beta + exp(-beta * elapsed_seconds) * (1-done) * max_a(R_inst + V_target)。"""
        if len(self.replay_buffer) < self.batch_size:
            return None
        batch = self.replay_buffer.sample(self.batch_size)
        if torch.device(self.device).type == "cuda":
            return self._complete_learning_update(self._cuda_engine().run(batch))
        # 同一批次的下一候选一次编码，避免逐经验重复调用车辆编码器。
        all_next_states = []
        slices = []
        for exp in batch:
            start = len(all_next_states)
            if not exp.done and exp.next_action_evals:
                all_next_states.extend(state for _, state in exp.next_action_evals)
            slices.append((start, len(all_next_states)))
        if all_next_states:
            with torch.no_grad():
                next_values = self.target_network(PostStateBatch.from_states(
                    all_next_states, self.device)).squeeze(-1).cpu().numpy()
        else:
            next_values = np.empty(0, dtype=np.float32)
        target_values = []
        for exp, (start, end) in zip(batch, slices):
            target = self._scale_reward(exp.transition_reward)
            if end > start:
                max_next_q = max(self._scale_reward(reward) + value
                                 for (reward, _), value in zip(exp.next_action_evals, next_values[start:end]))
                target += self.discount_factor(exp.elapsed_seconds) * max_next_q
            target_values.append(target)
        post_state_tensor = PostStateBatch.from_states([exp.post_state for exp in batch], self.device)
        target_tensor = torch.tensor(target_values, dtype=torch.float32, device=self.device).unsqueeze(1)
        predicted_values = self.value_network(post_state_tensor)
        loss = F.smooth_l1_loss(predicted_values, target_tensor, beta=self.smooth_l1_beta)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.value_network.parameters(), max_norm=self.grad_clip_norm)
        self.optimizer.step()
        
        return self._complete_learning_update(loss.item())

    def _complete_learning_update(self, loss_value):
        self.train_step += 1
        self.update_counter += 1
        # 目标网络软更新
        if self.update_counter >= self.target_update_freq:
            self._update_target_network()
            self.update_counter = 0
        
        self.logger.debug("Train step %d: loss = %.6f", self.train_step, loss_value)
        return loss_value
    
    def _update_target_network(self):
        """软更新目标网络：θ⁻ ← τθ + (1-τ)θ⁻"""
        for target_param, param in zip(self.target_network.parameters(), 
                                      self.value_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
        if self.train_step % 1000 == 0:
            self.logger.info(f"目标网络已更新（训练步数: {self.train_step}，tau={self.tau}）")
    
    def decay_epsilon(self):
        """衰减探索率 — 由 Trainer 在每个决策步结束时调用"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save_checkpoint(self, filepath: str):
        checkpoint = {
            'model_kind': 'adp_postdecision_vehicle_set',
            'feature_spec': self.feature_metadata,
            'post_state_dim': self.post_state_dim,
            'pre_state_dim': self.pre_state_dim,
            'hidden_dims': list(self.hidden_dims),
            'discount_spec': self.discount_spec,
            'objective': self.objective,
            'tau': self.tau,
            'target_update_freq': self.target_update_freq,
            'reward_scale': self.REWARD_SCALE,
            'environment': {
                'passenger_generation_mode': self.env.passenger_generation_mode,
                'passenger_choice_spec': self.env.passenger_generator.utility_choice.metadata(),
                'express_num': self.env.express_num,
                'premium_num': self.env.premium_num,
                'travel_matrix_minutes': self.env.travel_matrix.tolist(),
                'nhpp_parameters': [
                    {'origin': int(i), 'destination': int(j),
                     'coefficients': np.asarray(coeff).tolist(), 'lambda_max': float(bound)}
                    for (i, j), (coeff, bound) in sorted(self.env.nhpp_parameters.items())
                ],
            },
            'value_network_state_dict': self.value_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'train_step': self.train_step,
            'update_counter': self.update_counter,
        }
        torch.save(checkpoint, filepath)
        
        self.logger.info(f"模型已保存到: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)
        if (checkpoint.get('model_kind') != 'adp_postdecision_vehicle_set'
                or checkpoint.get('feature_spec') != self.feature_metadata
                or checkpoint.get('post_state_dim') != self.post_state_dim):
            raise ValueError("检查点不是当前逐车三列版本或运营窗口配置不同；342/379/381维旧模型不能直接载入")
        if checkpoint.get('discount_spec') != self.discount_spec:
            raise ValueError("检查点的时间折现率或利润确认口径不同；旧固定 gamma 模型需重新训练")
        if checkpoint.get('objective', self.objective) != self.objective:
            raise ValueError("检查点的收益目标与当前训练目标不同")
        saved_demand_mode = checkpoint.get('environment', {}).get('passenger_generation_mode', 'corrected')
        if saved_demand_mode != self.env.passenger_generation_mode:
            raise ValueError("检查点与当前乘客生成模式不同，请使用本次需求模式重新训练")
        saved_choice = checkpoint.get('environment', {}).get('passenger_choice_spec')
        if saved_choice != self.env.passenger_generator.utility_choice.metadata():
            raise ValueError("检查点的乘客效用分类或行为 epsilon 不同；旧固定比例模型需重新训练")
        weights = checkpoint['value_network_state_dict']
        saved_hidden = tuple(checkpoint.get('hidden_dims') or [
            weights[f'layers.{i}.weight'].shape[0]
            for i in range(sum(k.startswith('layers.') and k.endswith('.weight') for k in weights))])
        if saved_hidden != self.hidden_dims:
            raise ValueError(f'Checkpoint hidden_dims={saved_hidden}, current={self.hidden_dims}; '
                             'use the saved architecture to resume, or train the new architecture from scratch')
        if self._cuda_updater is not None and hasattr(self._cuda_updater, 'close'):
            self._cuda_updater.close()
        self.value_network.load_state_dict(checkpoint['value_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # Checkpoints may come from a CPU optimizer or from pre-graph CUDA code.
        # Runtime flags and step-tensor device follow this agent, not the saved machine.
        is_cuda = torch.device(self.device).type == 'cuda'
        for group in self.optimizer.param_groups:
            group.update(fused=True if is_cuda else None, capturable=self.cuda_graphs, foreach=None)
        for state in self.optimizer.state.values():
            if 'step' in state:
                state['step'] = torch.as_tensor(state['step'], dtype=torch.float32,
                    device=self.device if is_cuda else 'cpu').clone()
        self.optimizer.zero_grad(set_to_none=True)
        self._cuda_updater = None  # Captured graphs must never retain old Adam-state pointers.
        self._train_loss_sum = 0.0
        self._train_log_count = 0
        self.epsilon = checkpoint['epsilon']
        self.train_step = checkpoint['train_step']
        self.update_counter = checkpoint.get('update_counter', 0)
        self.replay_buffer.clear()
        self.logger.info(f"模型已从 {filepath} 加载")
        self.summary_logger.info(f"加载模型: {filepath} (步数: {self.train_step}, ε: {self.epsilon:.3f})")
    
    def get_training_info(self) -> Dict[str, Any]:
        return {
            'train_step': self.train_step,
            'epsilon': self.epsilon,
            'buffer_size': len(self.replay_buffer)
        }
    
    def print_training_info(self):
        info = self.get_training_info()
        self.logger.info(f"训练信息: 步数={info['train_step']}, ε={info['epsilon']:.4f}, 缓冲区={info['buffer_size']}")
    
    def reset_episode_stats(self):
        self.total_reward = 0.0

# ========== 4. 训练器类 ==========

class Trainer:
    """Local training loop writing episode metrics, metadata, and checkpoints."""

    def __init__(
        self,
        agent: NeuralADPAgent,
        env: EfficientNHPPRideHailingEnv,
        num_episodes: int = 100,
        save_freq: int = 50,
        log_freq: int = 1,
        output_dir: str | Path = "outputs/adp_nhpp",
        method_name: str = "adp_nhpp",
        save_model: bool = True,
    ):
        if not isinstance(log_freq, int) or log_freq < 1:
            raise ValueError("log_freq must be a positive integer")
        if agent.env is not env or agent.beta_per_second != env.beta_per_second:
            raise ValueError("Trainer must use the agent's bound environment and discount rate")
        self.agent = agent
        self.env = env
        self.num_episodes = int(num_episodes)
        self.save_freq = int(save_freq)
        self.log_freq = int(log_freq)
        self.method_name = method_name
        self.save_model = bool(save_model)

        self.logger = logging.getLogger('trainer')
        self.summary_logger = logging.getLogger('summary')
        self._premium_ratio_window = deque(maxlen=20)

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_csv_path = self.output_dir / 'episode_metrics.csv'
        self._metrics_fields = [
            'episode', 'train_step', 'reward', 'steps', 'revenue', 'cost', 'profit', 'discounted_profit',
            'served', 'rejected', 'service_rate', 'epsilon', 'buffer_size', 'avg_loss', 'training_seconds',
            'served_express', 'rejected_express', 'generated_express',
            'served_premium', 'rejected_premium', 'generated_premium',
            'served_dual', 'rejected_dual', 'generated_dual',
            'served_by_express_vehicle', 'served_by_premium_vehicle',
            'premium_service_ratio', 'premium_service_ratio_pct',
            'premium_service_ratio_ma20', 'premium_service_ratio_pct_ma20',
            'premium_passenger_ratio', 'premium_passenger_ratio_pct',
        ]
        with self.metrics_csv_path.open('w', encoding='utf-8', newline='') as handle:
            csv.DictWriter(handle, fieldnames=self._metrics_fields).writeheader()

        metadata = dict(
            method=self.method_name,
            configured_episodes=self.num_episodes,
            feature_spec=agent.feature_metadata,
            discount_spec=agent.discount_spec,
            objective=agent.objective,
            smooth_l1_beta=agent.smooth_l1_beta,
            grad_clip_norm=agent.grad_clip_norm,
            hidden_dims=list(agent.hidden_dims),
            shared_vehicle_encoding=agent.shared_vehicle_encoding,
            gpu_replay_requested=agent.gpu_replay,
            passenger_generation_mode=env.passenger_generation_mode,
            passenger_choice_spec=env.passenger_generator.utility_choice.metadata(),
        )
        (self.output_dir / 'run_metadata.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        self.summary_logger.info("[%s] Output directory: %s", self.method_name, self.output_dir.resolve())

    def _collect_action_evals(self) -> List[Tuple[float, PostDecisionState]]:
        action_evals = self.env.evaluate_actions()
        if not action_evals:
            return []
        return [(ae.estimated_immediate_reward, ae.post_decision_state) for ae in action_evals]

    def train_episode(self) -> Dict[str, Any]:
        self.env.reset()
        episode_losses = []
        done = self.env.get_current_pre_state() is None
        self.agent.reset_episode_stats()

        while not done:
            current_pre_state = self.env.get_current_pre_state()
            action, action_eval, _ = self.agent.select_action(current_pre_state)
            if action is None:
                _, _, done, _ = self.env._advance_to_next_event()
                continue

            action_info = {
                'travel_time_seconds': action_eval.travel_time_seconds,
                'estimated_immediate_reward': action_eval.estimated_immediate_reward,
            }
            _, _, done, info = self.env.step(action, action_info)
            self.agent.decay_epsilon()

            experience = info['current_experience']
            if experience is not None:
                if not done:
                    experience.next_action_evals = self._collect_action_evals() or None
                self.agent.store_experience(experience)
                if len(self.agent.replay_buffer) >= self.agent.batch_size:
                    loss_val = self.agent.learn()
                    if loss_val is not None:
                        episode_losses.append(loss_val)

        avg_loss = float(np.mean(episode_losses)) if episode_losses else 0.0
        return {
            'episode_reward': self.env.episode_reward,
            'episode_steps': self.env.episode_step,
            'episode_revenue': self.env.episode_revenue,
            'episode_cost': self.env.episode_cost,
            'episode_served': self.env.episode_served,
            'episode_rejected': self.env.episode_rejected,
            'total_profit': self.env.episode_revenue + self.env.episode_cost,
            'discounted_profit': self.env.episode_discounted_profit,
            'avg_loss': avg_loss,
            'passenger_plot_stats': self.env.get_passenger_plot_statistics(validate=True),
        }

    def _record_episode_metrics(self, episode: int, info: Dict[str, Any]) -> None:
        row = dict(
            episode=episode,
            train_step=self.agent.train_step,
            reward=info['episode_reward'],
            steps=info['episode_steps'],
            revenue=info['episode_revenue'],
            cost=info['episode_cost'],
            profit=info['total_profit'],
            discounted_profit=info['discounted_profit'],
            served=info['episode_served'],
            rejected=info['episode_rejected'],
            service_rate=info['episode_served'] / max(1, info['episode_served'] + info['episode_rejected']),
            epsilon=self.agent.epsilon,
            buffer_size=len(self.agent.replay_buffer),
            avg_loss=info['avg_loss'],
            training_seconds=info.get('training_seconds'),
        )
        row.update(info['passenger_plot_stats'])
        self._premium_ratio_window.append(row['premium_service_ratio'])
        average = (
            sum(self._premium_ratio_window) / 20
            if len(self._premium_ratio_window) == 20
            and all(v is not None for v in self._premium_ratio_window)
            else None
        )
        row['premium_service_ratio_ma20'] = average
        row['premium_service_ratio_pct_ma20'] = average * 100.0 if average is not None else None
        with self.metrics_csv_path.open('a', encoding='utf-8', newline='') as handle:
            csv.DictWriter(handle, fieldnames=self._metrics_fields).writerow(row)

    def train(self) -> Dict[str, Any]:
        last_info: Dict[str, Any] = {}
        for episode in range(1, self.num_episodes + 1):
            started = time.perf_counter()
            episode_info = self.train_episode()
            episode_info['training_seconds'] = time.perf_counter() - started
            self._record_episode_metrics(episode, episode_info)
            last_info = episode_info

            if self.save_model and self.save_freq > 0 and episode % self.save_freq == 0:
                ckpt_path = self.output_dir / f"{self.method_name}_ep{episode}.pth"
                self.agent.save_checkpoint(str(ckpt_path))

            if episode % self.log_freq == 0 or episode == self.num_episodes:
                self.summary_logger.info(
                    '[%s] Episode %d/%d | profit=%.2f | discounted=%.2f | served=%d | lost=%d | eps=%.3f | %.2fs',
                    self.method_name, episode, self.num_episodes,
                    episode_info['total_profit'], episode_info['discounted_profit'],
                    episode_info['episode_served'], episode_info['episode_rejected'],
                    self.agent.epsilon, episode_info['training_seconds'],
                )

        if self.save_model:
            final_path = self.output_dir / f"{self.method_name}_final.pth"
            self.agent.save_checkpoint(str(final_path))
            self.summary_logger.info("[%s] Saved final checkpoint to %s", self.method_name, final_path)

        self.summary_logger.info(
            '[%s] Finished | episodes=%d | train_steps=%d | eps=%.3f | replay=%d',
            self.method_name, self.num_episodes, self.agent.train_step,
            self.agent.epsilon, len(self.agent.replay_buffer),
        )
        return last_info


# ========== 第六部分：日志配置 ==========

import os
import logging
from datetime import datetime
from typing import Dict

class LoggerConfig:
    """日志配置类 - 统一的日志系统设置（仅保留控制台输出）"""
    
    # 类变量，存储已创建的logger引用
    _loggers: Dict[str, logging.Logger] = {}
    _detailed = False
    
    @classmethod
    def setup_loggers(cls, log_dir: str = "logs", level: int = logging.INFO,
                      detailed: bool = False) -> Dict[str, logging.Logger]:
        """
        默认只输出摘要和警告/错误；逐事件日志仅在 detailed=True 时输出。
        
        Args:
            log_dir: 日志目录（保留参数但不再使用，为兼容性保留）
            level: 日志级别
            detailed: 是否显示逐事件信息
            
        Returns:
            Dict[str, logging.Logger]: 配置好的logger字典
        """
        # 定义要创建的logger名称
        logger_names = ['trainer', 'environment', 'agent', 'summary']
        cls._detailed = detailed
        
        # 清除所有现有logger的handler（防止重复）
        for logger_name in logger_names:
            logger = logging.getLogger(logger_name)
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
            logger.setLevel(level if detailed or logger_name == 'summary'
                            else max(level, logging.WARNING))
            logger.propagate = False  # 禁止传播到父logger
        
        # 日志格式定义
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        
        summary_formatter = logging.Formatter(
            '%(asctime)s - %(message)s',
            datefmt='%H:%M:%S'
        )
        
        # 配置各个logger
        cls._loggers = {}
        
        # 1. 训练器logger（控制台输出）
        trainer_logger = logging.getLogger('trainer')
        trainer_console = logging.StreamHandler()
        trainer_console.setLevel(trainer_logger.level)
        trainer_console.setFormatter(console_formatter)
        trainer_logger.addHandler(trainer_console)
        cls._loggers['trainer'] = trainer_logger
        
        # 2. 环境logger（控制台输出）
        env_logger = logging.getLogger('environment')
        env_console = logging.StreamHandler()
        env_console.setLevel(env_logger.level)
        env_console.setFormatter(console_formatter)
        env_logger.addHandler(env_console)
        cls._loggers['environment'] = env_logger
        
        # 3. 智能体logger（控制台输出）
        agent_logger = logging.getLogger('agent')
        agent_console = logging.StreamHandler()
        agent_console.setLevel(agent_logger.level)
        agent_console.setFormatter(console_formatter)
        agent_logger.addHandler(agent_console)
        cls._loggers['agent'] = agent_logger
        
        # 4. 摘要logger（简洁的控制台输出）
        summary_logger = logging.getLogger('summary')
        summary_console = logging.StreamHandler()
        summary_console.setLevel(level)
        summary_console.setFormatter(summary_formatter)
        summary_logger.addHandler(summary_console)
        cls._loggers['summary'] = summary_logger
        
        # 记录初始化信息
        summary_logger.info("终端日志: %s", "详细模式" if detailed else "回合摘要 + 警告/错误")
        
        return cls._loggers
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        获取已配置的logger
        
        Args:
            name: logger名称 ('trainer', 'environment', 'agent', 'summary')
            
        Returns:
            logging.Logger: 对应的logger实例
            
        Raises:
            ValueError: 如果请求的logger不存在
        """
        if name not in cls._loggers:
            raise ValueError(f"Logger '{name}' 未配置。请先调用 setup_loggers()")
        return cls._loggers[name]
    
    @classmethod
    def add_console_handler(cls, logger_name: str, level: int = logging.INFO):
        """
        为指定logger添加控制台输出（如果尚未添加）
        
        Args:
            logger_name: logger名称
            level: 日志级别
        """
        if logger_name in cls._loggers:
            logger = cls._loggers[logger_name]
            # 检查是否已有StreamHandler
            has_stream = any(
                isinstance(handler, logging.StreamHandler) 
                for handler in logger.handlers
            )
            if not has_stream:
                console_handler = logging.StreamHandler()
                console_handler.setLevel(level)
                console_handler.setFormatter(logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S'
                ))
                logger.addHandler(console_handler)
    
    @classmethod
    def cleanup(cls):
        """Close and remove all configured logger handlers."""

        # 清理logger handlers
        for logger_name in ['trainer', 'environment', 'agent', 'summary']:
            logger = logging.getLogger(logger_name)
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)
        cls._loggers.clear()


# ========== Config-Driven Interface & CLI ==========

import argparse
try:
    from methods.config_loader import InstanceConfig, load_instance_config
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from methods.config_loader import InstanceConfig, load_instance_config


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def train_agent_in_env(
    *,
    config: InstanceConfig,
    env: EfficientNHPPRideHailingEnv,
    method_name: str,
    output_dir: str | Path,
    device: str = "auto",
    save_model: bool = True,
) -> Dict[str, Any]:
    LoggerConfig.setup_loggers(detailed=False)
    resolved_device = resolve_device(device)
    vehicle_dist_dim = env._get_vehicle_distribution_dim()
    pre_state_dim = (config.n_nodes * config.n_nodes) + (2 * config.n_nodes) + vehicle_dist_dim
    post_state_dim = env.feature_spec.input_dim
    tc = config.training

    agent = NeuralADPAgent(
        post_state_dim=post_state_dim,
        pre_state_dim=pre_state_dim,
        env=env,
        learning_rate=tc.learning_rate,
        beta_per_second=tc.beta_per_second,
        epsilon_start=tc.epsilon_start,
        epsilon_end=tc.epsilon_end,
        epsilon_decay=tc.epsilon_decay,
        buffer_capacity=tc.buffer_capacity,
        batch_size=tc.batch_size,
        target_update_freq=tc.target_update_freq,
        tau=tc.tau,
        device=resolved_device,
        cuda_graphs=tc.cuda_graphs,
        hidden_dims=tc.hidden_dims,
        shared_vehicle_encoding=tc.shared_vehicle_encoding,
        gpu_replay=tc.gpu_replay,
        smooth_l1_beta=tc.smooth_l1_beta,
        grad_clip_norm=tc.grad_clip_norm,
    )
    trainer = Trainer(
        agent=agent,
        env=env,
        num_episodes=tc.num_episodes,
        save_freq=tc.save_freq,
        log_freq=tc.log_freq,
        output_dir=output_dir,
        method_name=method_name,
        save_model=save_model,
    )
    try:
        return trainer.train()
    finally:
        LoggerConfig.cleanup()


def train_adp_nhpp(
    config: InstanceConfig,
    *,
    output_dir: str | Path = "outputs/adp_nhpp",
    episodes: Optional[int] = None,
    horizon_seconds: Optional[float] = None,
    device: str = "auto",
    seed: int = 42,
    save_model: bool = True,
) -> Dict[str, Any]:
    if episodes is not None:
        config.training.num_episodes = int(episodes)
    if horizon_seconds is not None:
        config.horizon_seconds = float(horizon_seconds)

    set_random_seed(seed)
    env = EfficientNHPPRideHailingEnv(
        n_nodes=config.n_nodes,
        express_num=config.express_num,
        premium_num=config.premium_num,
        travel_matrix=config.travel_matrix,
        nhpp_parameters=config.nhpp_parameters,
        passenger_generation_time=config.horizon_seconds,
        use_nhpp_package=False,
        window_start_minutes=config.window_start_minutes,
        legacy_passenger_generation=False,
        beta_per_second=config.training.beta_per_second,
        behavioral_epsilon=config.passenger_choice.behavioral_epsilon,
        pricing_config=config.pricing,
        passenger_choice_config=config.passenger_choice,
    )
    return train_agent_in_env(
        config=config,
        env=env,
        method_name="adp_nhpp",
        output_dir=output_dir,
        device=device,
        save_model=save_model,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ADP-NHPP from a JSON instance config.")
    parser.add_argument("--config", type=str, default="configs/sample_instance.json", help="Instance JSON path.")
    parser.add_argument("--output-dir", type=str, default="outputs/adp_nhpp", help="Directory for logs and checkpoints.")
    parser.add_argument("--episodes", type=int, default=None, help="Override training.num_episodes.")
    parser.add_argument("--horizon", type=float, default=None, help="Override horizon_seconds.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-save", action="store_true", help="Disable writing .pth checkpoints.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_instance_config(args.config)
    train_adp_nhpp(
        config,
        output_dir=args.output_dir,
        episodes=args.episodes,
        horizon_seconds=args.horizon,
        device=args.device,
        seed=args.seed,
        save_model=not args.no_save,
    )


if __name__ == "__main__":
    main()
