#!/usr/bin/env python3
"""
nnUNet规划与预处理脚本
用于LIDC-IDRI数据集的nnUNet-3D格式数据预处理和规划
实现自动48×192×192的裁剪
增强版：支持PKL统计文件读取、智能参数计算、内存优化
"""

import os
import sys
import json
import pickle
import gc
import psutil
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from scipy import ndimage
from skimage import measure
import argparse
from datetime import datetime

# 尝试导入torch，如果不可用则提供兼容性处理
try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("PyTorch不可用，GPU相关功能将被禁用")

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class nnUNetPlanner:
    """nnUNet规划器类 - 增强版支持智能参数计算和内存优化"""

    def __init__(
        self,
        task_id: int = 301,
        data_dir: str = None,
        target_spacing: List[float] = None,
    ):
        """
        初始化nnUNet规划器

        Args:
            task_id: 任务ID
            data_dir: 数据目录，如果为None则使用相对于脚本的正确路径
            target_spacing: 目标间距 [z, y, x]
        """
        self.task_id = task_id

        # 设置正确的数据目录路径
        if data_dir is None:
            # 获取脚本所在目录的父目录的父目录的父目录（即项目根目录）
            script_dir = Path(__file__).parent
            project_root = script_dir.parent.parent.parent  # E:\Zig-RiR
            self.data_dir = project_root / "data"
        else:
            self.data_dir = Path(data_dir)

        self.nnunet_data_dir = self.data_dir / "lung3d_nnunet"
        self.preprocessed_data_dir = self.data_dir / "lung3d"

        # 默认目标间距 (mm)
        self.target_spacing = target_spacing or [2.5, 1.0, 1.0]

        # 目标裁剪尺寸 - 将由智能算法计算
        self.target_size = [49, 192, 192]  # [z, y, x] - 默认值

        # 数据集基本信息
        self.num_modalities = 1  # 默认1个模态（CT）
        self.num_classes = 2  # 默认2个类别（背景+前景）

        # 内存管理配置
        self.max_memory_gb = 8.0  # 最大内存限制8GB
        self.safe_memory_gb = 6.0  # 安全内存使用上限6GB
        self.large_memory_threshold_gb = 3.0  # 大内存处理阈值

        # PKL文件路径
        self.cropped_data_dir = self.nnunet_data_dir / "cropped_data"
        self.segmentation_props_path = self.cropped_data_dir / "segmentation_props.pkl"

        # 统计缓存
        self.crop_stats = None
        self.spacing_stats = None

        logger.info(f"初始化nnUNet规划器 - 任务ID: {task_id}")
        logger.info(f"目标间距: {self.target_spacing}")
        logger.info(f"最大内存限制: {self.max_memory_gb}GB")
        logger.info(f"PKL数据目录: {self.cropped_data_dir}")

    def load_crop_statistics(self) -> Dict:
        """从PKL文件加载裁剪后尺寸统计信息"""
        logger.info("开始加载裁剪统计信息...")

        crop_stats = {
            "sizes": [],
            "shapes": [],
            "spacing_distribution": [],
            "sample_count": 0,
        }

        try:
            # 检查分割属性文件
            if self.segmentation_props_path.exists():
                logger.info(f"加载分割属性文件: {self.segmentation_props_path}")
                with open(self.segmentation_props_path, "rb") as f:
                    seg_props = pickle.load(f)

                if "crop_stats" in seg_props:
                    crop_stats.update(seg_props["crop_stats"])
                    logger.info(
                        f"从分割属性文件加载了 {crop_stats['sample_count']} 个样本的统计信息"
                    )
                    # 确保数据有效
                    if crop_stats["sample_count"] > 0 and (
                        len(crop_stats["sizes"]) == 0 or len(crop_stats["shapes"]) == 0
                    ):
                        logger.warning("分割属性文件中的裁剪统计信息不完整")
                    else:
                        return crop_stats

            # 扫描cropped_data目录中的PKL文件
            if self.cropped_data_dir.exists():
                pkl_files = list(self.cropped_data_dir.glob("*.pkl"))
                pkl_files = [f for f in pkl_files if f.name != "segmentation_props.pkl"]

                logger.info(f"扫描到 {len(pkl_files)} 个PKL文件")

                for i, pkl_file in enumerate(pkl_files):
                    try:
                        # 强制垃圾回收，释放内存
                        gc.collect()

                        with open(pkl_file, "rb") as f:
                            case_data = pickle.load(f)

                        # 提取尺寸信息 - 添加更健壮的检查
                        if case_data is not None:
                            if isinstance(case_data, dict):
                                if (
                                    "original_shape" in case_data
                                    and case_data["original_shape"] is not None
                                ):
                                    crop_stats["shapes"].append(
                                        case_data["original_shape"]
                                    )
                                if (
                                    "crop_shape" in case_data
                                    and case_data["crop_shape"] is not None
                                ):
                                    crop_stats["sizes"].append(case_data["crop_shape"])
                                if (
                                    "spacing" in case_data
                                    and case_data["spacing"] is not None
                                ):
                                    crop_stats["spacing_distribution"].append(
                                        case_data["spacing"]
                                    )

                                crop_stats["sample_count"] += 1

                        # 每处理10个文件进行一次内存检查
                        if (i + 1) % 10 == 0:
                            self._check_memory_usage("load_cropped_stats")
                            gc.collect()

                    except Exception as e:
                        logger.warning(f"加载PKL文件失败 {pkl_file}: {e}")
                        continue

                logger.info(
                    f"成功加载 {crop_stats['sample_count']} 个样本的裁剪统计信息"
                )

                # 如果没有收集到有效的尺寸数据，尝试从其他来源获取
                if crop_stats["sample_count"] > 0 and (
                    len(crop_stats["sizes"]) == 0 or len(crop_stats["shapes"]) == 0
                ):
                    logger.warning("未收集到有效的尺寸数据，尝试从原始数据推断")
                    # 尝试从现有数据推断缺失的信息
                    if len(crop_stats["shapes"]) > 0 and len(crop_stats["sizes"]) == 0:
                        crop_stats["sizes"] = crop_stats["shapes"].copy()
                    elif (
                        len(crop_stats["sizes"]) > 0 and len(crop_stats["shapes"]) == 0
                    ):
                        crop_stats["shapes"] = crop_stats["sizes"].copy()
            else:
                logger.warning("未找到cropped_data目录，将使用默认统计")

            return crop_stats

        except Exception as e:
            logger.error(f"加载裁剪统计信息失败: {e}")
            return crop_stats

    def load_dataset_info(self) -> Dict:
        """加载数据集信息"""
        dataset_json_path = self.nnunet_data_dir / "dataset.json"

        if not dataset_json_path.exists():
            raise FileNotFoundError(f"未找到dataset.json文件: {dataset_json_path}")

        with open(dataset_json_path, "r", encoding="utf-8") as f:
            dataset_info = json.load(f)

        training_count = len(dataset_info.get("training", []))
        validation_count = len(dataset_info.get("validation", []))
        test_count = len(dataset_info.get("test", []))

        logger.info(
            f"成功加载数据集信息 - 训练样本: {training_count}, 验证样本: {validation_count}, 测试样本: {test_count}"
        )
        return dataset_info

    def analyze_spacing_distribution(self, dataset_info: Dict) -> Dict:
        """分析间距分布"""
        logger.info("开始分析间距分布...")

        spacings = []
        sizes = []

        # 分析训练数据
        for sample in dataset_info.get("training", []):
            image_path = self.nnunet_data_dir / sample["image"]

            if image_path.exists():
                try:
                    nii_img = nib.load(str(image_path))
                    spacing = nii_img.header.get_zooms()[:3]  # [z, y, x]
                    shape = nii_img.shape

                    spacings.append(spacing)
                    sizes.append(shape)

                except Exception as e:
                    logger.warning(f"加载文件失败 {image_path}: {e}")

        # 分析验证数据（如果有）
        for sample in dataset_info.get("validation", []):
            image_path = self.nnunet_data_dir / sample["image"]

            if image_path.exists():
                try:
                    nii_img = nib.load(str(image_path))
                    spacing = nii_img.header.get_zooms()[:3]  # [z, y, x]
                    shape = nii_img.shape

                    spacings.append(spacing)
                    sizes.append(shape)

                except Exception as e:
                    logger.warning(f"加载验证文件失败 {image_path}: {e}")

        if not spacings:
            raise ValueError("未找到有效的图像文件进行分析")

        spacings = np.array(spacings)
        sizes = np.array(sizes)

        # 计算统计信息
        spacing_stats = {
            "mean": np.mean(spacings, axis=0).tolist(),
            "std": np.std(spacings, axis=0).tolist(),
            "min": np.min(spacings, axis=0).tolist(),
            "max": np.max(spacings, axis=0).tolist(),
            "median": np.median(spacings, axis=0).tolist(),
        }

        size_stats = {
            "mean": np.mean(sizes, axis=0).tolist(),
            "std": np.std(sizes, axis=0).tolist(),
            "min": np.min(sizes, axis=0).tolist(),
            "max": np.max(sizes, axis=0).tolist(),
        }

        logger.info(f"间距统计 - 平均值: {spacing_stats['mean']}")
        logger.info(f"尺寸统计 - 平均值: {size_stats['mean']}")

        return {
            "spacing_stats": spacing_stats,
            "size_stats": size_stats,
            "sample_count": len(spacings),
        }

    def calculate_intelligent_patch_size(self, crop_stats: Dict) -> List[int]:
        """基于裁剪统计信息智能计算最优patch尺寸"""
        logger.info("开始智能计算patch尺寸...")

        # 增强健壮性检查
        if not crop_stats or crop_stats["sample_count"] == 0:
            logger.warning("没有裁剪统计信息，使用默认patch尺寸")
            return [48, 192, 192]

        try:
            # 检查是否有有效的尺寸数据
            if not crop_stats.get("sizes") or not crop_stats.get("shapes"):
                logger.warning("裁剪统计信息中缺少尺寸数据，使用默认patch尺寸")
                return [48, 192, 192]

            sizes = np.array(crop_stats["sizes"])
            shapes = np.array(crop_stats["shapes"])

            if len(sizes) == 0 or len(shapes) == 0:
                logger.warning("裁剪尺寸数据为空，使用默认patch尺寸")
                return [48, 192, 192]

            # 计算统计信息
            size_percentiles = np.percentile(sizes, [10, 25, 50, 75, 90], axis=0)
            shape_percentiles = np.percentile(shapes, [10, 25, 50, 75, 90], axis=0)

            logger.info(f"尺寸百分位数 (10%, 25%, 50%, 75%, 90%):")
            for i, axis in enumerate(["Z", "Y", "X"]):
                logger.info(f"  {axis}轴: {size_percentiles[:, i]}")

            # 智能patch选择策略
            # 1. 使用75%百分位数作为主要参考，确保覆盖大部分数据
            # 2. 考虑nnUNet的池化要求（需要能被2^n整除）
            # 3. 考虑内存限制和计算效率

            base_patch = size_percentiles[3]  # 75%百分位数

            # 确保patch尺寸是合理的
            intelligent_patch = []
            for i, dim_size in enumerate(base_patch):
                # 最小不能小于32，最大不超过256
                dim_size = max(32, min(dim_size, 256))

                # 确保能被8整除（考虑到5次池化）
                dim_size = (dim_size // 8) * 8
                if dim_size < 32:
                    dim_size = 32

                intelligent_patch.append(int(dim_size))

            # 特别处理Z轴（通常较小）
            if intelligent_patch[0] > 128:
                intelligent_patch[0] = 64  # Z轴通常不需要太大
            elif intelligent_patch[0] < 48:
                intelligent_patch[0] = 48  # 确保最小Z轴尺寸

            logger.info(f"智能计算的patch尺寸: {intelligent_patch}")
            logger.info(f"原始默认patch尺寸: [48, 192, 192]")

            # 验证patch尺寸的合理性
            self._validate_patch_size(intelligent_patch, shape_percentiles)

            return intelligent_patch

        except Exception as e:
            logger.error(f"智能patch尺寸计算失败: {e}，使用默认尺寸")
            return [48, 192, 192]

    def calculate_memory_aware_batch_size(
        self,
        patch_size: List[int],
        spacing: List[float],
        num_modalities: int = 1,
        num_classes: int = 2,
    ) -> int:
        """根据内存限制计算安全的batch_size"""
        logger.info("开始内存感知的batch_size计算...")

        try:
            # 获取当前内存状态
            memory_info = psutil.virtual_memory()
            total_memory_gb = memory_info.total / (1024**3)  # GB
            available_memory_gb = memory_info.available / (1024**3)  # GB

            logger.info(
                f"总内存: {total_memory_gb:.1f}GB, 可用内存: {available_memory_gb:.1f}GB"
            )

            # 设置内存限制（8GB总限制，但考虑系统开销）
            max_memory_gb = min(
                available_memory_gb * 0.8, 7.5
            )  # 最多使用80%可用内存或7.5GB

            # 计算单个样本的内存需求
            # 考虑：输入数据 + 网络中间特征 + 梯度 + 优化器状态

            # 1. 输入数据内存 (float32 = 4 bytes)
            input_memory = 1  # 基础输入
            for dim in patch_size:
                input_memory *= dim
            input_memory *= num_modalities * 4  # 4 bytes per float32

            # 2. 网络特征图内存 (考虑U-Net的编码器-解码器结构)
            # 假设基础特征维度为32，最大512，5层下采样
            base_features = 32
            max_features = 512
            feature_memory = 0

            current_features = base_features
            current_size = patch_size.copy()

            for level in range(6):  # 5层下采样 + 1层瓶颈
                level_memory = current_features
                for dim in current_size:
                    level_memory *= dim
                level_memory *= 4  # float32

                # 编码器 + 解码器（除了最底层）
                if level < 5:
                    feature_memory += level_memory * 2  # 编码器和解码器
                else:
                    feature_memory += level_memory  # 只有瓶颈层

                # 下一层参数
                current_features = min(current_features * 2, max_features)
                current_size = [max(1, s // 2) for s in current_size]

            # 3. 梯度和优化器内存 (大约2-3倍参数内存)
            # 估算网络参数数量
            param_memory = 0
            current_features = base_features
            prev_features = num_modalities

            for level in range(6):
                # 卷积层参数 (kernel_size=3)
                conv_params = (
                    3 * 3 * 3 * prev_features * current_features
                )  # 3x3x3卷积核
                param_memory += conv_params * 4  # float32参数

                if level > 0:  # 除了第一层，都有批归一化参数
                    bn_params = current_features * 2  # 缩放和偏移
                    param_memory += bn_params * 4

                prev_features = current_features
                current_features = min(current_features * 2, max_features)

            # 梯度内存 (参数数量 * 4 bytes)
            grad_memory = param_memory
            # 优化器状态内存 (Adam: 2倍参数内存)
            optimizer_memory = param_memory * 2

            # 总内存需求 (包含安全系数)
            safety_factor = 1.5  # 50%安全余量
            total_per_sample = (
                input_memory + feature_memory + grad_memory + optimizer_memory
            ) * safety_factor

            # 转换为GB
            total_per_sample_gb = total_per_sample / (1024**3)

            logger.info(f"单样本内存需求分析:")
            logger.info(f"  输入数据: {input_memory/(1024**2):.1f}MB")
            logger.info(f"  特征图: {feature_memory/(1024**2):.1f}MB")
            logger.info(f"  梯度: {grad_memory/(1024**2):.1f}MB")
            logger.info(f"  优化器: {optimizer_memory/(1024**2):.1f}MB")
            logger.info(f"  总计(含安全系数): {total_per_sample_gb:.2f}GB")

            # 计算最大安全batch_size
            max_batch_size = int(max_memory_gb / total_per_sample_gb)

            # 应用实际约束
            # 1. 不能小于1
            batch_size = max(1, max_batch_size)

            # 2. 考虑GPU内存限制（如果有CUDA）
            if torch.cuda.is_available():
                gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (
                    1024**3
                )
                gpu_batch_size = int(
                    gpu_memory_gb * 0.7 / total_per_sample_gb
                )  # 使用70%GPU内存
                batch_size = min(batch_size, gpu_batch_size)
                logger.info(f"GPU内存限制下的batch_size: {gpu_batch_size}")

            # 3. 考虑训练稳定性（不能太大）
            batch_size = min(batch_size, 16)  # 最大16

            # 4. 考虑数据加载效率（最好是2的幂）
            batch_size = 2 ** int(np.log2(batch_size))

            logger.info(f"最终计算的batch_size: {batch_size}")
            logger.info(
                f"预计内存使用: {total_per_sample_gb * batch_size:.2f}GB / {max_memory_gb:.1f}GB"
            )

            return batch_size

        except Exception as e:
            logger.error(f"内存感知的batch_size计算失败: {e}，使用默认batch_size")
            return 2  # 保守默认值

    def calculate_dynamic_pool_operations(
        self, patch_size: List[int], spacing: List[float], target_spacing: List[float]
    ) -> List[int]:
        """基于输入尺寸和目标间距动态计算池化操作"""
        logger.info("开始动态计算池化操作...")

        try:
            # 计算相对间距（考虑各向异性）
            relative_spacing = []
            for ps, s, ts in zip(patch_size, spacing, target_spacing):
                relative_resolution = s / ts  # 相对分辨率
                relative_spacing.append(relative_resolution)

            logger.info(f"相对间距: {relative_spacing}")
            logger.info(f"原始patch尺寸: {patch_size}")

            # 动态池化策略
            pool_operations = []
            current_size = patch_size.copy()

            # 基于nnUNet经验规则：
            # 1. 每个维度至少保留4个像素
            # 2. 考虑各向异性间距
            # 3. 考虑内存效率

            for level in range(6):  # 最多6层池化
                can_pool = []
                pool_factors = []

                for i, (current_dim, rel_space) in enumerate(
                    zip(current_size, relative_spacing)
                ):
                    # 检查是否可以池化
                    if current_dim >= 8:  # 池化后至少保留4个像素（假设池化因子为2）
                        # 考虑各向异性：间距大的方向优先池化
                        priority = rel_space * (
                            current_dim / patch_size[i]
                        )  # 间距越大，优先级越高
                        can_pool.append(True)
                        pool_factors.append(priority)
                    else:
                        can_pool.append(False)
                        pool_factors.append(0)

                # 如果没有维度可以池化，停止
                if not any(can_pool):
                    logger.info(f"在第{level}层停止池化，无法继续")
                    break

                # 选择池化维度（最多3个，优先级排序）
                pool_dims = []
                sorted_indices = sorted(
                    range(len(pool_factors)),
                    key=lambda i: pool_factors[i],
                    reverse=True,
                )

                for idx in sorted_indices:
                    if can_pool[idx] and len(pool_dims) < 3:  # 最多3个维度同时池化
                        pool_dims.append(idx)

                # 记录本层的池化操作
                layer_pool = [0, 0, 0]  # Z, Y, X
                for dim in pool_dims:
                    layer_pool[dim] = 2  # 池化因子为2

                pool_operations.append(layer_pool)

                # 更新当前尺寸
                for i in range(3):
                    if layer_pool[i] > 0:
                        current_size[i] = current_size[i] // layer_pool[i]

                logger.info(f"池化层{level}: {layer_pool} -> 当前尺寸: {current_size}")

            # 确保至少有最小数量的池化操作
            if len(pool_operations) < 4:
                logger.warning(
                    f"池化层数较少({len(pool_operations)})，考虑调整patch尺寸"
                )

            logger.info(f"动态计算的池化操作: {pool_operations}")
            logger.info(f"总池化层数: {len(pool_operations)}")

            return pool_operations

        except Exception as e:
            logger.error(f"动态池化操作计算失败: {e}，使用默认池化")
            # 默认池化操作（类似nnUNet默认行为）
            return [[2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]]

    def calculate_cascade_training_decision(
        self,
        crop_stats: Dict,
        spacing_stats: Dict,
        patch_size: List[int],
        pool_operations: List[List[int]],
    ) -> Dict:
        """基于数据集特征判断是否启用级联训练"""
        logger.info("开始级联训练决策分析...")

        try:
            cascade_config = {
                "use_cascade": False,
                "reasons": [],
                "cascade_stages": 1,
                "stage_configs": [],
            }

            # 增强健壮性检查
            if not crop_stats or crop_stats.get("sample_count", 0) == 0:
                logger.warning("缺少统计数据，不启用级联")
                cascade_config["reasons"].append("缺少统计数据")
                return cascade_config

            # 检查是否有有效的数据
            if not crop_stats.get("sizes") or not crop_stats.get("shapes"):
                logger.warning("统计数据中缺少尺寸数据，不启用级联")
                cascade_config["reasons"].append("缺少尺寸数据")
                return cascade_config

            # 1. 大图像尺寸检查
            sizes = np.array(crop_stats["sizes"])
            avg_size = np.mean(sizes, axis=0)
            max_size = np.max(sizes, axis=0)

            size_threshold = [128, 256, 256]  # ZYX阈值
            large_image_ratio = np.sum(np.any(sizes > size_threshold, axis=1)) / len(
                sizes
            )

            if large_image_ratio > 0.3:  # 30%以上的图像较大
                cascade_config["use_cascade"] = True
                cascade_config["reasons"].append(
                    f"大图像比例高({large_image_ratio:.1%})"
                )

            # 2. 高分辨率检查
            if (
                spacing_stats
                and spacing_stats.get("sample_count", 0) > 0
                and spacing_stats.get("spacings")
            ):
                spacings = np.array(spacing_stats["spacings"])
                avg_spacing = np.mean(spacings, axis=0)

                # 高分辨率标准：间距小于1mm
                high_res_ratio = np.sum(np.any(spacings < 1.0, axis=1)) / len(spacings)
                if high_res_ratio > 0.5:
                    cascade_config["use_cascade"] = True
                    cascade_config["reasons"].append(
                        f"高分辨率比例高({high_res_ratio:.1%})"
                    )

            # 3. 内存需求检查
            estimated_memory_gb = self._estimate_total_memory_usage(
                patch_size, pool_operations
            )
            if estimated_memory_gb > 4.0:  # 超过4GB
                cascade_config["use_cascade"] = True
                cascade_config["reasons"].append(
                    f"预估内存需求高({estimated_memory_gb:.1f}GB)"
                )

            # 4. Patch尺寸与图像尺寸比例检查
            size_ratios = []
            for i in range(3):
                if max_size[i] > 0:
                    ratio = patch_size[i] / max_size[i]
                    size_ratios.append(ratio)

            if size_ratios:  # 确保有有效的比例数据
                avg_size_ratio = np.mean(size_ratios)
                if avg_size_ratio < 0.5:  # Patch相对于图像太小
                    cascade_config["use_cascade"] = True
                    cascade_config["reasons"].append(
                        f"Patch尺寸相对较小({avg_size_ratio:.1%})"
                    )

            # 配置级联阶段
            if cascade_config["use_cascade"]:
                cascade_config["cascade_stages"] = 2

                # 第一阶段：低分辨率
                stage1_config = {
                    "stage": 1,
                    "target_spacing": [2.0, 2.0, 2.0],  # 较粗的间距
                    "patch_size": [min(s * 2, 256) for s in patch_size],  # 较大的patch
                    "batch_size": 4,  # 较大的batch
                    "purpose": "coarse_segmentation",
                }

                # 第二阶段：高分辨率（原始分辨率）
                target_spacing = (
                    spacing_stats.get("target_spacing", [1.0, 1.0, 1.0])
                    if spacing_stats
                    else [1.0, 1.0, 1.0]
                )
                stage2_config = {
                    "stage": 2,
                    "target_spacing": target_spacing,
                    "patch_size": patch_size,  # 原始patch
                    "batch_size": 2,  # 较小的batch
                    "purpose": "fine_segmentation",
                }

                cascade_config["stage_configs"] = [stage1_config, stage2_config]

            logger.info(f"级联训练决策: {cascade_config['use_cascade']}")
            logger.info(f"原因: {'; '.join(cascade_config['reasons'])}")
            if cascade_config["use_cascade"]:
                logger.info(f"级联阶段数: {cascade_config['cascade_stages']}")

            return cascade_config

        except Exception as e:
            logger.error(f"级联训练决策失败: {e}，不启用级联")
            return {
                "use_cascade": False,
                "reasons": ["决策过程出错"],
                "cascade_stages": 1,
                "stage_configs": [],
            }

    def save_plans_as_pkl(self, plans: Dict, output_dir: str) -> str:
        """将plans保存为标准的nnUNetPlansv2.1_plans_3D.pkl文件"""
        logger.info("开始生成PKL格式的plans文件...")

        try:
            # 确保输出目录存在
            os.makedirs(output_dir, exist_ok=True)

            # 生成PKL文件名（遵循nnUNet标准命名）
            pkl_filename = f"nnUNetPlansv2.1_plans_3D.pkl"
            pkl_path = os.path.join(output_dir, pkl_filename)

            # 生成对应的JSON备份文件名
            json_filename = f"nnUNetPlansv2.1_plans_3D.json"
            json_path = os.path.join(output_dir, json_filename)

            # 创建标准的nnUNet plans结构
            standard_plans = {
                "name": "nnUNetPlansv2.1",
                "description": f"Generated by Zig-RiR for task {self.task_id}",
                "task_name": f"Task{self.task_id}_LIDC",
                "task_id": self.task_id,
                "created_at": datetime.now().isoformat(),
                "generator_version": "2.1",
                # 预处理信息
                "preprocessing": {
                    "spacing": plans.get("target_spacing", [1.0, 1.0, 1.0]),
                    "normalization": {
                        "method": "z_score",
                        "clip_range": [-1000, 1000],  # CT图像的典型范围
                    },
                    "resampling_order": 1,  # 线性插值
                    "crop_to_nonzero": True,
                },
                # 网络架构信息
                "architecture": {
                    "network_class": "Generic_UNet",
                    "base_num_features": plans.get("base_num_features", 32),
                    "max_num_features": 512,
                    "num_pool_per_axis": plans.get("num_pool_per_axis", [5, 5, 5]),
                    "pool_op_kernel_sizes": plans.get(
                        "pool_op_kernel_sizes",
                        [[2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                    ),
                    "conv_kernel_sizes": plans.get(
                        "conv_kernel_sizes",
                        [
                            [3, 3, 3],
                            [3, 3, 3],
                            [3, 3, 3],
                            [3, 3, 3],
                            [3, 3, 3],
                            [3, 3, 3],
                        ],
                    ),
                    "unet_class": "plain",
                    "unet_kwargs": {
                        "conv_op": "nn.Conv3d",
                        "norm_op": "nn.InstanceNorm3d",
                        "norm_op_kwargs": {"eps": 1e-5, "affine": True},
                        "dropout_op": "nn.Dropout3d",
                        "dropout_op_kwargs": {"p": 0, "inplace": True},
                        "net_nonlin": "nn.LeakyReLU",
                        "net_nonlin_kwargs": {"negative_slope": 1e-2, "inplace": True},
                    },
                },
                # 训练参数
                "training": {
                    "batch_size": plans.get("batch_size", 2),
                    "patch_size": plans.get("target_size", [48, 192, 192]),
                    "num_epochs": plans.get("num_epochs", 1000),
                    "initial_lr": plans.get("initial_lr", 1e-2),
                    "lr_scheduler": "poly",
                    "lr_scheduler_kwargs": {"power": 0.9},
                    "optimizer": "SGD",
                    "optimizer_kwargs": {
                        "momentum": 0.99,
                        "nesterov": True,
                        "weight_decay": 3e-5,
                    },
                    "early_stopping": {
                        "enabled": True,
                        "patience": 50,
                        "min_epochs": 200,
                    },
                    "data_augmentation": {
                        "enabled": True,
                        "rotation_range": [-15, 15],
                        "scale_range": [0.85, 1.25],
                        "elastic_deformation": {
                            "alpha": [0.0, 200.0],
                            "sigma": [15.0, 25.0],
                        },
                        "mirror_axes": [0, 1, 2],
                    },
                },
                # 推理参数
                "inference": {
                    "patch_size": plans.get("target_size", [48, 192, 192]),
                    "patch_overlap": [0.5, 0.5, 0.5],  # 50%重叠
                    "blend_mode": "gaussian",
                    "tta": {"enabled": True, "axes": [0, 1, 2]},  # 测试时增强
                    "use_mirroring": True,
                    "mirror_axes": [0, 1, 2],
                },
                # 数据集信息
                "dataset": {
                    "num_modalities": plans.get("num_modalities", 1),
                    "modalities": plans.get("modalities", {"0": "CT"}),
                    "num_classes": plans.get("num_classes", 2),
                    "classes": plans.get("classes", {"0": "background", "1": "lesion"}),
                    "intensity_properties": {
                        "0": {  # CT模态
                            "mean": -200.0,  # 典型CT值
                            "std": 400.0,
                            "min": -1000.0,
                            "max": 1000.0,
                            "percentile_00_5": -1000.0,
                            "percentile_99_5": 1000.0,
                        }
                    },
                },
                # 统计信息（用于记录和调试）
                "statistics": {
                    "crop_stats": plans.get("crop_stats", {}),
                    "spacing_stats": plans.get("spacing_stats", {}),
                    "intelligent_patch_size": plans.get("intelligent_patch_size", None),
                    "memory_aware_batch_size": plans.get(
                        "memory_aware_batch_size", None
                    ),
                    "cascade_config": plans.get("cascade_config", {}),
                    "pool_operations": plans.get("pool_operations", []),
                },
                # 兼容性信息
                "compatibility": {
                    "nnunet_version": "2.1",
                    "python_version": "3.8+",
                    "torch_version": "1.10+",
                    "generated_by": "Zig-RiR nnUNetPlanner",
                    "windows_compatible": True,
                },
            }

            # 保存为PKL文件（使用二进制模式）
            logger.info(f"保存PKL文件: {pkl_path}")
            with open(pkl_path, "wb") as f:
                pickle.dump(standard_plans, f, protocol=pickle.HIGHEST_PROTOCOL)

            # 保存为JSON备份文件（人类可读）
            logger.info(f"保存JSON备份: {json_path}")
            with open(json_path, "w", encoding="utf-8") as f:
                # 处理datetime对象，使其可JSON序列化
                json_plans = self._make_json_serializable(standard_plans)
                json.dump(json_plans, f, indent=2, ensure_ascii=False)

            logger.info(f"Plans文件生成完成:")
            logger.info(f"  PKL文件: {pkl_path}")
            logger.info(f"  JSON备份: {json_path}")
            logger.info(f"  Patch尺寸: {standard_plans['training']['patch_size']}")
            logger.info(f"  Batch大小: {standard_plans['training']['batch_size']}")
            logger.info(
                f"  池化操作: {len(standard_plans['architecture']['pool_op_kernel_sizes'])}层"
            )

            return pkl_path

        except Exception as e:
            logger.error(f"生成PKL文件失败: {e}")
            raise

    def force_memory_cleanup(self, stage: str = "general"):
        """强制内存清理和垃圾回收"""
        logger.info(f"执行内存清理 - 阶段: {stage}")

        try:
            # 1. Python垃圾回收
            gc.collect()

            # 2. 如果有PyTorch，清理CUDA缓存
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()  # 确保清理完成

                # 获取CUDA内存信息
                cuda_memory_allocated = torch.cuda.memory_allocated() / (1024**3)  # GB
                cuda_memory_cached = torch.cuda.memory_reserved() / (1024**3)  # GB

                logger.info(
                    f"CUDA内存清理后: 已分配={cuda_memory_allocated:.2f}GB, 缓存={cuda_memory_cached:.2f}GB"
                )

            # 3. 系统内存信息
            memory_info = psutil.virtual_memory()
            memory_percent = memory_info.percent
            available_gb = memory_info.available / (1024**3)

            logger.info(
                f"系统内存清理后: 使用率={memory_percent:.1f}%, 可用={available_gb:.2f}GB"
            )

            # 4. 如果内存使用率过高，执行更激进的清理
            if memory_percent > 85:
                logger.warning(f"内存使用率过高({memory_percent:.1f}%)，执行激进清理")

                # 强制运行多次垃圾回收
                for i in range(3):
                    gc.collect()
                    time.sleep(0.1)  # 短暂暂停

                # 再次检查内存状态
                memory_info = psutil.virtual_memory()
                logger.info(f"激进清理后内存使用率: {memory_info.percent:.1f}%")

            # 5. 记录清理结果
            logger.info(f"内存清理完成 - 阶段: {stage}")

        except Exception as e:
            logger.error(f"内存清理失败: {e}")

    def preprocess_image_with_memory_management(
        self, image_path: str, label_path: str = None
    ) -> Dict:
        """带内存管理的图像预处理"""
        logger.info(f"开始预处理: {os.path.basename(image_path)}")

        try:
            # 预处理前检查内存
            self._check_memory_usage("preprocess_start")

            # 执行预处理
            result = self.preprocess_image(image_path, label_path)

            # 立即清理内存
            self.force_memory_cleanup("after_preprocess")

            return result

        except Exception as e:
            logger.error(f"预处理失败: {e}")
            # 即使失败也要清理内存
            self.force_memory_cleanup("after_preprocess_error")
            raise

    def optimize_large_memory_processing(self):
        """优化大内存处理配置"""
        logger.info("开始优化大内存处理配置...")

        try:
            # 1. 检查系统内存
            memory_info = psutil.virtual_memory()
            total_memory_gb = memory_info.total / (1024**3)
            available_memory_gb = memory_info.available / (1024**3)

            logger.info(
                f"系统内存: 总计={total_memory_gb:.1f}GB, 可用={available_memory_gb:.1f}GB"
            )

            # 2. 动态配置内存阈值
            if total_memory_gb >= 16:
                # 高内存系统配置
                self.max_memory_threshold_gb = 12.0  # 最大12GB
                self.safe_memory_threshold_gb = 10.0  # 安全10GB
                self.large_memory_threshold_gb = 6.0  # 大内存6GB
                logger.info("配置为高内存系统(>=16GB)")

            elif total_memory_gb >= 8:
                # 中等内存系统配置
                self.max_memory_threshold_gb = 6.0  # 最大6GB
                self.safe_memory_threshold_gb = 5.0  # 安全5GB
                self.large_memory_threshold_gb = 3.0  # 大内存3GB
                logger.info("配置为中等内存系统(>=8GB)")

            else:
                # 低内存系统配置
                self.max_memory_threshold_gb = 4.0  # 最大4GB
                self.safe_memory_threshold_gb = 3.0  # 安全3GB
                self.large_memory_threshold_gb = 2.0  # 大内存2GB
                logger.warning("配置为低内存系统(<8GB)，性能可能受限")

            # 3. 配置数据处理参数
            self.memory_config = {
                "max_memory_gb": self.max_memory_threshold_gb,
                "safe_memory_gb": self.safe_memory_threshold_gb,
                "large_memory_gb": self.large_memory_threshold_gb,
                "chunk_size": min(
                    50, max(10, int(available_memory_gb * 2))
                ),  # 动态块大小
                "preload_factor": 0.8,  # 预加载因子
                "cleanup_interval": 5,  # 清理间隔（文件数）
                "emergency_cleanup_threshold": 0.9,  # 紧急清理阈值
                "gc_threshold": 0.8,  # 垃圾回收阈值
            }

            # 4. 配置PyTorch内存管理（如果有）
            if TORCH_AVAILABLE and torch.cuda.is_available():
                gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (
                    1024**3
                )

                # 设置PyTorch内存分配策略
                torch.cuda.empty_cache()

                # 配置内存分配器
                if gpu_memory_gb >= 8:
                    torch.cuda.set_per_process_memory_fraction(0.8)  # 使用80%GPU内存
                    logger.info(
                        f"配置GPU内存使用: {gpu_memory_gb:.1f}GB * 80% = {gpu_memory_gb * 0.8:.1f}GB"
                    )
                else:
                    torch.cuda.set_per_process_memory_fraction(0.7)  # 使用70%GPU内存
                    logger.info(
                        f"配置GPU内存使用: {gpu_memory_gb:.1f}GB * 70% = {gpu_memory_gb * 0.7:.1f}GB"
                    )
            else:
                logger.info("PyTorch不可用，跳过GPU内存配置")

            # 5. 配置Python垃圾回收
            gc.set_threshold(700, 10, 10)  # 更激进的垃圾回收

            # 6. 配置系统级优化
            try:
                # 尝试增加进程内存限制（Windows）
                import resource

                # 设置内存限制为可用内存的90%
                memory_limit = int(
                    available_memory_gb * 0.9 * 1024 * 1024 * 1024
                )  # 字节
                resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
                logger.info(f"设置进程内存限制: {memory_limit / (1024**3):.1f}GB")
            except (ImportError, OSError, AttributeError):
                # Windows系统可能没有resource模块，跳过
                logger.info("系统内存限制设置跳过（非Unix系统）")

            # 7. 记录最终配置
            logger.info("大内存处理配置完成:")
            logger.info(f"  最大内存阈值: {self.memory_config['max_memory_gb']}GB")
            logger.info(f"  安全内存阈值: {self.memory_config['safe_memory_gb']}GB")
            logger.info(f"  大内存阈值: {self.memory_config['large_memory_gb']}GB")
            logger.info(f"  块大小: {self.memory_config['chunk_size']}个文件")
            logger.info(f"  清理间隔: 每{self.memory_config['cleanup_interval']}个文件")

            return self.memory_config

        except Exception as e:
            logger.error(f"大内存处理配置失败: {e}")
            # 使用保守的默认配置
            self.memory_config = {
                "max_memory_gb": 3.0,
                "safe_memory_gb": 2.5,
                "large_memory_gb": 2.0,
                "chunk_size": 10,
                "preload_factor": 0.6,
                "cleanup_interval": 3,
                "emergency_cleanup_threshold": 0.85,
                "gc_threshold": 0.75,
            }
            return self.memory_config

    def _check_memory_usage(self, context: str):
        """检查内存使用情况"""
        try:
            memory_info = psutil.virtual_memory()
            memory_percent = memory_info.percent
            available_gb = memory_info.available / (1024**3)
            used_gb = memory_info.used / (1024**3)

            logger.info(
                f"内存检查 [{context}]: 使用率={memory_percent:.1f}%, 已用={used_gb:.2f}GB, 可用={available_gb:.2f}GB"
            )

            # 内存警告和处理
            if memory_percent > 90:
                logger.error(f"内存使用率极高({memory_percent:.1f}%)，可能即将溢出")
                self.force_memory_cleanup("emergency_cleanup")

                # 检查清理后的状态
                memory_info = psutil.virtual_memory()
                if memory_info.percent > 85:
                    raise MemoryError(
                        f"内存使用率过高({memory_info.percent:.1f}%)，无法继续处理"
                    )

            elif memory_percent > 80:
                logger.warning(f"内存使用率较高({memory_percent:.1f}%)，建议清理")
                self.force_memory_cleanup("warning_cleanup")

            elif memory_percent > 70:
                logger.info(f"内存使用率正常({memory_percent:.1f}%)")

            # CUDA内存检查（如果有）
            if TORCH_AVAILABLE and torch.cuda.is_available():
                cuda_allocated = torch.cuda.memory_allocated() / (1024**3)
                cuda_cached = torch.cuda.memory_reserved() / (1024**3)

                if cuda_cached > 2.0:  # 如果CUDA缓存超过2GB
                    logger.info(
                        f"CUDA内存: 已分配={cuda_allocated:.2f}GB, 缓存={cuda_cached:.2f}GB"
                    )
                    torch.cuda.empty_cache()
            else:
                logger.info("PyTorch不可用，跳过CUDA内存检查")

        except Exception as e:
            logger.error(f"内存检查失败: {e}")

    def _make_json_serializable(self, obj):
        """将对象转换为JSON可序列化格式"""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, datetime):
            return obj.isoformat()
        else:
            return obj

    def _estimate_total_memory_usage(
        self, patch_size: List[int], pool_operations: List[List[int]]
    ) -> float:
        """估算总内存使用量（GB）"""
        try:
            # 简化的内存估算
            base_memory = 1.0  # 基础1GB

            # Patch尺寸因子
            patch_volume = patch_size[0] * patch_size[1] * patch_size[2]
            patch_factor = patch_volume / (128 * 128 * 128)  # 相对基准

            # 池化层数因子
            pool_factor = len(pool_operations) / 5.0  # 相对5层基准

            total_memory = base_memory * patch_factor * pool_factor * 2.0  # 2倍安全系数

            return total_memory

        except Exception:
            return 2.0  # 默认2GB

    def _validate_patch_size(
        self, patch_size: List[int], shape_percentiles: np.ndarray
    ):
        """验证patch尺寸的合理性"""
        coverage_ratios = []
        for i, (patch_dim, shape_dims) in enumerate(
            zip(patch_size, shape_percentiles.T)
        ):
            # 计算patch能覆盖的数据比例
            min_shape, max_shape = shape_dims[0], shape_dims[-1]  # 10%和90%百分位数
            if max_shape > 0:
                coverage = min(patch_dim / max_shape, 1.0) * 100
                coverage_ratios.append(coverage)

                logger.info(
                    f"  {'ZYX'[i]}轴: patch={patch_dim}, 数据范围=[{min_shape:.0f}, {max_shape:.0f}], 覆盖率={coverage:.1f}%"
                )

        avg_coverage = np.mean(coverage_ratios)
        if avg_coverage < 70:
            logger.warning(f"平均覆盖率较低 ({avg_coverage:.1f}%)，考虑增大patch尺寸")
        elif avg_coverage > 95:
            logger.info(f"平均覆盖率很高 ({avg_coverage:.1f}%)，patch尺寸设置合理")

    def calculate_target_size_and_spacing(
        self, spacing_stats: Dict
    ) -> Tuple[List[int], List[float]]:
        """计算目标尺寸和间距"""
        logger.info("计算目标尺寸和间距...")

        # 使用预定义的目标值
        target_spacing = self.target_spacing
        target_size = self.target_size

        logger.info(f"确定目标间距: {target_spacing}")
        logger.info(f"确定目标尺寸: {target_size}")

        return target_size, target_spacing

    def create_plans_file(
        self,
        dataset_info: Dict,
        spacing_stats: Dict,
        target_size: List[int],
        target_spacing: List[float],
    ) -> Path:
        """创建nnUNet规划文件"""
        logger.info("创建nnUNet规划文件...")

        # 安全获取统计信息，防止NoneType错误
        spacing_stats_safe = spacing_stats or {}
        spacing_stats_data = spacing_stats_safe.get("spacing_stats", {})
        size_stats_data = spacing_stats_safe.get("size_stats", {})

        # 增强安全性检查，确保所有必需的键都存在
        spacing_stats_final = spacing_stats_data if spacing_stats_data else {}
        size_stats_final = size_stats_data if size_stats_data else {}

        plans = {
            "task_name": dataset_info.get("name", f"Task{self.task_id}"),
            "task_id": self.task_id,
            "modalities": dataset_info.get("modality", {}),
            "labels": dataset_info.get("labels", {}),
            "target_spacing": target_spacing,
            "target_size": target_size,
            "spacing_stats": spacing_stats_final,
            "size_stats": size_stats_final,
            "dataset_info": {
                "num_training": len(dataset_info.get("training", [])),
                "num_validation": len(dataset_info.get("validation", [])),
                "num_test": len(dataset_info.get("test", [])),
            },
            "preprocessing": {
                "resampling": {"method": "linear", "spacing": target_spacing},
                "cropping": {
                    "method": "center_crop",
                    "size": target_size,
                    "background_threshold": 0,
                },
                "normalization": {"method": "z_score", "clip_range": [-1000, 1000]},
            },
            "network_architecture": {
                "3D": {
                    "base_num_features": 32,
                    "max_num_features": 512,
                    "num_pool_per_axis": [5, 5, 5],
                    "conv_per_stage": 2,
                    "dropout": 0.0,
                }
            },
            "training": {
                "batch_size": 2,
                "num_epochs": 1000,
                "learning_rate": 1e-3,
                "weight_decay": 3e-5,
                "validation_frequency": 50,
            },
        }

        # 保存规划文件
        plans_dir = self.data_dir / "nnUNet_plans"
        plans_dir.mkdir(exist_ok=True)

        plans_file = plans_dir / f"nnUNetPlans_plans_3D_task{self.task_id}.json"

        with open(plans_file, "w", encoding="utf-8") as f:
            json.dump(plans, f, indent=2, ensure_ascii=False)

        logger.info(f"规划文件已保存: {plans_file}")
        return plans_file

    def preprocess_image(
        self,
        image_path: Path,
        label_path: Path,
        target_spacing: List[float],
        target_size: List[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """预处理单个图像和标签"""
        try:
            # 加载图像 - 处理.npz格式
            if str(image_path).endswith(".npz"):
                # 加载.npz文件（裁剪后的数据）
                image_data = np.load(str(image_path))["data"]
                label_data = np.load(str(label_path))["seg"]

                # 从对应的.pkl文件加载间距信息
                pkl_path = str(image_path).replace(".npz", ".pkl")
                try:
                    with open(pkl_path, "rb") as f:
                        pkl_data = pickle.load(f)
                    original_spacing = pkl_data.get(
                        "spacing_after_cropping", [1.0, 1.0, 1.0]
                    )
                except Exception as pkl_error:
                    logger.warning(
                        f"无法加载pkl文件 {pkl_path}: {pkl_error}, 使用默认间距"
                    )
                    original_spacing = [1.0, 1.0, 1.0]
            else:
                # 加载NIfTI文件
                image_nii = nib.load(str(image_path))
                label_nii = nib.load(str(label_path))

                image_data = image_nii.get_fdata()
                label_data = label_nii.get_fdata()

                original_spacing = image_nii.header.get_zooms()[:3]

            logger.info(
                f"处理 {image_path.name} - 原始形状: {image_data.shape}, 原始间距: {original_spacing}"
            )

            # 1. 重采样到目标间距
            if not np.allclose(original_spacing, target_spacing, rtol=1e-3):
                zoom_factors = [
                    orig / new for orig, new in zip(original_spacing, target_spacing)
                ]

                image_data = ndimage.zoom(image_data, zoom_factors, order=1)  # 线性插值
                label_data = ndimage.zoom(
                    label_data, zoom_factors, order=0
                )  # 最近邻插值

            # 2. 裁剪到目标尺寸
            current_shape = image_data.shape

            # 计算裁剪的起始和结束位置
            start_z = max(0, (current_shape[0] - target_size[0]) // 2)
            start_y = max(0, (current_shape[1] - target_size[1]) // 2)
            start_x = max(0, (current_shape[2] - target_size[2]) // 2)

            end_z = min(current_shape[0], start_z + target_size[0])
            end_y = min(current_shape[1], start_y + target_size[1])
            end_x = min(current_shape[2], start_x + target_size[2])

            # 裁剪
            image_cropped = image_data[start_z:end_z, start_y:end_y, start_x:end_x]
            label_cropped = label_data[start_z:end_z, start_y:end_y, start_x:end_x]

            # 3. 如果尺寸不足，进行填充
            pad_z = max(0, target_size[0] - image_cropped.shape[0])
            pad_y = max(0, target_size[1] - image_cropped.shape[1])
            pad_x = max(0, target_size[2] - image_cropped.shape[2])

            if pad_z > 0 or pad_y > 0 or pad_x > 0:
                pad_width = [
                    (pad_z // 2, pad_z - pad_z // 2),
                    (pad_y // 2, pad_y - pad_y // 2),
                    (pad_x // 2, pad_x - pad_x // 2),
                ]

                image_cropped = np.pad(
                    image_cropped,
                    pad_width,
                    mode="constant",
                    constant_values=np.min(image_cropped),
                )
                label_cropped = np.pad(
                    label_cropped, pad_width, mode="constant", constant_values=0
                )

            # 4. 归一化
            image_normalized = self.normalize_image(image_cropped)

            logger.info(f"处理后形状: {image_normalized.shape}")

            return image_normalized, label_cropped

        except Exception as e:
            logger.error(f"预处理失败 {image_path}: {e}")
            raise

    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """图像归一化"""
        img = image.astype(np.float32)

        # 如果是原始CT范围（很大），使用稳健的百分位剪裁与标准化，避免常数化
        if img.max() > 4000:
            p_low, p_high = np.percentile(img, [0.5, 99.5])
            if p_high <= p_low:
                # 极端情况，退化为简单中心化
                mean = float(np.mean(img))
                return img - mean
            img = np.clip(img, p_low, p_high)
            mean = float(np.mean(img))
            std = float(np.std(img))
            if std > 0:
                return (img - mean) / std
            else:
                return img - mean
        else:
            # 认为是HU单位，按典型范围剪裁后做Z-score
            img = np.clip(img, -1000, 1000)
            mean = float(np.mean(img))
            std = float(np.std(img))
            if std > 0:
                return (img - mean) / std
            else:
                return img - mean

    def preprocess_dataset(
        self, dataset_info: Dict, target_spacing: List[float], target_size: List[int]
    ) -> Path:
        """预处理整个数据集"""
        logger.info("开始预处理数据集...")

        # 创建输出目录
        preprocessed_dir = self.data_dir / "nnUNet_preprocessed"
        preprocessed_dir.mkdir(exist_ok=True)

        task_dir = preprocessed_dir / f"Task{self.task_id:03d}_LungLIDC"
        task_dir.mkdir(exist_ok=True)

        # 创建子目录
        (task_dir / "imagesTr").mkdir(exist_ok=True)
        (task_dir / "labelsTr").mkdir(exist_ok=True)
        (task_dir / "imagesVal").mkdir(exist_ok=True)
        (task_dir / "labelsVal").mkdir(exist_ok=True)
        
        # 创建cropped_data目录用于保存.npz和.pkl文件
        cropped_data_dir = task_dir / "cropped_data"
        cropped_data_dir.mkdir(exist_ok=True)

        processed_count = 0
        failed_count = 0

        # 处理训练数据
        training_samples = dataset_info.get("training", [])
        for i, sample in enumerate(training_samples):
            image_path = self.nnunet_data_dir / sample["image"]
            label_path = self.nnunet_data_dir / sample["label"]

            if not image_path.exists() or not label_path.exists():
                logger.warning(f"文件不存在: {image_path} 或 {label_path}")
                failed_count += 1
                continue

            try:
                # 预处理
                image_processed, label_processed = self.preprocess_image(
                    image_path, label_path, target_spacing, target_size
                )

                # 保存处理后的数据
                output_image_path = task_dir / "imagesTr" / f"lidc_{i:03d}.nii.gz"
                output_label_path = task_dir / "labelsTr" / f"lidc_{i:03d}.nii.gz"

                # 创建新的NIfTI图像
                image_nii = nib.Nifti1Image(image_processed, np.eye(4))
                label_nii = nib.Nifti1Image(label_processed.astype(np.uint8), np.eye(4))

                # 设置间距信息
                image_nii.header.set_zooms(target_spacing)
                label_nii.header.set_zooms(target_spacing)

                # 保存NIfTI格式
                nib.save(image_nii, str(output_image_path))
                nib.save(label_nii, str(output_label_path))
                
                # 保存.npz格式和对应的.pkl文件
                case_id = f"lidc_{i:03d}"
                npz_path = cropped_data_dir / f"{case_id}.npz"
                pkl_path = cropped_data_dir / f"{case_id}.pkl"
                
                # 保存为.npz文件（包含数据和分割）
                np.savez_compressed(
                    str(npz_path),
                    data=image_processed.astype(np.float32),
                    seg=label_processed.astype(np.uint8)
                )
                
                # 保存对应的.pkl文件（包含元数据）
                pkl_data = {
                    'original_shape': image_processed.shape,
                    'crop_shape': image_processed.shape,
                    'spacing': target_spacing,
                    'spacing_after_cropping': target_spacing,
                    'class_locations': self._extract_class_locations(label_processed),
                    'case_id': case_id,
                    'preprocessing_info': {
                        'target_size': target_size,
                        'target_spacing': target_spacing,
                        'normalized': True
                    }
                }
                
                with open(pkl_path, 'wb') as f:
                    pickle.dump(pkl_data, f)

                processed_count += 1
                logger.info(
                    f"已处理训练数据 {processed_count}/{len(training_samples)}: {output_image_path.name}"
                )

            except Exception as e:
                logger.error(f"处理失败 {image_path}: {e}")
                failed_count += 1

        # 处理验证数据（如果有）
        validation_samples = dataset_info.get("validation", [])
        if validation_samples:
            logger.info("开始处理验证集数据...")
            for i, sample in enumerate(validation_samples):
                image_path = self.nnunet_data_dir / sample["image"]
                label_path = self.nnunet_data_dir / sample["label"]

                if not image_path.exists() or not label_path.exists():
                    logger.warning(f"验证集文件不存在: {image_path} 或 {label_path}")
                    failed_count += 1
                    continue

                try:
                    # 预处理
                    image_processed, label_processed = self.preprocess_image(
                        image_path, label_path, target_spacing, target_size
                    )

                    # 保存处理后的验证数据
                    output_image_path = (
                        task_dir / "imagesVal" / f"lidc_val_{i:03d}.nii.gz"
                    )
                    output_label_path = (
                        task_dir / "labelsVal" / f"lidc_val_{i:03d}.nii.gz"
                    )

                    # 创建新的NIfTI图像
                    image_nii = nib.Nifti1Image(image_processed, np.eye(4))
                    label_nii = nib.Nifti1Image(
                        label_processed.astype(np.uint8), np.eye(4)
                    )

                    # 设置间距信息
                    image_nii.header.set_zooms(target_spacing)
                    label_nii.header.set_zooms(target_spacing)

                    # 保存NIfTI格式
                    nib.save(image_nii, str(output_image_path))
                    nib.save(label_nii, str(output_label_path))
                    
                    # 保存.npz格式和对应的.pkl文件
                    case_id = f"lidc_val_{i:03d}"
                    npz_path = cropped_data_dir / f"{case_id}.npz"
                    pkl_path = cropped_data_dir / f"{case_id}.pkl"
                    
                    # 保存为.npz文件（包含数据和分割）
                    np.savez_compressed(
                        str(npz_path),
                        data=image_processed.astype(np.float32),
                        seg=label_processed.astype(np.uint8)
                    )
                    
                    # 保存对应的.pkl文件（包含元数据）
                    pkl_data = {
                        'original_shape': image_processed.shape,
                        'crop_shape': image_processed.shape,
                        'spacing': target_spacing,
                        'spacing_after_cropping': target_spacing,
                        'class_locations': self._extract_class_locations(label_processed),
                        'case_id': case_id,
                        'preprocessing_info': {
                            'target_size': target_size,
                            'target_spacing': target_spacing,
                            'normalized': True
                        }
                    }
                    
                    with open(pkl_path, 'wb') as f:
                        pickle.dump(pkl_data, f)

                    processed_count += 1
                    logger.info(
                        f"已处理验证数据 {i+1}/{len(validation_samples)}: {output_image_path.name}"
                    )

                except Exception as e:
                    logger.error(f"验证集处理失败 {image_path}: {e}")
                    failed_count += 1

        logger.info(f"预处理完成 - 成功: {processed_count}, 失败: {failed_count}")

        # 创建预处理信息文件
        preprocessing_info = {
            "task_id": self.task_id,
            "target_spacing": target_spacing,
            "target_size": target_size,
            "training_samples": len(training_samples),
            "validation_samples": len(validation_samples),
            "processed_samples": processed_count,
            "failed_samples": failed_count,
            "preprocessing_date": str(np.datetime64("today")),
        }

        info_file = task_dir / "preprocessing_info.json"
        with open(info_file, "w", encoding="utf-8") as f:
            json.dump(preprocessing_info, f, indent=2, ensure_ascii=False)

        return task_dir

    def _extract_class_locations(self, segmentation: np.ndarray) -> Dict:
        """提取每个类别的体素位置信息"""
        class_locations = {}
        unique_classes = np.unique(segmentation)
        
        for class_id in unique_classes:
            if class_id == 0:  # 跳过背景
                continue
            
            # 找到该类别所有体素的坐标
            class_mask = (segmentation == class_id)
            if np.any(class_mask):
                # 获取非零体素的坐标
                coords = np.argwhere(class_mask)
                class_locations[int(class_id)] = coords.tolist()
        
        return class_locations

    def create_nnunet_dataset_json(
        self, preprocessed_dir: Path, original_dataset_info: Dict
    ):
        """创建nnUNet格式的数据集信息文件"""
        logger.info("创建nnUNet格式的数据集信息文件...")

        # 获取预处理后的训练文件
        images_tr_dir = preprocessed_dir / "imagesTr"
        labels_tr_dir = preprocessed_dir / "labelsTr"
        images_val_dir = preprocessed_dir / "imagesVal"
        labels_val_dir = preprocessed_dir / "labelsVal"

        training_files = []
        validation_files = []

        # 收集训练文件
        if images_tr_dir.exists() and labels_tr_dir.exists():
            image_files = sorted([f for f in images_tr_dir.glob("*.nii.gz")])
            label_files = sorted([f for f in labels_tr_dir.glob("*.nii.gz")])

            for img_file, lbl_file in zip(image_files, label_files):
                training_files.append(
                    {
                        "image": f"./imagesTr/{img_file.name}",
                        "label": f"./labelsTr/{lbl_file.name}",
                    }
                )

        # 收集验证文件
        if images_val_dir.exists() and labels_val_dir.exists():
            image_files = sorted([f for f in images_val_dir.glob("*.nii.gz")])
            label_files = sorted([f for f in labels_val_dir.glob("*.nii.gz")])

            for img_file, lbl_file in zip(image_files, label_files):
                validation_files.append(
                    {
                        "image": f"./imagesVal/{img_file.name}",
                        "label": f"./labelsVal/{lbl_file.name}",
                    }
                )

        # 创建nnUNet格式的数据集信息
        nnunet_dataset_info = {
            "name": original_dataset_info.get("name", f"Task{self.task_id}_LungLIDC"),
            "description": "Preprocessed LIDC-IDRI dataset for nnUNet",
            "tensorImageSize": original_dataset_info.get("tensorImageSize", "3D"),
            "reference": "LIDC-IDRI",
            "licence": "CC BY 3.0",
            "relase": "1.0",
            "modality": original_dataset_info.get("modality", {"0": "CT"}),
            "labels": original_dataset_info.get(
                "labels", {"0": "background", "1": "lung"}
            ),
            "numTraining": len(training_files),
            "numValidation": len(validation_files),
            "numTest": 0,
            "training": training_files,
            "validation": validation_files,
            "test": [],
        }

        # 保存数据集信息文件
        dataset_json_path = preprocessed_dir / "dataset.json"
        with open(dataset_json_path, "w", encoding="utf-8") as f:
            json.dump(nnunet_dataset_info, f, indent=2, ensure_ascii=False)

        logger.info(f"nnUNet数据集信息文件已保存: {dataset_json_path}")
        logger.info(
            f"训练样本: {len(training_files)}, 验证样本: {len(validation_files)}"
        )

        return dataset_json_path

    def run_planning_and_preprocessing(self):
        """运行完整的规划和预处理流程，包含大内存优化"""
        logger.info("=" * 80)
        logger.info("开始nnUNet规划和预处理流程")
        logger.info("=" * 80)

        # 1. 优化大内存处理配置
        logger.info("步骤1: 优化大内存处理配置")
        self.optimize_large_memory_processing()

        # 2. 加载数据集信息和裁剪统计信息
        logger.info("步骤2: 加载数据集信息和裁剪统计信息")
        self.dataset_info = self.load_dataset_info()
        self.load_crop_statistics()

        # 3. 计算智能参数
        logger.info("步骤3: 计算智能参数")
        logger.info("3.1 计算智能patch_size...")
        self.target_size = self.calculate_intelligent_patch_size(self.crop_stats)
        logger.info("3.2 设置用户指定的训练参数...")
        # 用户指定的参数 - 强制设置为batch_size=1和grad_accum=8
        self.batch_size = 1  # 强制batch_size为1
        self.gradient_accumulation_steps = 8  # 强制梯度累积步数为8
        logger.info(
            f"使用强制batch_size: {self.batch_size}, 梯度累积步数: {self.gradient_accumulation_steps}"
        )
        logger.info("使用FP32精度模式（基线配置）")
        logger.info("3.3 计算动态池化操作...")
        self.pool_operations = self.calculate_dynamic_pool_operations(
            self.target_size, self.target_spacing, self.target_spacing
        )
        logger.info("3.4 计算级联训练决策...")
        self.use_cascade = self.calculate_cascade_training_decision(
            self.crop_stats, self.spacing_stats, self.target_size, self.pool_operations
        )

        # 4. 创建规划文件
        logger.info("步骤4: 创建规划文件")
        self.plans_file = self.create_plans_file(
            self.dataset_info, self.spacing_stats, self.target_size, self.target_spacing
        )

        # 5. 预处理数据集
        logger.info("步骤5: 预处理数据集")
        self.preprocessed_dir = self.preprocess_dataset(
            self.dataset_info, self.target_spacing, self.target_size
        )

        # 6. 创建数据集JSON
        logger.info("步骤6: 创建数据集JSON")
        self.dataset_json_file = self.create_nnunet_dataset_json(
            self.preprocessed_dir, self.dataset_info
        )

        # 7. 保存PKL规划文件
        logger.info("步骤7: 保存PKL规划文件")
        plans = {
            "target_spacing": self.target_spacing,
            "target_size": self.target_size,
            "batch_size": 1,  # 强制batch_size为1
            "gradient_accumulation_steps": 8,  # 强制梯度累积步数为8
            "precision_mode": "fp32",  # FP32基线模式
            "base_num_features": 32,
            "num_modalities": self.num_modalities,
            "num_classes": self.num_classes,
            "crop_stats": self.crop_stats,
            "spacing_stats": self.spacing_stats,
            "pool_operations": self.pool_operations,
            "use_cascade": self.use_cascade,
        }
        self.pkl_plans_file = self.save_plans_as_pkl(plans, str(self.preprocessed_dir))

        logger.info("=" * 80)
        logger.info("nnUNet规划和预处理流程完成！")
        logger.info("=" * 80)

        return {
            "plans_file": self.plans_file,
            "dataset_json": self.dataset_json_file,
            "pkl_plans": self.pkl_plans_file,
            "memory_config": self.memory_config,
            "statistics": {
                "crop_stats": self.crop_stats,
                "spacing_stats": self.spacing_stats,
                "patch_size": self.target_size,
                "batch_size": 1,  # 强制batch_size为1
                "gradient_accumulation_steps": 8,  # 强制梯度累积步数为8
                "use_cascade": self.use_cascade,
                "precision_mode": "fp32",  # FP32基线模式
            },
        }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="nnUNet规划与预处理工具")
    parser.add_argument(
        "-t", "--task_id", type=int, default=301, help="任务ID (默认: 301)"
    )
    parser.add_argument(
        "-pl",
        "--plan_type",
        type=str,
        default="3D",
        choices=["2D", "3D"],
        help="规划类型 (默认: 3D)",
    )
    parser.add_argument(
        "--data_dir", type=str, default="data", help="数据目录 (默认: data)"
    )
    parser.add_argument(
        "--target_spacing",
        type=float,
        nargs=3,
        default=[2.5, 1.0, 1.0],
        help="目标间距 z y x (默认: 2.5 1.0 1.0)",
    )
    parser.add_argument(
        "--target_size",
        type=int,
        nargs=3,
        default=[49, 192, 192],
        help="目标尺寸 z y x (默认: 49 192 192)",
    )

    args = parser.parse_args()

    logger.info(
        f"启动nnUNet规划与预处理 - 任务ID: {args.task_id}, 类型: {args.plan_type}"
    )

    # 创建规划器
    planner = nnUNetPlanner(
        task_id=args.task_id, data_dir=args.data_dir, target_spacing=args.target_spacing
    )

    # 设置目标尺寸
    planner.target_size = args.target_size

    # 运行规划与预处理
    try:
        results = planner.run_planning_and_preprocessing()

        # 检查验证集是否存在
        dataset_json_path = planner.nnunet_data_dir / "dataset.json"
        if dataset_json_path.exists():
            with open(dataset_json_path, "r") as f:
                dataset_info = json.load(f)
            validation_count = len(dataset_info.get("validation", []))
        else:
            validation_count = 0

        logger.info("=" * 60)
        logger.info("nnUNet规划与预处理成功完成!")
        logger.info(f"任务ID: {args.task_id}")
        logger.info(f"规划类型: {args.plan_type}")
        logger.info(f"规划文件: {results['plans_file']}")
        logger.info(f"PKL规划文件: {results['pkl_plans']}")
        logger.info(f"预处理数据: {results['dataset_json'].parent}")
        logger.info(f"目标尺寸: {results['statistics']['patch_size']}")
        logger.info(f"批量大小: {results['statistics']['batch_size']}")
        logger.info(
            f"梯度累积步数: {results['statistics'].get('gradient_accumulation_steps', 'N/A')}"
        )
        logger.info(f"精度模式: {results['statistics'].get('precision_mode', 'N/A')}")
        logger.info(f"使用级联: {results['statistics']['use_cascade']}")
        logger.info(f"内存配置: {results['memory_config']['max_memory_gb']}GB")
        logger.info(f"目标间距: {args.target_spacing}")
        if validation_count > 0:
            logger.info(f"验证集样本: {validation_count}")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"处理失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
