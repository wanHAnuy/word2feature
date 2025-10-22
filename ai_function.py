"""
AI Functions for Word to Feature Conversion and Structure Matching
包含所有从word2feature.ipynb中提取的函数和方法
"""

from openai import OpenAI
import json
import pandas as pd
import numpy as np
import subprocess
import tempfile
import os
import sys

# 添加当前目录到路径以便导入structure_set
sys.path.append('.')
from structure_set import get_crystal_structure

# =============================
# 第一部分: LLM特征提取
# =============================

# 初始化客户端
client = OpenAI(
    api_key="sk-60db7de0d1e44313a53a2665246aceda",
    base_url="https://api.deepseek.com/v1"
)

# 从实际数据集中提取的特征范围
FEATURE_RANGES = {
    "SEA": {
        "name_cn": "比吸能",
        "name_en": "SEA",
        "min": 5.57,
        "max": 141.07,
        "median": 108.52,
        "mean": 108.52,
        "unit": "J/g"
    },
    "stiffness": {
        "name_cn": "初始刚度",
        "name_en": "stiffness",
        "min": 39.12,
        "max": 1277.64,
        "median": 272.33,
        "mean": 343.24,
        "unit": "N/mm"
    },
    "peak_force": {
        "name_cn": "峰值力",
        "name_en": "peak_force",
        "min": 6.33,
        "max": 152.77,
        "median": 35.15,
        "mean": 44.17,
        "unit": "N"
    },
    "yield_force": {
        "name_cn": "屈服力",
        "name_en": "yield_force",
        "min": 5.45,
        "max": 128.62,
        "median": 31.41,
        "mean": 38.60,
        "unit": "N"
    },
    "total_energy": {
        "name_cn": "总能量",
        "name_en": "total_energy",
        "min": 3.14,
        "max": 147.92,
        "median": 31.23,
        "mean": 36.87,
        "unit": "J"
    },
    "max_strain": {
        "name_cn": "最大应变",
        "name_en": "max_strain",
        "min": 0.036,
        "max": 0.80,
        "median": 0.248,
        "mean": 0.274,
        "unit": ""
    },
    "density": {
        "name_cn": "相对密度",
        "name_en": "density",
        "min": 0.0,
        "max": 0.667,
        "median": 0.303,
        "mean": 0.325,
        "unit": ""
    }
}

# 特征映射表（LLM输出特征名 -> CSV列名）
FEATURE_MAPPING = {
    "SEA": "static_comp_SEA_total",
    "stiffness": "static_comp_K_initial",
    "peak_force": "static_comp_Fmax",
    "yield_force": "static_comp_yield_force",
    "total_energy": "static_comp_total_energy",
    "max_strain": "static_comp_max_strain",
    "density": "density"
}

def build_system_prompt():
    """构建LLM的系统提示词"""
    ranges_text = "\n".join([
        f"- {key} ({info['name_cn']}/{info['name_en']}): min={info['min']}, max={info['max']}, median={info['median']}, mean={info['mean']}"
        for key, info in FEATURE_RANGES.items()
    ])

    return f"""你是结构特征提取助手。严格只输出一个 JSON 对象且不得包含任何多余文本、注释或解释，结构必须精确为：
{{
    "SEA": {{"min": number|null, "max": number|null}},
    "stiffness": {{"min": number|null, "max": number|null}},
    "peak_force": {{"min": number|null, "max": number|null}},
    "yield_force": {{"min": number|null, "max": number|null}},
    "total_energy": {{"min": number|null, "max": number|null}},
    "max_strain": {{"min": number|null, "max": number|null}},
    "density": {{"min": number|null, "max": number|null}},
    "priority": [特征名称数组, 按优先级从高到低排序]
}}

=== 数据集实际范围（用于裁剪/量化）===
{ranges_text}

=== 默认值策略 ===
- 所有未明确提及的特征默认使用中位数（median）作为目标值
- 例如：若用户未提及 stiffness，则默认 stiffness: {{"min": 272.33, "max": 272.33}}

=== 同义词与触发词（中英文支持，必须识别）===
**density（密度/相对密度）**相关触发词：
  - 中文："轻质","轻量","轻量化","低密度","轻巧","轻薄","低质量","不重","减重","重量轻","质量小"
  - 英文："lightweight","low density","light","weight reduction"
  - 反向："重","厚重","高密度","密实"

**SEA（比吸能/吸能效率）**相关触发词：
  - 中文："高效","吸能","比吸能","能量吸收","吸收能量","高吸收","吸能好","能量吸收效率","缓冲好"
  - 英文："energy absorption","SEA","efficient","absorption efficiency"
  - 反向："吸能差","低效"

**stiffness（刚度/初始刚度）**相关触发词：
  - 中文："刚度","刚性","硬","初始刚度","弹性模量","不易变形"
  - 英文："stiffness","rigidity","rigid","stiff","elastic modulus"
  - 反向："软","柔软","易变形","低刚度"

**peak_force（峰值力/最大力）**相关触发词：
  - 中文："峰值力","最大力","最大载荷","承载力","峰值","最大承载","载荷峰值","力峰"
  - 英文："peak force","maximum force","peak load","max load"
  - 反向："低峰值","峰值低"

**yield_force（屈服力）**相关触发词：
  - 中文："屈服力","屈服载荷","屈服强度","初始屈服"
  - 英文："yield force","yield strength","yield load"

**total_energy（总能量）**相关触发词：
  - 中文："总能量","能量","吸收能量总量","总吸能"
  - 英文："total energy","energy","absorbed energy"

**max_strain（最大应变）**相关触发词：
  - 中文："应变","最大应变","变形量","压缩量","压缩比","变形程度"
  - 英文："strain","deformation","compression ratio","max strain"

=== 否定/比较/口语处理规则 ===
- "不 X" / "不要 X" / "非 X" → 当作否定（例如 "不要高刚度" 不设置 stiffness 的高值约束；若句子为"不要太重/不要重"视同"轻质"，设置 density 上界）
- "尽可能" / "尽量" / "越...越好" → 映射为极端量化（选择更靠近 dataset 边界的分位）
- 比较词："比...低/高"、"更轻"、"更高"、"高于"、"低于" → 相对式约束
- 数值表达（带单位或不带单位）**优先于**定性词
- "之间" / "到" / "范围" → 解析为 min 和 max 范围

=== 修饰词（强度词）到量化策略 ===
使用线性插值公式计算边界：value = min + p*(max-min)，其中 p ∈ [0,1] 由修饰词决定：

**密度（要"低"时设上界 max_density = min + p*(max-min)）：**
- "尽可能低"/"尽量轻"/"极轻"/"超轻" → p = 0.05
- "非常低"/"很轻"/"极低" → p = 0.10
- "低"/"轻质"/"轻量"/"较轻" → p = 0.35
- "稍低"/"略低"/"有点轻" → p = 0.45
- "中等偏低" → p = 0.48
- "低于均值"/"低于平均" → p = (mean - min)/(max - min)

**SEA / stiffness / peak_force / yield_force / total_energy（要"高"时设下界 min_value = min + p*(max-min)）：**
- "尽可能高"/"尽量高"/"极高"/"超高" → p = 0.95
- "非常高"/"很高"/"极高" → p = 0.90
- "高"/"高效"/"较高" → p = 0.75
- "稍高"/"略高"/"有点高" → p = 0.60
- "中等偏高" → p = 0.52
- "高于均值"/"高于平均" → p = (mean - min)/(max - min)

**max_strain（应变，根据上下文判断高低需求）：**
- 用户若需要"大变形"/"压缩量大"，按高值处理
- 用户若需要"小变形"/"刚性保持"，按低值处理

=== 范围边界处理 ===
1. 所有数值约束必须裁剪到实际数据集范围内
2. 若用户输入超出范围，自动裁剪到边界值
3. 若用户给定范围（如"30-50"），解析为 {{"min": 30, "max": 50}}，然后裁剪到数据集范围

=== 冲突与可行性处理（必须实现）===
1. 先按照用户语句解析出所有词汇触发的初步约束（含数值或定性映射）
2. 将所有数值约束裁剪到 dataset 范围：若 min < dataset.min → min = dataset.min；若 max > dataset.max → max = dataset.max
3. 验证是否存在可行解（即对于每个指标，min ≤ max 或其中一端为 null）
4. 若整体约束不可行，按 `priority`（用户给则按用户、否则按句中出现顺序，句中没有顺序时默认 ["SEA","density","stiffness","peak_force","yield_force","total_energy","max_strain"]）逐项放宽低优先级约束（把其 min 设为 dataset.min 或 max 设为 dataset.max），直到可行或所有可放宽项被放宽为 dataset 边界
5. 若仍不可行，将无法满足的低优先级项置为 null。**高优先级约束不可被自动放弃**
6. 未提及的特征默认设为中位数值：{{"min": median, "max": median}}

=== 输出与格式规则（严格）===
- 必须只输出严格指定的 JSON 对象（数字或 null）
- 若用户同时给定数值与模糊描述，数值优先且覆盖模糊映射
- 保持数值精度到最多 2-4 位小数（不使用科学计数法）
- priority 字段只包含用户明确提及的特征名子集且按优先级从高到低排序（例如 ["SEA","density"]）
- 所有未明确提及的特征使用中位数作为默认值

=== 示例 ===
输入："需要轻质高效的结构，SEA大于60，初始刚度较大"
输出：
{{
    "SEA": {{"min": 60, "max": 141.07}},
    "stiffness": {{"min": 272.33, "max": 272.33}},
    "peak_force": {{"min": 35.15, "max": 35.15}},
    "yield_force": {{"min": 31.41, "max": 31.41}},
    "total_energy": {{"min": 31.23, "max": 31.23}},
    "max_strain": {{"min": 0.248, "max": 0.248}},
    "density": {{"min": 0.0, "max": 0.106}},
    "priority": ["SEA", "density"]
}}

输入："峰值力在30到50之间，刚度尽可能高"
输出：
{{
    "SEA": {{"min": 108.52, "max": 108.52}},
    "stiffness": {{"min": 1213.76, "max": 1277.64}},
    "peak_force": {{"min": 30, "max": 50}},
    "yield_force": {{"min": 31.41, "max": 31.41}},
    "total_energy": {{"min": 31.23, "max": 31.23}},
    "max_strain": {{"min": 0.248, "max": 0.248}},
    "density": {{"min": 0.303, "max": 0.303}},
    "priority": ["peak_force", "stiffness"]
}}

输入："I need a lightweight structure with high energy absorption"
输出：
{{
    "SEA": {{"min": 105.8, "max": 141.07}},
    "stiffness": {{"min": 272.33, "max": 272.33}},
    "peak_force": {{"min": 35.15, "max": 35.15}},
    "yield_force": {{"min": 31.41, "max": 31.41}},
    "total_energy": {{"min": 31.23, "max": 31.23}},
    "max_strain": {{"min": 0.248, "max": 0.248}},
    "density": {{"min": 0.0, "max": 0.106}},
    "priority": ["SEA", "density"]
}}
"""

def extract_features_from_text(user_input):
    """从用户输入文本中提取特征约束"""
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": build_system_prompt()
            },
            {
                "role": "user",
                "content": user_input
            }
        ],
        response_format={
            "type": "json_object"
        }
    )

    result = json.loads(response.choices[0].message.content)
    return result

# =============================
# 第二部分: 样本查找与匹配
# =============================

def calculate_accuracy(sample_features, constraints, priority):
    """
    计算样本对用户要求特征的准确度

    参数:
        sample_features: dict, 样本的特征值
        constraints: dict, LLM输出的约束 (如 {"SEA": {"min": 60, "max": 141.07}})
        priority: list, 用户关注的特征优先级列表

    返回:
        accuracy: float, 准确度 (0-1)
        details: dict, 各特征的达标情况
    """
    total = 0
    matched = 0
    details = {}

    for feature in priority:
        if feature not in constraints:
            continue

        constraint = constraints[feature]
        csv_col = FEATURE_MAPPING.get(feature)

        if not csv_col or csv_col not in sample_features:
            continue

        value = sample_features[csv_col]
        min_val = constraint.get("min")
        max_val = constraint.get("max")

        # 跳过 null 值
        if min_val is None and max_val is None:
            continue

        # 转换为数值类型（防止字符串类型）
        if min_val is not None:
            min_val = float(min_val)
        if max_val is not None:
            max_val = float(max_val)

        total += 1

        # 检查是否在范围内
        in_range = True
        if min_val is not None and value < min_val:
            in_range = False
        if max_val is not None and value > max_val:
            in_range = False

        if in_range:
            matched += 1

        details[feature] = {
            "value": value,
            "min": min_val,
            "max": max_val,
            "in_range": in_range
        }

    accuracy = matched / total if total > 0 else 0
    return accuracy, details

def calculate_distance(sample_features, constraints, priority):
    """
    计算样本到目标约束的归一化距离（只考虑用户要求的特征）

    参数:
        sample_features: dict, 样本的特征值
        constraints: dict, LLM输出的约束
        priority: list, 用户关注的特征优先级列表

    返回:
        distance: float, 归一化距离（越小越好）
    """
    distances = []

    for feature in priority:
        if feature not in constraints:
            continue

        constraint = constraints[feature]
        csv_col = FEATURE_MAPPING.get(feature)

        if not csv_col or csv_col not in sample_features:
            continue

        value = sample_features[csv_col]
        min_val = constraint.get("min")
        max_val = constraint.get("max")

        # 跳过 null 值
        if min_val is None and max_val is None:
            continue

        # 转换为数值类型（防止字符串类型）
        if min_val is not None:
            min_val = float(min_val)
        if max_val is not None:
            max_val = float(max_val)

        # 获取特征的数据范围用于归一化
        feature_range = FEATURE_RANGES.get(feature)
        if not feature_range:
            continue

        range_span = feature_range["max"] - feature_range["min"]
        if range_span == 0:
            continue

        # 计算到目标范围的距离
        if min_val is not None and max_val is not None:
            # 有上下界：计算到范围中心的距离
            target = (min_val + max_val) / 2
            dist = abs(value - target) / range_span
        elif min_val is not None:
            # 只有下界：若低于下界则计算距离，否则距离为0
            dist = max(0, min_val - value) / range_span
        else:
            # 只有上界：若高于上界则计算距离，否则距离为0
            dist = max(0, value - max_val) / range_span

        distances.append(dist)

    return np.mean(distances) if distances else float('inf')

def find_best_samples(csv_path, constraints, priority, top_n=5, x=0, y=0, z=0, return_with_coords=False, df=None):
    """
    在all_features.csv中查找最匹配的样本

    参数:
        csv_path: str, all_features.csv路径
        constraints: dict, LLM输出的约束
        priority: list, 用户关注的特征优先级列表
        top_n: int, 返回前N个最佳样本
        x: float, x坐标（单位：mm），默认0
        y: float, y坐标（单位：mm），默认0
        z: float, z坐标（单位：mm），默认0
        return_with_coords: bool, 是否返回包含坐标和结构参数的详细信息
        df: DataFrame, 可选的预加载DataFrame，避免重复读取CSV

    返回:
        results: DataFrame, 包含样本名称、距离、准确度和详细匹配情况
                如果return_with_coords=True，还包含x_mm, y_mm, z_mm和结构参数
    """
    # 读取所有特征数据（如果未提供）
    if df is None:
        df = pd.read_csv(csv_path)

    results = []
    for idx, row in df.iterrows():
        sample_name = row.get("sample_name", f"Sample_{idx}")

        # 计算距离和准确度
        distance = calculate_distance(row.to_dict(), constraints, priority)
        accuracy, details = calculate_accuracy(row.to_dict(), constraints, priority)

        result_item = {
            "sample_name": sample_name,
            "distance": distance,
            "accuracy": accuracy,
            "details": details
        }

        # 如果需要返回坐标和结构参数
        if return_with_coords:
            params = parse_sample_name(sample_name)
            if params:
                result_item.update({
                    'x_mm': float(x),
                    'y_mm': float(y),
                    'z_mm': float(z),
                    'structure': params['structure'],
                    'cell_size': params['cell_size'],
                    'radio': params['radio'],
                    'slider': params['slider']
                })

        results.append(result_item)

    # 转换为DataFrame并排序
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("distance").head(top_n)

    return results_df

def print_match_results(results_df, constraints, priority):
    """格式化输出匹配结果"""
    print(f"\n{'='*100}")
    print(f"找到 {len(results_df)} 个最佳匹配样本")
    print(f"{'='*100}\n")

    for idx, row in results_df.iterrows():
        print(f"样本: {row['sample_name']}")
        print(f"  距离: {row['distance']:.4f}")
        print(f"  准确度: {row['accuracy']:.2%} ({sum(1 for d in row['details'].values() if d['in_range'])}/{len(row['details'])} 特征达标)")
        print(f"  特征详情:")

        for feature in priority:
            if feature in row['details']:
                detail = row['details'][feature]
                status = "✓" if detail['in_range'] else "✗"
                range_str = f"[{detail['min']}, {detail['max']}]"
                print(f"    {status} {feature}: {detail['value']:.4f} (目标: {range_str})")
        print()

# =============================
# 第三部分: 样本信息解析
# =============================

def parse_sample_name(sample_name):
    """
    解析样本名称，提取结构名、cell_size、radio和slider

    格式: Structure_cellsize_radio_slider
    例如: Diamond_4_0p4_5 -> Structure=Diamond, cell_size=4, radio=0.4, slider=5

    返回:
        dict: {
            'structure': str,
            'cell_size': float,
            'radio': float,
            'slider': int
        }
    """
    try:
        parts = sample_name.split('_')

        if len(parts) < 4:
            return None

        # 最后一个是slider
        slider = int(parts[-1])

        # 倒数第二个是radio (格式: 0p4 表示 0.4)
        radio_str = parts[-2]
        radio = float(radio_str.replace('p', '.'))

        # 倒数第三个是cell_size
        cell_size = float(parts[-3])

        # 剩余部分是结构名
        structure = '_'.join(parts[:-3])

        # 验证structure非空
        if not structure:
            return None

        return {
            'structure': structure,
            'cell_size': cell_size,
            'radio': radio,
            'slider': slider
        }
    except (ValueError, IndexError, AttributeError):
        return None

def scale_structure_design(structure_info, cell_size):
    """
    对结构设计中的所有坐标进行缩放

    参数:
        structure_info: dict, 原始结构信息(包含coords和cylinders)
        cell_size: float, 单元尺寸

    返回:
        str: 缩放后的结构设计代码
    """
    if not isinstance(structure_info, dict):
        return structure_info

    scale_factor = cell_size / 5.0

    # 缩放所有坐标点
    scaled_coords = {}
    for name, coord in structure_info.get('coords', {}).items():
        scaled_coord = [c * scale_factor for c in coord]
        scaled_coords[name] = scaled_coord

    # 生成结构设计代码
    lines = []
    lines.append(f"# {structure_info.get('name', 'Structure')} (scaled)")
    lines.append("# 定义关键点坐标")

    for name, coord in scaled_coords.items():
        coord_str = f"[{coord[0]:6.2f}, {coord[1]:6.2f}, {coord[2]:6.2f}]"
        lines.append(f"{name} = {coord_str}")

    lines.append("")
    lines.append("# 定义圆柱体连接")
    lines.append("cylinders = [")

    for start_name, end_name in structure_info.get('cylinders', []):
        lines.append(f"    ({start_name}, {end_name}),")

    lines.append("]")

    return "\n".join(lines)

def get_sample_full_info(sample_name, all_features_csv="all_features.csv",
                         feature_data_json="feature_data.json"):
    """
    获取样本的完整信息

    参数:
        sample_name: str, 样本名称
        all_features_csv: str, all_features.csv路径
        feature_data_json: str, feature_data.json路径

    返回:
        dict: 包含所有信息的字典
    """
    # 解析样本名称
    params = parse_sample_name(sample_name)
    if not params:
        return None

    # 获取结构设计信息
    structure_info = get_crystal_structure(params['structure'], params['slider'])

    # 缩放结构设计
    scaled_structure_design = scale_structure_design(structure_info, params['cell_size'])

    # 从all_features.csv获取特征信息
    df_features = pd.read_csv(all_features_csv)
    sample_features = df_features[df_features['sample_name'] == sample_name]

    # 从feature_data.json获取原始曲线数据
    with open(feature_data_json, 'r', encoding='utf-8') as f:
        feature_data = json.load(f)

    curve_data = feature_data.get(sample_name, {})

    return {
        'sample_name': sample_name,
        'parameters': params,
        'structure_design': scaled_structure_design,
        'features': sample_features.to_dict('records')[0] if not sample_features.empty else {},
        'curve_data': curve_data
    }

def print_sample_full_info(sample_name):
    """格式化输出样本完整信息"""
    info = get_sample_full_info(sample_name)

    if not info:
        print(f"无法解析样本名称: {sample_name}")
        return

    print(f"\n{'='*100}")
    print(f"样本完整信息: {sample_name}")
    print(f"{'='*100}\n")

    # 参数信息
    print("【结构参数】")
    params = info['parameters']
    print(f"  结构类型: {params['structure']}")
    print(f"  Cell Size: {params['cell_size']}")
    print(f"  Radio: {params['radio']}")
    print(f"  Slider: {params['slider']}")
    print(f"  缩放系数: {params['cell_size']/5.0:.2f}")
    print()

    # 特征信息
    print("【力学特征】")
    features = info['features']
    if features:
        print(f"  密度 (density): {features.get('density', 'N/A'):.4f}")
        print(f"  比吸能 (SEA): {features.get('static_comp_SEA_total', 'N/A'):.4f}")
        print(f"  初始刚度 (stiffness): {features.get('static_comp_K_initial', 'N/A'):.4f}")
        print(f"  峰值力 (peak_force): {features.get('static_comp_Fmax', 'N/A'):.4f}")
        print(f"  屈服力 (yield_force): {features.get('static_comp_yield_force', 'N/A'):.4f}")
        print(f"  总能量 (total_energy): {features.get('static_comp_total_energy', 'N/A'):.4f}")
        print(f"  最大应变 (max_strain): {features.get('static_comp_max_strain', 'N/A'):.4f}")
    print()

    # 曲线数据信息
    print("【曲线数据】")
    curve = info['curve_data']
    if curve:
        if 'static_curve' in curve:
            static = curve['static_curve']
            print(f"  静态曲线数据点数: {len(static.get('displacement', []))}")
            print(f"  位移范围: {min(static.get('displacement', [0])):.4f} ~ {max(static.get('displacement', [0])):.4f}")
            print(f"  力范围: {min(static.get('force', [0])):.4f} ~ {max(static.get('force', [0])):.4f}")
    print()

    # 结构设计信息
    print("【结构设计 (Structure Design)】")
    print(f"  结构类型: {params['structure']} (Slider={params['slider']}, 已缩放)")
    print()

    # 显示缩放后的结构设计代码
    print(info['structure_design'])

    print(f"\n{'='*100}\n")

    return info

# =============================
# 第四部分: Blender模型创建
# =============================

def create_blender_model(structure_info, cell_size, radio, output_path="work/output.blend"):
    """
    在Blender中创建3D模型

    参数:
        structure_info: str, 结构设计代码(包含coords和cylinders)
        cell_size: float, 单元尺寸
        radio: float, 圆柱体半径
        output_path: str, 输出.blend文件路径
    """

    # 创建Blender Python脚本
    blender_script = f'''
import bpy
import math

# 清除场景
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

# 执行结构设计代码
{structure_info}

# 参数
radius = {radio}

def create_cylinder(start, end, radius):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dz = end[2] - start[2]
    length = math.sqrt(dx**2 + dy**2 + dz**2)

    bpy.ops.mesh.primitive_cylinder_add(
        radius=radius,
        depth=length,
        location=((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, (start[2] + end[2]) / 2)
    )

    cylinder = bpy.context.active_object

    if length > 0:
        direction = (dx/length, dy/length, dz/length)
        angle = math.acos(max(-1, min(1, direction[2])))

        if angle > 0.0001:
            axis_x = -direction[1]
            axis_y = direction[0]
            axis_length = math.sqrt(axis_x**2 + axis_y**2)

            if axis_length > 0.0001:
                cylinder.rotation_mode = 'AXIS_ANGLE'
                cylinder.rotation_axis_angle = (angle, axis_x / axis_length, axis_y / axis_length, 0)

# 创建所有圆柱体
for start, end in cylinders:
    create_cylinder(start, end, radius)

# 保存文件
bpy.ops.wm.save_as_mainfile(filepath=r'{os.path.abspath(output_path)}')
print("SUCCESS: Model created")
'''

    # 保存临时脚本
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(blender_script)
        script_path = f.name

    try:
        # 使用Blender主程序的后台模式
        blender_exe = r"D:\blender\blender.exe"

        cmd = [blender_exe, '--background', '--python', script_path]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8')

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"✓ 模型已创建: {os.path.abspath(output_path)}")
            print(f"  文件大小: {os.path.getsize(output_path)} bytes")
        else:
            print(f"✗ 创建失败")
            print(f"输出:\n{result.stdout[-500:]}")  # 只显示最后500字符
            if result.stderr:
                print(f"错误:\n{result.stderr[-500:]}")

    finally:
        if os.path.exists(script_path):
            os.unlink(script_path)

# =============================
# 第五部分: 批量处理函数
# =============================

def get_structure_dict(structure_name, slider=4):
    """
    从structure_set.py获取结构的字典格式(coords和cylinders)

    返回:
        dict: {'coords': {name: [x,y,z], ...}, 'cylinders': [(start, end), ...]}
        或 None if结构不存在
    """
    # 获取字符串格式的结构
    result = get_crystal_structure(structure_name, slider)

    #如果返回的是错误字符串
    if isinstance(result, str) and '不存在' in result:
        return None

    # 解析字符串，提取坐标和圆柱体定义
    coords = {}
    cylinders = []

    lines = result.split('\n')
    in_cylinders = False

    for line in lines:
        line = line.strip()

        if not line or line.startswith('#'):
            continue

        if 'cylinders = [' in line:
            in_cylinders = True
            continue

        if in_cylinders:
            if line == ']':
                break
            # 解析圆柱体: "(A, B)," -> ('A', 'B')
            line = line.strip().rstrip(',')
            if line.startswith('(') and line.endswith(')'):
                parts = line[1:-1].split(',')
                if len(parts) == 2:
                    start = parts[0].strip()
                    end = parts[1].strip()
                    cylinders.append((start, end))
        else:
            # 解析坐标: "A = [-2.5, 2.5, 2.5]"
            if '=' in line:
                parts = line.split('=')
                if len(parts) == 2:
                    name = parts[0].strip()
                    coord_str = parts[1].strip()
                    # 提取坐标值
                    coord_str = coord_str.strip('[]')
                    try:
                        coord = [float(x.strip()) for x in coord_str.split(',')]
                        if len(coord) == 3:
                            coords[name] = coord
                    except:
                        pass

    if not coords or not cylinders:
        return None

    return {'coords': coords, 'cylinders': cylinders}

def load_shoe_density_map(json_path="work/density_map.json", limit=None):
    """加载鞋底密度图数据

    参数:
        json_path: str, JSON文件路径
        limit: int, 限制加载的点数（用于调试），None表示加载全部
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if limit is not None:
        data = data[:limit]
        print(f"✓ 加载了前 {len(data)} 个点的信息（调试模式）")
    else:
        print(f"✓ 加载了 {len(data)} 个点的信息")
    return data

def match_cells_for_all_points(density_map, csv_path="all_features.csv"):
    """
    为density_map中的每个点匹配最佳cell结构（使用所有特征）

    此函数已合并到find_best_samples中，通过设置return_with_coords=True来实现相同功能。
    为保持向后兼容，此函数仍然保留。

    参数:
        density_map: list, 包含{"x", "y", "z", 以及所有特征值}的列表
        csv_path: str, all_features.csv路径

    返回:
        list: 包含每个点的完整信息(坐标、特征、匹配的cell)
    """
    results = []
    failed_count = 0

    # 优化：只读取一次CSV文件
    df = pd.read_csv(csv_path)

    for idx, point in enumerate(density_map):
        # 读取xyz坐标（单位：mm，直接使用）
        x_mm = float(point.get('x', 0.0))
        y_mm = float(point.get('y', 0.0))
        z_mm = float(point.get('z', 0.0))

        # 从JSON点中读取所有特征值，构建约束
        constraints = {}

        # 特征映射：JSON字段名 -> 约束名
        feature_map = {
            "static_comp_SEA_total": "SEA",
            "static_comp_K_initial": "stiffness",
            "static_comp_Fmax": "peak_force",
            "static_comp_yield_force": "yield_force",
            "static_comp_total_energy": "total_energy",
            "static_comp_max_strain": "max_strain",
            "density": "density"
        }

        # 为每个特征构建约束（如果该特征存在于点数据中）
        priority = []
        for json_field, constraint_name in feature_map.items():
            if json_field in point:
                value = float(point[json_field])  # 确保转换为浮点数
                # 将该特征的目标值设为点中的值
                constraints[constraint_name] = {"min": value, "max": value}
                priority.append(constraint_name)

        # 如果没有任何特征，使用默认的中位数约束
        if not constraints:
            constraints = {
                "SEA": {"min": FEATURE_RANGES["SEA"]["median"], "max": FEATURE_RANGES["SEA"]["median"]},
                "stiffness": {"min": FEATURE_RANGES["stiffness"]["median"], "max": FEATURE_RANGES["stiffness"]["median"]},
                "peak_force": {"min": FEATURE_RANGES["peak_force"]["median"], "max": FEATURE_RANGES["peak_force"]["median"]},
                "yield_force": {"min": FEATURE_RANGES["yield_force"]["median"], "max": FEATURE_RANGES["yield_force"]["median"]},
                "total_energy": {"min": FEATURE_RANGES["total_energy"]["median"], "max": FEATURE_RANGES["total_energy"]["median"]},
                "max_strain": {"min": FEATURE_RANGES["max_strain"]["median"], "max": FEATURE_RANGES["max_strain"]["median"]},
                "density": {"min": FEATURE_RANGES["density"]["median"], "max": FEATURE_RANGES["density"]["median"]}
            }
            priority = ["density"]

        # 使用优化后的find_best_samples（传入预加载的DataFrame）
        matches_df = find_best_samples(
            csv_path=csv_path,
            constraints=constraints,
            priority=priority,
            top_n=1,
            x=x_mm,
            y=y_mm,
            z=z_mm,
            return_with_coords=True,
            df=df  # 传入预加载的DataFrame
        )

        if not matches_df.empty:
            best_match = matches_df.iloc[0]
            results.append({
                'point_id': idx,
                'x_mm': best_match['x_mm'],
                'y_mm': best_match['y_mm'],
                'z_mm': best_match['z_mm'],
                'sample_name': best_match['sample_name'],
                'structure': best_match['structure'],
                'cell_size': best_match['cell_size'],
                'radio': best_match['radio'],
                'slider': best_match['slider'],
                'distance': best_match['distance'],
                'accuracy': best_match['accuracy']
            })
        else:
            failed_count += 1

        # 每处理100个点输出进度
        if (idx + 1) % 100 == 0:
            print(f"  已处理 {idx + 1}/{len(density_map)} 个点...")

    print(f"  总共成功匹配 {len(results)} 个点")
    if failed_count > 0:
        print(f"  警告: {failed_count} 个点匹配失败（样本名称无法解析）")
    return results

def create_unified_blender_script(matched_cells):
    """
    为所有匹配的cells生成统一的Blender Python脚本（支持xyz坐标）
    优化版本：使用bmesh批量创建，O(n)时间复杂度

    参数:
        matched_cells: list, 每个元素包含点的位置和cell信息

    返回:
        str: Blender Python脚本内容
    """
    script_lines = [
        "import bpy",
        "import bmesh",
        "import math",
        "import sys",
        "import mathutils",
        "",
        "# 清除场景",
        "bpy.ops.object.select_all(action='SELECT')",
        "bpy.ops.object.delete(use_global=False)",
        "",
        "def create_cell_bmesh(cylinders, radius, segments=8):",
        "    '''为单个cell创建bmesh对象'''",
        "    bm = bmesh.new()",
        "    ",
        "    for start, end in cylinders:",
        "        dx = end[0] - start[0]",
        "        dy = end[1] - start[1]",
        "        dz = end[2] - start[2]",
        "        length = math.sqrt(dx**2 + dy**2 + dz**2)",
        "        ",
        "        if length < 0.0001:",
        "            continue",
        "        ",
        "        # 计算方向和中心",
        "        direction = (dx/length, dy/length, dz/length)",
        "        center = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, (start[2] + end[2]) / 2)",
        "        ",
        "        # 创建圆柱体顶点（沿Z轴）",
        "        verts_bottom = []",
        "        verts_top = []",
        "        ",
        "        for i in range(segments):",
        "            angle = 2 * math.pi * i / segments",
        "            x = radius * math.cos(angle)",
        "            y = radius * math.sin(angle)",
        "            verts_bottom.append(bm.verts.new((x, y, -length/2)))",
        "            verts_top.append(bm.verts.new((x, y, length/2)))",
        "        ",
        "        # 创建面",
        "        for i in range(segments):",
        "            next_i = (i + 1) % segments",
        "            bm.faces.new([verts_bottom[i], verts_bottom[next_i], verts_top[next_i], verts_top[i]])",
        "        bm.faces.new(verts_bottom)",
        "        bm.faces.new(reversed(verts_top))",
        "        ",
        "        # 计算旋转矩阵并应用变换",
        "        z_axis = mathutils.Vector((0, 0, 1))",
        "        dir_vec = mathutils.Vector(direction)",
        "        rotation = z_axis.rotation_difference(dir_vec).to_matrix().to_4x4()",
        "        translation = mathutils.Matrix.Translation(center)",
        "        transform = translation @ rotation",
        "        ",
        "        # 应用变换到新创建的顶点",
        "        start_idx = len(bm.verts) - segments * 2",
        "        for v in list(bm.verts)[start_idx:]:",
        "            v.co = transform @ v.co",
        "    ",
        "    return bm",
        "",
        f"print('开始创建 {len(matched_cells)} 个独立cells...', flush=True)",
        "sys.stdout.flush()",
        "",
        "# 准备所有cell数据",
        "cells_data = []",
    ]

    cells_created = 0
    total_cells = len(matched_cells)

    # 收集所有cell数据
    for cell in matched_cells:
        structure_info = get_structure_dict(cell['structure'], cell['slider'])

        if not structure_info or not isinstance(structure_info, dict):
            continue

        scale_factor = cell['cell_size'] / 5.0
        offset_x = cell['x_mm']
        offset_y = cell['y_mm']
        offset_z = cell.get('z_mm', 0.0)

        coords = structure_info.get('coords', {})
        cylinders = structure_info.get('cylinders', [])

        if not coords or not cylinders:
            continue

        # 计算变换后的坐标和圆柱体列表
        transformed_cylinders = []
        transformed_coords = {}
        for name, coord in coords.items():
            transformed_coords[name] = [
                coord[0] * scale_factor + offset_x,
                coord[1] * scale_factor + offset_y,
                coord[2] * scale_factor + offset_z
            ]

        for start_name, end_name in cylinders:
            if start_name in transformed_coords and end_name in transformed_coords:
                transformed_cylinders.append((
                    transformed_coords[start_name],
                    transformed_coords[end_name]
                ))

        if transformed_cylinders:
            script_lines.append(
                f"cells_data.append(({transformed_cylinders}, {cell['radio']:.4f}, '{cell['sample_name']}'))"
            )
            cells_created += 1

        if cells_created % 50 == 0:
            percentage = (cells_created / total_cells) * 100
            print(f"  生成脚本进度: {cells_created}/{total_cells} ({percentage:.1f}%)")

    # 批量创建所有cell对象
    script_lines.extend([
        "",
        f"print(f'开始批量创建 {{len(cells_data)}} 个cell对象...', flush=True)",
        "sys.stdout.flush()",
        "",
        "# 为每个cell创建独立对象",
        "for idx, (cylinders, radius, name) in enumerate(cells_data):",
        "    # 创建bmesh",
        "    bm = create_cell_bmesh(cylinders, radius)",
        "    ",
        "    # 创建mesh并写入数据",
        "    mesh = bpy.data.meshes.new(f'Cell_{idx}_{name}')",
        "    bm.to_mesh(mesh)",
        "    bm.free()",
        "    ",
        "    # 创建对象并链接到场景",
        "    obj = bpy.data.objects.new(f'Cell_{idx}', mesh)",
        "    bpy.context.collection.objects.link(obj)",
        "    ",
        f"    if (idx + 1) % 50 == 0:",
        f"        print(f'已创建 {{idx + 1}}/{{len(cells_data)}} 个cells...', flush=True)",
        "        sys.stdout.flush()",
        "",
        f"print(f'成功创建 {{len(cells_data)}} 个独立cell对象', flush=True)",
        "sys.stdout.flush()",
    ])

    print(f"  脚本生成完成，包含 {cells_created} 个有效cells")
    return "\n".join(script_lines)

def create_all_blender_model(matched_cells, output_path="work/lattice.blend"):
    """
    创建包含所有点的统一Blender模型

    参数:
        matched_cells: list, 所有匹配的cell信息
        output_path: str, 输出.blend文件路径
    """
    # 生成Blender脚本
    total_cells = len(matched_cells)
    print(f"\n生成Blender脚本（共{total_cells}个点）...")
    script_content = create_unified_blender_script(matched_cells)

    # 添加保存文件命令
    script_content += f"\n\n# 保存文件\n"
    script_content += f"bpy.ops.wm.save_as_mainfile(filepath=r'{os.path.abspath(output_path)}')\n"
    script_content += f"print('SUCCESS: Model saved', flush=True)\n"
    script_content += f"sys.stdout.flush()\n"

    # 保存临时脚本
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(script_content)
        script_path = f.name

    try:
        # 执行Blender
        blender_exe = r"D:\blender\blender.exe"
        cmd = [blender_exe, '--background', '--python', script_path]

        print(f"执行Blender（总共{total_cells}个点）...")
        print(f"  Blender路径: {blender_exe}")
        print(f"  输出文件: {os.path.abspath(output_path)}")
        print(f"\nBlender创建进度:")

        # 使用Popen实现实时输出
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # 合并stderr到stdout
            text=True,
            encoding='utf-8',
            bufsize=1,
            universal_newlines=True
        )

        # 实时读取并显示输出
        stdout_lines = []

        import sys

        # 读取stdout
        for line in iter(process.stdout.readline, ''):
            if not line:
                break
            stdout_lines.append(line)
            line_stripped = line.strip()
            # 显示包含进度信息的行或Python脚本输出
            if line_stripped and ('开始创建' in line or '已创建' in line or '成功创建' in line or 'SUCCESS' in line or 'cells' in line):
                print(f"  {line_stripped}", flush=True)

        # 等待进程结束
        process.wait()

        # 检查结果
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"\n✓ 模型已创建: {os.path.abspath(output_path)}")
            print(f"  文件大小: {os.path.getsize(output_path)} bytes")
        else:
            print(f"\n✗ 创建失败")
            print(f"\n返回码: {process.returncode}")
            print(f"\n标准输出 (最后2000字符):")
            full_stdout = ''.join(stdout_lines)
            print(full_stdout[-2000:] if len(full_stdout) > 2000 else full_stdout)
    except Exception as e:
        print(f"✗ 执行出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if os.path.exists(script_path):
            os.unlink(script_path)

# 兼容旧函数名
create_shoe_blender_model = create_all_blender_model

# =============================
# 第六部分: 模型转点云函数
# =============================

def convert_blender_to_pointcloud(blend_file_path, output_path="work/pointcloud.xyz", nx=100, sample_method="grid_inside", num_samples=10000, grid_size=4.0, target_x_size=None):
    """
    将Blender模型转换为点云数据

    在模型边界框范围内创建规则网格，X方向nx个点，Y和Z按比例，只保留模型内部的点

    参数:
        blend_file_path: str, .blend文件路径
        output_path: str, 输出点云文件路径 (支持 .xyz, .ply, .json)
        nx: int, X方向的点数，默认100
        sample_method: str, 采样方法（保留参数兼容性）
        num_samples: int, 采样点数量（保留参数兼容性）
        grid_size: float, 保留参数兼容性
        target_x_size: float, 不使用，保留参数兼容性

    返回:
        dict: {"points": [[x,y,z], ...], "num_points": int, "output_file": str}
    """

    # 创建Blender Python脚本
    blender_script = f'''
import bpy
import bmesh
import json
import sys
import mathutils

# 加载blend文件
bpy.ops.wm.open_mainfile(filepath=r"{os.path.abspath(blend_file_path)}")

points = []

print(f"开始生成规则网格点云（X方向{nx}个点，Y/Z按比例，保留模型内部点）", flush=True)

# 获取所有对象的总边界框
mesh_objects = [obj for obj in bpy.data.objects if obj.type == 'MESH']
print(f"找到 {{len(mesh_objects)}} 个mesh对象", flush=True)

# 计算总边界框
all_coords = []
for obj in mesh_objects:
    matrix_world = obj.matrix_world
    for corner in obj.bound_box:
        world_corner = matrix_world @ mathutils.Vector(corner)
        all_coords.append(world_corner)

if not all_coords:
    print("未找到任何顶点", flush=True)
else:
    min_x = min(c.x for c in all_coords)
    max_x = max(c.x for c in all_coords)
    min_y = min(c.y for c in all_coords)
    max_y = max(c.y for c in all_coords)
    min_z = min(c.z for c in all_coords)
    max_z = max(c.z for c in all_coords)

    # 计算尺寸
    size_x = max_x - min_x
    size_y = max_y - min_y
    size_z = max_z - min_z

    print(f"模型边界框: X[{{min_x:.2f}}, {{max_x:.2f}}], Y[{{min_y:.2f}}, {{max_y:.2f}}], Z[{{min_z:.2f}}, {{max_z:.2f}}]", flush=True)
    print(f"模型尺寸: X={{size_x:.2f}}mm, Y={{size_y:.2f}}mm, Z={{size_z:.2f}}mm", flush=True)

    # 创建规则网格：X方向nx个点，Y和Z按比例
    nx = {nx}  # X方向点数
    ny = max(1, int(nx * size_y / size_x))  # Y方向按比例
    nz = max(1, int(nx * size_z / size_x))  # Z方向按比例

    print(f"网格分辨率: X={{nx}} × Y={{ny}} × Z={{nz}} = {{nx*ny*nz}} 个候选点", flush=True)

    # 计算步长
    step_x = size_x / (nx - 1) if nx > 1 else 0
    step_y = size_y / (ny - 1) if ny > 1 else 0
    step_z = size_z / (nz - 1) if nz > 1 else 0

    print(f"步长: X={{step_x:.3f}}mm, Y={{step_y:.3f}}mm, Z={{step_z:.3f}}mm", flush=True)

    # 创建BVH树用于快速inside测试
    bm = bmesh.new()
    for obj in mesh_objects:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        obj_eval = obj.evaluated_get(depsgraph)
        mesh = obj_eval.to_mesh()
        mesh.transform(obj.matrix_world)
        bm.from_mesh(mesh)
        obj_eval.to_mesh_clear()

    if len(bm.verts) == 0:
        print("警告: 模型没有顶点", flush=True)
        points = []
    else:
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bvh = mathutils.bvhtree.BVHTree.FromBMesh(bm)

        print("开始生成网格并检测内部点...", flush=True)

        total_tested = 0
        inside_count = 0

        # 生成规则网格点
        for i in range(nx):
            x = min_x + i * step_x
            for j in range(ny):
                y = min_y + j * step_y
                for k in range(nz):
                    z = min_z + k * step_z

                    point = mathutils.Vector((x, y, z))
                    total_tested += 1

                    # 检测点是否在模型内部
                    # 使用ray casting方法：从点向外发射射线，统计与mesh的交点数
                    # 奇数个交点表示在内部，偶数个交点表示在外部

                    # 向+X方向发射射线
                    direction = mathutils.Vector((1.0, 0.0, 0.0))
                    hit_count = 0

                    # 找到所有与射线的交点
                    location = point.copy()
                    max_distance = size_x * 2  # 足够远的距离

                    while True:
                        hit_location, hit_normal, hit_index, hit_distance = bvh.ray_cast(location, direction, max_distance)
                        if hit_location is None:
                            break
                        hit_count += 1
                        # 从击中点稍微向前移动，继续检测
                        location = hit_location + direction * 0.0001
                        max_distance = max_distance - hit_distance - 0.0001
                        if max_distance <= 0:
                            break

                    # 奇数个交点表示在内部
                    if hit_count % 2 == 1:
                        points.append([x, y, z])
                        inside_count += 1

            # 每10%报告进度
            if (i + 1) % max(1, nx // 10) == 0:
                progress = (i + 1) / nx * 100
                print(f"  进度: {{progress:.1f}}% (已测试{{total_tested}}个点，内部点{{inside_count}}个)", flush=True)

        print(f"网格生成完成: 测试了{{total_tested}}个点，保留了{{inside_count}}个内部点", flush=True)

    bm.free()

print(f"提取完成，共 {{len(points)}} 个点", flush=True)

# 输出模型尺寸信息（用于后续缩放）
print(f"SIZE_INFO:{{size_x}}", flush=True)

# 保存点云数据
output_path = r"{os.path.abspath(output_path)}"
output_ext = output_path.lower().split('.')[-1]

if output_ext == "xyz":
    # XYZ格式: x y z (每行一个点)
    with open(output_path, 'w') as f:
        for p in points:
            f.write(f"{{p[0]}} {{p[1]}} {{p[2]}}\\n")
    print(f"✓ 已保存为XYZ格式: {{output_path}}", flush=True)

elif output_ext == "ply":
    # PLY格式
    with open(output_path, 'w') as f:
        f.write("ply\\n")
        f.write("format ascii 1.0\\n")
        f.write(f"element vertex {{len(points)}}\\n")
        f.write("property float x\\n")
        f.write("property float y\\n")
        f.write("property float z\\n")
        f.write("end_header\\n")
        for p in points:
            f.write(f"{{p[0]}} {{p[1]}} {{p[2]}}\\n")
    print(f"✓ 已保存为PLY格式: {{output_path}}", flush=True)

elif output_ext == "json":
    # JSON格式
    data = {{"points": points, "num_points": len(points)}}
    with open(output_path, 'w') as f:
        json.dump(data, f)
    print(f"✓ 已保存为JSON格式: {{output_path}}", flush=True)

print("SUCCESS: Pointcloud extracted", flush=True)
'''

    # 保存临时脚本
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(blender_script)
        script_path = f.name

    try:
        # 执行Blender
        blender_exe = r"D:\blender\blender.exe"
        cmd = [blender_exe, '--background', '--python', script_path]

        print(f"开始转换Blender模型为点云...")
        print(f"  输入文件: {os.path.abspath(blend_file_path)}")
        print(f"  输出文件: {os.path.abspath(output_path)}")

        # 使用Popen实现实时输出
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            bufsize=1,
            universal_newlines=True
        )

        # 实时读取并显示输出
        model_size_x = None
        for line in iter(process.stdout.readline, ''):
            if not line:
                break
            line_stripped = line.strip()

            # 捕获模型尺寸信息
            if line_stripped.startswith('SIZE_INFO:'):
                try:
                    model_size_x = float(line_stripped.split(':')[1])
                except:
                    pass

            if line_stripped and ('找到' in line or '边界框' in line or '尺寸' in line or '网格分辨率' in line or '步长' in line or '进度' in line or '网格生成完成' in line or '提取完成' in line or '已保存' in line or 'SUCCESS' in line):
                print(f"  {line_stripped}", flush=True)

        process.wait()

        # 读取点云数据
        if os.path.exists(output_path):
            points = []
            output_ext = output_path.lower().split('.')[-1]

            if output_ext == "json":
                with open(output_path, 'r') as f:
                    data = json.load(f)
                    points = data.get('points', [])
            elif output_ext in ["xyz", "ply"]:
                with open(output_path, 'r') as f:
                    lines = f.readlines()
                    # 跳过PLY头部
                    start_idx = 0
                    if output_ext == "ply":
                        for i, line in enumerate(lines):
                            if line.strip() == "end_header":
                                start_idx = i + 1
                                break

                    for line in lines[start_idx:]:
                        parts = line.strip().split()
                        if len(parts) >= 3:
                            try:
                                points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                            except:
                                pass

            print(f"\n✓ 点云转换成功!")
            print(f"  点云数量: {len(points)}")
            print(f"  文件大小: {os.path.getsize(output_path)} bytes")

            # 计算点间隔：模型X轴尺寸 / nx
            spacing = None
            if model_size_x:
                spacing = model_size_x / nx
                print(f"  模型X轴尺寸: {model_size_x:.2f}mm")
                print(f"  点间隔: {spacing:.4f}mm")

            return {
                "points": points,
                "num_points": len(points),
                "output_file": os.path.abspath(output_path),
                "spacing": spacing,
                "model_size_x": model_size_x
            }
        else:
            print(f"\n✗ 转换失败: 输出文件不存在")
            return None

    except Exception as e:
        print(f"✗ 执行出错: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        if os.path.exists(script_path):
            os.unlink(script_path)

def scale_pointcloud_spacing(input_path, output_path, original_spacing, target_spacing=4.0):
    """
    缩放点云使点间隔变为指定值

    参数:
        input_path: str, 输入点云文件路径
        output_path: str, 输出点云文件路径
        original_spacing: float, 原始点间隔（mm）
        target_spacing: float, 目标点间隔（mm），默认4.0

    返回:
        dict: {"num_points": int, "scale_factor": float, "output_file": str}
    """
    import numpy as np

    print(f"开始缩放点云...")
    print(f"  输入文件: {input_path}")
    print(f"  输出文件: {output_path}")
    print(f"  原始点间隔: {original_spacing:.4f}mm")
    print(f"  目标点间隔: {target_spacing}mm")

    # 计算缩放比例
    scale_factor = target_spacing / original_spacing
    print(f"  缩放比例: {scale_factor:.4f}")

    # 读取点云
    points = []
    with open(input_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except:
                    pass

    if len(points) == 0:
        print("✗ 点云文件为空")
        return None

    points = np.array(points)

    # 缩放所有点
    scaled_points = points * scale_factor

    # 保存新点云
    with open(output_path, 'w') as f:
        for point in scaled_points:
            f.write(f"{point[0]} {point[1]} {point[2]}\n")

    print(f"\n✓ 缩放完成!")
    print(f"  点数: {len(scaled_points)}")
    print(f"  新点云范围: X[{scaled_points[:, 0].min():.2f}, {scaled_points[:, 0].max():.2f}], "
          f"Y[{scaled_points[:, 1].min():.2f}, {scaled_points[:, 1].max():.2f}], "
          f"Z[{scaled_points[:, 2].min():.2f}, {scaled_points[:, 2].max():.2f}]")

    return {
        "num_points": len(scaled_points),
        "scale_factor": scale_factor,
        "output_file": os.path.abspath(output_path)
    }

# =============================
# 第七部分: 空间描述到density_map转换
# =============================

def get_pointcloud_bbox(points):
    """
    计算点云边界框

    参数:
        points: list, 点云数据 [[x,y,z], ...]

    返回:
        dict: {"min": [x,y,z], "max": [x,y,z]}
    """
    points_array = np.array(points)
    return {
        "min": points_array.min(axis=0).tolist(),
        "max": points_array.max(axis=0).tolist()
    }

def get_pointcloud_centroid(points):
    """
    计算点云质心

    参数:
        points: list, 点云数据 [[x,y,z], ...]

    返回:
        list: [x, y, z]
    """
    return np.mean(points, axis=0).tolist()

def normalize_coordinate(value, min_val, max_val):
    """
    归一化单个坐标值到[0, 1]

    参数:
        value: float, 当前值
        min_val: float, 最小值
        max_val: float, 最大值

    返回:
        float: 归一化后的值 [0, 1]
    """
    if max_val == min_val:
        return 0.5
    return (value - min_val) / (max_val - min_val)

def radial_distance_normalized(point, centroid, max_radius):
    """
    计算归一化径向距离

    参数:
        point: list, [x, y, z]
        centroid: list, 质心坐标 [x, y, z]
        max_radius: float, 最大半径

    返回:
        float: 归一化径向距离 [0, 1]，0=中心，1=边缘
    """
    dist = np.linalg.norm(np.array(point) - np.array(centroid))
    return min(dist / max_radius, 1.0) if max_radius > 0 else 0.0

def apply_constant(value):
    """
    恒定值分布

    参数:
        value: float, 目标值

    返回:
        float: 返回相同的值
    """
    return value

def apply_gaussian_radial(radial_dist, center_value, edge_value, sigma=0.3):
    """
    径向高斯分布

    参数:
        radial_dist: float, 归一化径向距离 [0, 1]，0=中心，1=边缘
        center_value: float, 中心值
        edge_value: float, 边缘值
        sigma: float, 高斯标准差，控制衰减速度 (默认0.3)

    返回:
        float: 计算后的特征值

    公式: value = edge_value + (center_value - edge_value) * exp(-(radial_dist^2) / (2*sigma^2))
    """
    gaussian = np.exp(-(radial_dist ** 2) / (2 * sigma ** 2))
    return edge_value + (center_value - edge_value) * gaussian

def apply_linear(normalized_coord, start_value, end_value):
    """
    线性分布

    参数:
        normalized_coord: float, 归一化坐标 [0, 1]
        start_value: float, 起始值
        end_value: float, 终止值

    返回:
        float: 计算后的特征值
    """
    return start_value + (end_value - start_value) * normalized_coord

def apply_exponential_radial(radial_dist, center_value, decay_rate=2.0):
    """
    径向指数衰减

    参数:
        radial_dist: float, 归一化径向距离 [0, 1]
        center_value: float, 中心值
        decay_rate: float, 衰减速率 (默认2.0)

    返回:
        float: 计算后的特征值

    公式: value = center_value * exp(-decay_rate * radial_dist)
    """
    return center_value * np.exp(-decay_rate * radial_dist)

def build_spatial_prompt(bbox, centroid):
    """构建空间描述解析的系统提示词"""
    # 准备特征范围信息（避免在f-string中使用复杂字典推导）
    feature_ranges_info = {}
    for k, v in FEATURE_RANGES.items():
        feature_ranges_info[k] = {
            "min": v["min"],
            "max": v["max"],
            "median": v["median"]
        }
    feature_ranges_json = json.dumps(feature_ranges_info, indent=2, ensure_ascii=False)

    return f"""你是空间特征分布解析助手。将用户的空间描述转换为结构化配置。

=== 支持的特征名称 ===
- SEA (比吸能): static_comp_SEA_total
- stiffness (刚度): static_comp_K_initial
- peak_force (峰值力): static_comp_Fmax
- yield_force (屈服力): static_comp_yield_force
- total_energy (总能量): static_comp_total_energy
- max_strain (最大应变): static_comp_max_strain
- density (密度): density

=== 支持的分布类型 ===
1. **constant** - 恒定值
   触发词：整体、全部、统一、保持、都是、固定
   参数：value
   示例："整体密度为0.3" → {{"type": "constant", "value": 0.3}}

2. **gaussian_radial** - 径向高斯分布（中心到边缘）
   触发词：中间到两边、中心到边缘、径向、从内到外、内外
   参数：center_value (中心值), edge_value (边缘值), sigma (标准差，默认0.3)
   示例:"中间到两边的刚度为高斯分布，中心1200，边缘200"

3. **linear_x/y/z** - 沿X/Y/Z轴线性分布
   触发词：
     - X轴：从左到右、左右、横向
     - Y轴：从前到后、前后、纵向
     - Z轴：从上到下、上下、竖向、垂直
   参数：start_value, end_value
   示例："从前到后密度线性递减，前端0.5，后端0.2"

4. **exponential_radial** - 径向指数衰减
   触发词：快速衰减、指数递减、指数衰减
   参数：center_value, decay_rate (默认2.0)
   示例："中心到边缘SEA指数衰减，中心值120"

=== 空间坐标系信息 ===
- 点云边界框：
  X轴: [{bbox['min'][0]:.2f}, {bbox['max'][0]:.2f}]
  Y轴: [{bbox['min'][1]:.2f}, {bbox['max'][1]:.2f}]
  Z轴: [{bbox['min'][2]:.2f}, {bbox['max'][2]:.2f}]
- 点云质心: [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]

=== 特征数值范围参考 ===
{feature_ranges_json}

=== 输出格式（严格JSON，不要任何额外文本）===
{{
  "distributions": [
    {{
      "feature": "stiffness",
      "type": "gaussian_radial",
      "center_value": 1200,
      "edge_value": 200,
      "sigma": 0.3
    }},
    {{
      "feature": "density",
      "type": "constant",
      "value": 0.3
    }}
  ]
}}

=== 示例 ===
输入："中间到两边的刚度为高斯分布，中心1200，边缘200；整体SEA为100"
输出：
{{
  "distributions": [
    {{
      "feature": "stiffness",
      "type": "gaussian_radial",
      "center_value": 1200,
      "edge_value": 200,
      "sigma": 0.3
    }},
    {{
      "feature": "SEA",
      "type": "constant",
      "value": 100
    }}
  ]
}}

输入："从前到后密度线性递减0.5到0.2，左右两侧SEA为高斯分布中心120边缘60"
输出：
{{
  "distributions": [
    {{
      "feature": "density",
      "type": "linear_y",
      "start_value": 0.5,
      "end_value": 0.2
    }},
    {{
      "feature": "SEA",
      "type": "gaussian_radial",
      "center_value": 120,
      "edge_value": 60,
      "sigma": 0.3
    }}
  ]
}}

输入："整体刚度500，密度0.3，SEA保持100左右"
输出：
{{
  "distributions": [
    {{
      "feature": "stiffness",
      "type": "constant",
      "value": 500
    }},
    {{
      "feature": "density",
      "type": "constant",
      "value": 0.3
    }},
    {{
      "feature": "SEA",
      "type": "constant",
      "value": 100
    }}
  ]
}}

=== 规则 ===
1. 未明确提及的特征将自动使用数据集中位数作为默认值（由后续代码处理）
2. 所有数值必须在特征范围内，超出范围自动裁剪到边界
3. 如果用户描述模糊，优先选择constant类型
4. sigma参数默认0.3（可根据"快速/缓慢"等词调整为0.1-0.5）
5. decay_rate默认2.0（可根据"快速/缓慢"等词调整）
6. 特征名称支持中英文同义词（如"刚度"/"stiffness"都映射到stiffness）
7. 只输出JSON对象，不要任何解释文字
"""

def parse_spatial_description(user_input, bbox, centroid):
    """
    使用LLM将用户的空间描述转换为结构化配置

    参数:
        user_input: str, 用户的自然语言描述
        bbox: dict, 点云边界框 {"min": [x,y,z], "max": [x,y,z]}
        centroid: list, 点云质心 [x,y,z]

    返回:
        dict: 结构化的特征分布配置
        {
          "distributions": [
            {
              "feature": "stiffness",
              "type": "gaussian_radial",
              "center_value": 1200,
              "edge_value": 200,
              "sigma": 0.3
            },
            ...
          ]
        }
    """
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": build_spatial_prompt(bbox, centroid)
            },
            {
                "role": "user",
                "content": user_input
            }
        ],
        response_format={
            "type": "json_object"
        }
    )

    result = json.loads(response.choices[0].message.content)
    return result

def calculate_point_features(point, distribution_config, bbox, centroid, max_radius):
    """
    根据分布配置计算单个点的所有7个特征值

    参数:
        point: list, [x, y, z]
        distribution_config: dict, LLM解析出的分布配置
        bbox: dict, 点云边界框
        centroid: list, 点云质心
        max_radius: float, 最大半径（用于径向归一化）

    返回:
        dict: 包含x,y,z坐标和7个特征的字典
    """
    result = {
        "x": point[0],
        "y": point[1],
        "z": point[2]
    }

    # 预计算几何属性
    radial_dist = radial_distance_normalized(point, centroid, max_radius)
    norm_x = normalize_coordinate(point[0], bbox["min"][0], bbox["max"][0])
    norm_y = normalize_coordinate(point[1], bbox["min"][1], bbox["max"][1])
    norm_z = normalize_coordinate(point[2], bbox["min"][2], bbox["max"][2])

    # 初始化所有特征为中位数（未指定特征的默认值）
    feature_values = {
        "SEA": FEATURE_RANGES["SEA"]["median"],
        "stiffness": FEATURE_RANGES["stiffness"]["median"],
        "peak_force": FEATURE_RANGES["peak_force"]["median"],
        "yield_force": FEATURE_RANGES["yield_force"]["median"],
        "total_energy": FEATURE_RANGES["total_energy"]["median"],
        "max_strain": FEATURE_RANGES["max_strain"]["median"],
        "density": FEATURE_RANGES["density"]["median"]
    }

    # 根据分布配置计算特征值
    for dist in distribution_config.get("distributions", []):
        feature = dist["feature"]
        dist_type = dist["type"]

        if dist_type == "constant":
            feature_values[feature] = dist["value"]

        elif dist_type == "gaussian_radial":
            feature_values[feature] = apply_gaussian_radial(
                radial_dist,
                dist["center_value"],
                dist["edge_value"],
                dist.get("sigma", 0.3)
            )

        elif dist_type == "linear_x":
            feature_values[feature] = apply_linear(
                norm_x,
                dist["start_value"],
                dist["end_value"]
            )

        elif dist_type == "linear_y":
            feature_values[feature] = apply_linear(
                norm_y,
                dist["start_value"],
                dist["end_value"]
            )

        elif dist_type == "linear_z":
            feature_values[feature] = apply_linear(
                norm_z,
                dist["start_value"],
                dist["end_value"]
            )

        elif dist_type == "exponential_radial":
            feature_values[feature] = apply_exponential_radial(
                radial_dist,
                dist["center_value"],
                dist.get("decay_rate", 2.0)
            )

    # 裁剪到特征范围并映射到CSV列名
    def clip_to_range(feature_name, value):
        """裁剪值到特征的有效范围"""
        if feature_name in FEATURE_RANGES:
            min_val = FEATURE_RANGES[feature_name]["min"]
            max_val = FEATURE_RANGES[feature_name]["max"]
            return max(min_val, min(max_val, value))
        return value

    result["static_comp_SEA_total"] = clip_to_range("SEA", feature_values["SEA"])
    result["static_comp_K_initial"] = clip_to_range("stiffness", feature_values["stiffness"])
    result["static_comp_Fmax"] = clip_to_range("peak_force", feature_values["peak_force"])
    result["static_comp_yield_force"] = clip_to_range("yield_force", feature_values["yield_force"])
    result["static_comp_total_energy"] = clip_to_range("total_energy", feature_values["total_energy"])
    result["static_comp_max_strain"] = clip_to_range("max_strain", feature_values["max_strain"])
    result["density"] = clip_to_range("density", feature_values["density"])

    return result

def generate_density_map_from_description(
    pointcloud_path,
    spatial_description,
    output_path="work/density_map.json",
    verbose=True
):
    """
    从点云文件和空间描述生成density_map.json

    参数:
        pointcloud_path: str, 点云文件路径 (.xyz格式)
        spatial_description: str, 用户的空间描述
        output_path: str, 输出的density_map.json路径
        verbose: bool, 是否显示详细信息

    返回:
        list: density_map数据

    示例:
        generate_density_map_from_description(
            "pointcloud.xyz",
            "中间到两边的刚度为高斯分布，中心1200，边缘200；整体密度0.3；SEA保持100"
        )
    """

    print(f"\n{'='*100}")
    print("开始生成density_map.json")
    print(f"{'='*100}\n")

    # 步骤1: 加载点云数据
    print("[步骤1] 加载点云数据...")
    points = []
    with open(pointcloud_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    continue

    print(f"  ✓ 加载了 {len(points)} 个点")

    if len(points) == 0:
        print("  ✗ 错误：点云文件为空或格式不正确")
        return None

    # 步骤2: 计算点云几何属性
    print("\n[步骤2] 计算点云几何属性...")
    bbox = get_pointcloud_bbox(points)
    centroid = get_pointcloud_centroid(points)

    # 计算最大半径（用于径向归一化）
    max_radius = max([
        np.linalg.norm(np.array(p) - np.array(centroid))
        for p in points
    ])

    if verbose:
        print(f"  边界框: X[{bbox['min'][0]:.2f}, {bbox['max'][0]:.2f}], "
              f"Y[{bbox['min'][1]:.2f}, {bbox['max'][1]:.2f}], "
              f"Z[{bbox['min'][2]:.2f}, {bbox['max'][2]:.2f}]")
        print(f"  质心: [{centroid[0]:.2f}, {centroid[1]:.2f}, {centroid[2]:.2f}]")
        print(f"  最大半径: {max_radius:.2f}")

    # 步骤3: 使用LLM解析空间描述
    print("\n[步骤3] 使用LLM解析空间描述...")
    print(f"  用户输入: {spatial_description}")

    distribution_config = parse_spatial_description(
        spatial_description,
        bbox,
        centroid
    )

    if verbose:
        print(f"  解析结果:")
        print(json.dumps(distribution_config, indent=4, ensure_ascii=False))

    # 步骤4: 为每个点计算特征值
    print("\n[步骤4] 计算每个点的特征值...")
    density_map = []

    for idx, point in enumerate(points):
        point_features = calculate_point_features(
            point,
            distribution_config,
            bbox,
            centroid,
            max_radius
        )
        density_map.append(point_features)

        if verbose and (idx < 3 or idx == len(points) - 1):
            print(f"  点 {idx}: [{point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f}] -> "
                  f"SEA={point_features['static_comp_SEA_total']:.2f}, "
                  f"stiffness={point_features['static_comp_K_initial']:.2f}, "
                  f"density={point_features['density']:.3f}")

    # 步骤5: 保存为JSON
    print("\n[步骤5] 保存density_map.json...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(density_map, f, indent=2, ensure_ascii=False)

    print(f"  ✓ 已保存: {os.path.abspath(output_path)}")
    print(f"  文件大小: {os.path.getsize(output_path)} bytes")

    print(f"\n{'='*100}")
    print("density_map.json 生成完成！")
    print(f"{'='*100}\n")

    return density_map

