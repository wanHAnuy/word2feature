# 晶格结构自动设计系统

基于AI的晶格结构自动化设计工具，支持从自然语言描述到3D模型的全流程生成。

---

## 📂 项目结构

```
Auto_check_1/
├── word2feature.ipynb          # 主工作流Notebook
├── ai_function.py              # 核心AI功能函数库
├── feature_extract.py          # 仿真数据特征提取
├── range.py                    # 特征范围统计
├── structure_set.py            # 晶格结构定义
├── GeJsonl_static.py           # 静态数据生成
├── data_viewer.py              # 数据可视化工具
├── all_features.csv            # 晶格单元力学特征数据库
└── work/                       # 输出文件目录
```

---

## 🚀 核心功能

### 流程1：语言描述 → 单个晶格单元3D模型
**输入**: 自然语言描述性能需求
**输出**: 最佳匹配的单个晶格单元Blender模型

**示例**:
```
输入: "需要轻质高效的结构，SEA大于60，初始刚度较大"
输出: work/BCC_4_0p5_6.blend
```

**工作流程**:
1. LLM提取特征约束（SEA、density、stiffness等）
2. 从特征数据库中匹配最佳样本
3. 生成单个晶格单元的Blender 3D模型

---

### 流程2：点云 + 空间描述 → 异构晶格3D模型
**输入**: 点云文件 + 空间性能分布描述
**输出**: 异构晶格结构Blender模型

**示例**:
```
输入点云: work/pointcloud.xyz
空间描述: "中间到两边的刚度为高斯分布，中心1200，边缘200；整体密度为0.3；SEA保持在100左右"
输出模型: work/lattice.blend
```

**工作流程**:
1. 加载点云数据
2. LLM解析空间分布描述，生成density_map.json
3. 为每个点匹配最优晶格单元
4. 创建包含621个独立cell的统一Blender模型

---

## ⚙️ 预处理步骤

在运行主流程前，需先生成特征数据：

```bash
# 1. 从仿真数据提取特征
python feature_extract.py

# 2. 生成特征范围统计
python range.py
```

生成文件: `all_features.csv` - 包含所有晶格单元的力学特征数据

---

## 📊 特征参数

系统支持以下力学特征约束:

- **SEA** (比吸能): 能量吸收效率
- **stiffness** (初始刚度): 结构抗变形能力
- **density** (密度): 材料轻量化指标
- **peak_force** (峰值力): 最大承载力
- **yield_force** (屈服力): 塑性变形起始力
- **total_energy** (总能量): 总吸收能量
- **max_strain** (最大应变): 最大变形量

---

## 🔧 支持的晶格结构类型

- **BCC** (Body-Centered Cubic)
- **BCCZ** (BCC with Z enhancement)
- **AFCC** (Augmented FCC)
- **Diamond** (钻石结构)

每种结构支持多种参数组合：
- Cell Size: 4.0
- Radio: 0.4~0.5
- Slider: 6~8

---

## 🎨 空间分布类型

系统支持以下空间分布模式:

### 1. 恒定分布 (constant)
```
整体SEA为100，密度为0.3，刚度为500
```

### 2. 径向高斯分布 (gaussian_radial)
```
中间到两边的刚度为高斯分布，中心1200，边缘200
```

### 3. 轴向线性分布 (linear_x/y/z)
```
从前到后密度线性递减，前端0.5，后端0.2
```

---

## 🛠️ Blender模型转点云

如果有现成的Blender模型，可转换为点云:

```python
convert_blender_to_pointcloud(
    blend_file_path="work/BCC_4_0p5_6.blend",
    output_path="work/pointcloud_from_bcc.xyz",
    nx=100  # X方向采样点数
)
```

支持自动缩放至目标点间隔(默认4mm)。

---

## 📈 匹配算法

使用加权欧几里得距离进行样本匹配:

1. **特征归一化**: 所有特征缩放到[0,1]区间
2. **优先级加权**: 用户指定的优先级特征权重×10
3. **距离计算**: 计算归一化特征向量的欧氏距离
4. **结果排序**: 返回距离最小的Top-N样本

---

## 📋 输出文件

### 单晶格模型
- `work/{sample_name}.blend` - Blender模型文件

### 异构晶格模型
- `work/density_map.json` - 点云特征映射文件
- `work/lattice.blend` - 异构晶格Blender模型

### 可视化
- 点云3D可视化（matplotlib）
- 力学特征匹配度报告

---

## 🧪 测试示例

完整测试流程见 [word2feature.ipynb](word2feature.ipynb)，包含:

1. ✅ 语言描述提取特征约束
2. ✅ 最佳样本匹配 (准确度66.67%)
3. ✅ 单晶格Blender模型生成
4. ✅ Blender模型转点云
5. ✅ 径向高斯分布density_map生成
6. ✅ 621个异构cell统一建模

---

## 💡 技术特点

- **AI驱动**: 使用LLM进行自然语言理解和特征提取
- **多尺度**: 支持单晶格和异构晶格两种场景
- **参数化**: 基于力学特征数据库的智能匹配
- **可视化**: 完整的3D模型生成和点云可视化
- **扩展性**: 易于添加新的晶格类型和分布模式

---

## 🔗 依赖环境

- Python 3.x
- Blender (需配置环境变量)
- numpy, matplotlib
- AI API (用于LLM调用)

---

## 📝 开发状态

**当前进度**: ✅ 完成
- 流程1: 单晶格模型生成
- 流程2: 异构晶格模型生成
- 点云转换和缩放
- 空间分布解析和应用

**测试结果**:
- 621个点异构建模成功
- 径向高斯分布验证通过
- 匹配准确度: 66.67% (2/3特征达标)
