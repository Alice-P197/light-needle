# Light Needle Simulation / 光针相位元件仿真

用一片**纯相位元件**把高斯光整形为轴向平坦的“光针”（light needle / Bessel-type focal line）。代码包含相位设计优化、标量近轴 Fresnel 仿真与结果图。

## 结果一览

| 指标 | 结果 |
|---|---|
| 平顶区长度 | **14 mm**（18–32 mm） |
| 横向 FWHM | **约 11 µm**（18 / 25 / 32 mm 处为 10.7 / 11.0 / 11.1 µm） |
| 轴向 PV 起伏 | **3.3%** |
| 轴向 std / mean | **0.65%** |
| 轴向 min / max | **0.968** |
| 第一旁瓣 / 主峰 | **16.2%** |
| 相位边缘 OPD | **63.7 waves** |

![xz 强度分布](results/fig1_xz_intensity.png)

*图 1：光针的 xz 强度分布。虚线之间为设计平顶区 18–32 mm。*

![轴向与横向剖面](results/fig2_profiles.png)

*图 2：左：轴上强度；右：z = 25 mm 处的横向剖面。*

![相位元件](results/fig3_phase_element.png)

*图 3：左：全口径折叠相位；中：中心 ±0.45 mm 放大；右：解包裹径向 OPD。*

## 设计方法

- 入射：高斯光束，腰斑 1 mm；相位元件半径 2 mm。
- 相位：`φ(r) = -k ∫₀ʳ θ(r′) dr′`，θ(r) 为局部会聚角。
- 优化：θ(r) 在 8 个径向节点上线性插值，用 L-BFGS-B 最小化平顶区轴向强度的 `std/mean`，并加很小的平滑正则。初值为均匀轴锥 θ = 0.02 rad。
- 仿真：柱坐标标量 Fresnel 衍射积分（J₀ 核），旋转对称。

## 快速开始

依赖 Python 3.10+、numpy、scipy、matplotlib：

```bash
pip install -r requirements.txt
python light_needle_sim.py
```

首次运行会自动优化相位（约 1 分钟），结果缓存到 `results/phase_design.json`；之后约 30–40 秒完成仿真与出图。

常用参数：

```bash
# 改波长和平顶区
python light_needle_sim.py --wavelength-nm 532 --flat-start-mm 20 --flat-end-mm 34

# 强制重新优化相位
python light_needle_sim.py --reoptimize

# 查看全部参数
python light_needle_sim.py --help
```

默认产物写入 `results/`：

- `fig1_xz_intensity.png`：xz 强度分布
- `fig2_profiles.png`：轴向 + 横向剖面
- `fig3_phase_element.png`：相位分布
- `light_needle_data.npz`：数值数据
- `summary.json`：参数与指标
- `phase_design.json`：相位设计缓存

## 适用条件与局限

- 标量、近轴、旋转对称模型；本设计工作 NA ≈ 0.02，近轴近似合适。高 NA 光针需改用矢量衍射（Richards–Wolf）。
- 理想连续相位，未包含加工量化、对准误差、波长带宽与材料色散；做成实际器件前需要 tolerance 分析。
- 第一旁瓣约 16.2%，是贝塞尔型光针的典型特征；对旁瓣敏感的应用可加环形振幅 apodization 或做二维相位优化。
- 光针长度与横向宽度、工作角、口径之间存在权衡；本仓库给出的是一个工作点。

## 文件结构

```
light-needle/
├── light_needle_sim.py          # 仿真与相位优化
├── requirements.txt
├── README.md
└── results/
    ├── fig1_xz_intensity.png
    ├── fig2_profiles.png
    ├── fig3_phase_element.png
    ├── light_needle_data.npz
    ├── phase_design.json
    └── summary.json
```
