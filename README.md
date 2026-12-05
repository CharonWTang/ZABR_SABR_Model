# Capstone：SABR / ZABR 模型

这个项目用 SABR、MR-SABR 和 ZABR 模型模拟远期利率，并比较终端分布、期权价格和隐含波动率。项目也包含解析近似和市场波动率校准。

## Notebook

| 文件 | 内容 |
| --- | --- |
| `Notebook/Simulate_result.ipynb` | 参数实验汇总：比较 SABR 的 `nu`、`rho`、`beta`，MR-SABR 的均值回复参数，以及 ZABR 的 `gamma` 和变化的 `beta`；部分实验会先匹配 ATM 波动率。 |
| `Notebook/SABR_Analytical_Distribution.ipynb` | 设置一组参数，选择解析法或 Monte Carlo 法，绘制 SABR 终端分布。 |
| `Notebook/Compare_SABR_MC_vs_Analytical.ipynb` | 用相同参数比较 Monte Carlo 与解析近似，查看分布、期权价格和隐含波动率，并比较运行时间。 |
| `Notebook/Analytic_Market_Calibration_Template.ipynb` | 读取 `data/` 中的市场波动率，分别校准 ZABR 和 Hagan SABR，比较拟合结果；也包含 Hagan 拟合 ZABR 生成的波动率点。 |

## Python 文件与方法

| 文件 | 用途 / 方法 |
| --- | --- |
| `src/simulator.py` | **Monte Carlo 模拟**：模拟 SABR、MR-SABR、ZABR 及 beta 变化模型的路径。 |
| `src/analyticalZABR.py` | **解析法**：通过期权价格样条计算终端分布；当前解析实现适用于 `gamma=1` 且无均值回复的情形。 |
| `src/hagan.py` | **Hagan 近似公式**：计算 SABR 隐含波动率、期权价格和对应密度。 |
| `src/calibration.py` | **校准工具**：包含 ATM 波动率匹配，以及用解析模型拟合市场波动率的校准器。 |
| `src/plot_compare.py` | **比较和绘图**：整理模拟结果，绘制分布、价格和波动率；也提供解析法与模拟法的对比接口。 |
| `src/animated_pdf_plotly_download.py` | **交互动画**：生成分布、期权价格和隐含波动率随时间变化的 Plotly 动画。 |
| `src/__init__.py` | 将 `src` 标记为 Python 包。 |

## 数据和输出

- `data/10T20E.csv`、`data/30E10T.csv`：市场波动率数据，供校准 notebook 使用。
- `Notebook/sabr_vs_mrsabr_density.html`：已保存的交互式分布图。

Notebook 可从项目根目录或 `Notebook/` 目录打开运行。
