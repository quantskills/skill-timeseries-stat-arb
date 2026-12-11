---
name: garch-volatility
description: Use this skill when the user wants to forecast financial return volatility using ARCH/GARCH models (e.g. "预测波动率", "forecast volatility", "GARCH model", "ARCH effect test", "conditional heteroskedasticity"). Implements the four-step workflow from "Machine Learning for Algorithmic Trading" chapter 09 (03_arch_garch_models.ipynb): prepare returns, test for ARCH effects, fit a GARCH-family model, forecast and diagnose. Triggers on requests to model/forecast volatility for stocks, indices, or other return series.
---

# GARCH 波动率预测 Skill

参考仓库：`PacktPublishing/Machine-Learning-for-Algorithmic-Trading-Second-Edition_Original`
章节：`09_time_series_models/03_arch_garch_models.ipynb`

## 何时使用

用户要求对某个金融时间序列（股票、指数、汇率等）的收益率做波动率建模/预测，
关键词如：ARCH、GARCH、条件异方差、波动率预测、volatility forecasting。

## 核心方法（四步法）

1. **数据准备**：取价格序列，计算对数收益率并放大100倍（`np.log(price).diff().dropna() * 100`），
   使其数值尺度适合 `arch` 库估计（避免优化器收敛问题）。
2. **ARCH 效应检验**：
   - 画收益率及其平方的自相关图（ACF/PACF），观察是否有显著自相关 → 波动率聚集迹象。
   - 用 Ljung-Box Q 统计量（`statsmodels.tsa.stattools.acf` + `q_stat`）检验收益率平方序列的
     自相关是否显著非零；显著则说明存在 ARCH 效应，适合上 GARCH 类模型。
   - 可选：先拟合一个简单 ARMA 模型给均值方程，再对残差做上述检验。
3. **模型估计**：用 `arch.arch_model` 拟合，核心参数：
   - `vol`：`'Garch'`（标准GARCH）、`'Arch'`、`'Egarch'`（非对称杠杆效应）、`'Harch'` 等。
   - `p`, `q`：GARCH 的 ARCH 项和 GARCH 项阶数，常用 `p=1, q=1`。
   - `mean`：均值方程，`'Constant'`（默认）或 `'AR'`（配合 `lags=`）、`'Zero'`。
   - `dist`：残差分布，`'normal'`、`'t'`（学生t分布，厚尾更贴近金融数据）、`'skewt'`。
   - 用 `model.fit(update_freq=5, disp='off')` 拟合，`results.summary()` 查看系数与显著性。
4. **诊断与预测**：
   - 检查标准化残差（`results.resid / results.conditional_volatility`）是否还有 ARCH 效应残留
     （标准化残差平方的 Ljung-Box 检验应不显著）。
   - 用 `results.forecast(horizon=N, reindex=False)` 做多步波动率预测，
     取 `.variance` 开根号得到预测的条件标准差（即年化前的日波动率）。
   - 可视化：实际收益率、条件波动率（`results.conditional_volatility`）、未来预测波动率区间。

## 执行方式

优先直接运行本 skill 目录下的 `scripts/garch_forecast.py`，而不是从零现写代码：

```bash
python scripts/garch_forecast.py --symbol 000300.SH --asset index --start 20180101 --p 1 --q 1 --dist t --horizon 10
```

主要参数：
- `--symbol`：标的代码，通过 **panda_data** 取日线收盘价（见 `dataResourcesPandaAi.md`）。
- `--asset`：走哪个 panda_data 日线接口，`stock`（`get_stock_daily`，A股，默认）/ `index`（`get_index_daily`，指数）/
  `hk`（`get_hk_daily`，港股）/ `us`（`get_us_daily`，美股）。
  **各市场代码格式不同**（用错格式接口静默返回 0 行）：
  A股 `000001.SZ` / `600519.SH`；指数 `000300.SH`；港股 4 位数字加后缀 `0700.HK`（不是 `00700.HK`）；
  美股为裸代码 `AAPL`（不带 `.O` / `.N` 后缀）。
- `--start` / `--end`：日期，`YYYYMMDD` 或 `YYYY-MM-DD`（`--end` 默认今天）。
  超过 5 年的区间会自动拆成多次请求（接口单次上限 5 年）。
- `--panda-user` / `--panda-password`：panda_data 账号；也可用环境变量 `PANDA_USER` / `PANDA_PASS`。
- `--csv`：本地价格 CSV 路径（需含日期索引列 + 一列收盘价，用 `--price-col` 指定列名，默认 `Close`），
  与 `--symbol` 二选一。
- `--vol`：`Garch` / `Egarch` / `Arch` / `Harch`，默认 `Garch`。
- `--p --q`：模型阶数，默认 `1 1`。
- `--mean`：`Constant` / `AR` / `Zero`，默认 `Constant`。
- `--dist`：`normal` / `t` / `skewt`，默认 `t`。
- `--horizon`：向前预测的步数（交易日），默认 `10`。
- `--out`：输出图片路径，默认 `garch_forecast.png`。

脚本会打印：
- ARCH 效应检验结果（收益率平方的 Ljung-Box p 值）
- 模型 `summary()`
- 未来 N 步的年化波动率预测表
并保存一张包含「收益率」「历史条件波动率」「未来波动率预测」三个子图的 PNG。

## 依赖

```bash
pip install arch statsmodels pandas numpy matplotlib seaborn panda_data
```

取数前必须先登录：脚本会自动调用 `panda_data.init_token(username, password)`，
凭据来自 `--panda-user/--panda-password` 或环境变量 `PANDA_USER` / `PANDA_PASS`；
未登录时 panda_data 会抛 `ClientNotInitializedError`。

如果环境连不上 panda_data 服务，让用户提供本地价格 CSV，用 `--csv` 参数传入。

## 结果解读要点（回复用户时提醒）

- GARCH 系数 `alpha[1] + beta[1]` 越接近 1，说明波动率冲击的持续性越强（长记忆）。
- 若拟合后标准化残差仍存在显著 ARCH 效应，建议提高 `p`/`q` 或换用 `Egarch`/`Harch`。
- 金融收益率通常厚尾，`dist='t'` 或 `'skewt'` 往往比 `'normal'` 拟合更好（对比 AIC/BIC）。
- 预测的是**条件方差/波动率**，不是收益率方向，不能直接用于判断涨跌。
