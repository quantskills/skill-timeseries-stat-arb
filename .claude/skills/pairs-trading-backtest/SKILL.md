---
name: pairs-trading-backtest
description: Use this skill when the user wants to backtest a statistical-arbitrage / pairs-trading strategy using Backtrader given already-identified pairs and hedge ratios (e.g. "配对交易回测", "pairs trading backtest", "statistical arbitrage backtest", "backtrader 协整策略", "hedge ratio backtest", "PyFolio tear sheet"). Implements the workflow from "Machine Learning for Algorithmic Trading" chapter 09 (07_pairs_trading_backtest.ipynb): load pre-computed pair entry/exit signals + price data, run a Backtrader strategy that opens/closes/rebalances long-short pairs, and extract PyFolio performance data. Does NOT find or select pairs itself — the user must already have a trades table (s1, s2, side, hedge_ratio, period) from a prior cointegration/hedge-ratio analysis.
---

# 配对交易回测 Skill (Backtrader + PyFolio)

参考仓库：`PacktPublishing/Machine-Learning-for-Algorithmic-Trading-Second-Edition_Original`
章节：`09_time_series_models/07_pairs_trading_backtest.ipynb`

## 何时使用

用户已经有一批通过协整检验/Kalman滤波估计出的**股票配对及对冲比率（hedge ratio）**，
想知道按这些信号做多空配对交易的历史表现（收益、回撤、杠杆、持仓数等）。
关键词：pairs trading、statistical arbitrage、配对交易、协整策略回测、backtrader、pyfolio tearsheet。

**本 skill 不负责**：
- 寻找协整的股票对（那是同一章节更早的 notebook，如 `04_cointegration_tests`、
  `05/06_*kalman*` 等，负责生成 hedge ratio 和交易信号）。
- 如果用户还没有配对信号表，先引导他们完成协整检验 + 滚动/Kalman对冲比率估计，
  产出下面「输入数据格式」要求的 `trades` 表，再回到本 skill 做回测。

## 核心方法

1. **输入信号**：一张按日期索引的 `trades` 表，每行是一次开仓/平仓指令：
   `s1, s2, side, hedge_ratio, period`（`side`：`1`=做多价差，`-1`=做空价差，`0`=平仓）。
2. **加仓逻辑（`Pair` dataclass）**：每个配对独立记录两腿的名义头寸、执行状态、
   入场/出场价差、盈亏。做多价差 = 买 s1、按 `hedge_ratio` 卖空 s2（做空价差相反）。
3. **策略执行（`StatisticalArbitrageCointegration` 策略）**：
   - 每个新增的多/空信号按等权分配组合价值（`target_value = portfolio_value / 目标头寸数`）开仓两腿。
     ⚠️ 这里的 `target_value` 是分给**一条腿**的，对冲腿的名义金额是额外叠加的。
     所以同时持有的配对数越少、杠杆越高：只有 1 个配对时，单腿就吃掉 100% 净值，
     总名义敞口可达净值的 2~4 倍。实测在只有 1~2 个并发配对时中位杠杆 4.6 倍、账户被打穿；
     并发配对数上到 2~8 个后杠杆回到正常区间。**用本 skill 前先确认信号表能产生足够多的并发配对**，
     或自行在 `enter_pairs` 里加名义敞口上限。
   - 在**每个交易日**（不只是有信号的日子）对已有配对盯市，检查回撤是否超过 `risk_limit`
     （默认 `-20%`，触发即强制平仓）；回撤 = 配对盈亏 / 开仓时两腿的**总名义金额**。
   - 头寸再平衡（`adjust_pairs`）只在有新信号的交易日执行（此时 `target_value` 才会更新）。
   - 平仓信号（`side=0`）直接平掉对应配对的两腿仓位。
   - 所有订单状态、执行价格记录到 CSV 日志，便于事后核对。
4. **绩效提取**：用 `backtrader.analyzers.PyFolio` 拿到 `returns / positions / transactions / gross_lev`，
   再用 PyFolio 生成收益、杠杆、持仓数等图表和统计量。

## 输入数据格式

需要一个 HDF5 store（或两个 CSV），包含：

- **trades**（默认 key `pair_trades`）：以日期为索引，列为
  `s1`（标的1代码）, `s2`（标的2代码）, `side`（1做多/-1做空/0平仓）,
  `hedge_ratio`（对冲比率）, `period`（该配对的形成期标识，用于区分同一对股票在不同时间段的多次交易）。
  **`hedge_ratio` 必须为正数**，定义为价差 `spread = s1 - hedge_ratio * s2` 中的系数：
  做多价差 = 买 1 份 s1 + 卖空 `hedge_ratio` 份 s2。
  如果你的比率来自协整向量 `[1, -beta]`（即负数），传入前要取反；脚本检测到非正值会告警。
- 同一个 `(s1, s2, period)` 在**同一天**既有开仓又有平仓信号时，平仓先执行、且会因为此时尚无持仓而失败，
  随后的开仓则会留到下一个信号才平。生成信号表时应避免同日 open+close 撞车。
- **prices**（默认 key `prices`）：`MultiIndex(ticker, date)`，列为
  `open, high, low, close, volume`，需覆盖 `trades` 中出现的所有标的、且时间跨度覆盖交易期间。

若用户没有 HDF5，可提供两个 CSV：
- 交易 CSV：列 `date, s1, s2, side, hedge_ratio, period`
- 价格 CSV：列 `ticker, date, open, high, low, close, volume`

**价格也可以不提供**：加 `--panda-prices` 让脚本直接从 **panda_data**
（见 `dataResourcesPandaAi.md`）取日线，标的清单和日期区间自动从 `trades` 表推导，
用户只需要给出信号表。

## 执行方式

优先直接运行本 skill 目录下的 `scripts/pairs_backtest.py`，而不是从零现写代码：

```bash
python scripts/pairs_backtest.py --store backtest.h5 --cash 1000000 --risk-limit -0.2 --out backtest_report.png
```

或使用 CSV：

```bash
python scripts/pairs_backtest.py --trades-csv trades.csv --prices-csv prices.csv --out backtest_report.png
```

或只给信号表，价格从 panda_data 取：

```bash
python scripts/pairs_backtest.py --trades-csv trades.csv --panda-prices --asset stock --out backtest_report.png
```

主要参数：
- `--store`：HDF5 文件路径，需含 `--trades-key`（默认 `pair_trades`）和 `--prices-key`（默认 `prices`）两个数据集。
- `--trades-csv` / `--prices-csv`：以 CSV 代替 HDF5 store（二选一，与 `--store` 互斥）。
- `--panda-prices`：价格改从 panda_data 取（`get_stock_daily` / `get_index_daily` / `get_hk_daily` / `get_us_daily`），
  用 `--asset stock|index|hk|us` 选接口；标的与日期区间由 `trades` 表自动推导，
  凭据来自 `--panda-user/--panda-password` 或环境变量 `PANDA_USER` / `PANDA_PASS`。
  `trades` 表里的代码要用对应市场的格式：A股 `000001.SZ`、港股 `0700.HK`、美股 `AAPL`（用错格式会静默返回 0 行）。
- `--cash`：初始资金，默认 `1000000`。
- `--risk-limit`：单个配对价差回撤触发强平的阈值，默认 `-0.2`（即 -20%）。
- `--log-file`：逐笔订单日志 CSV 路径，默认 `bt_log.csv`。
- `--out-store`：保存 `returns/positions/transactions/gross_lev/metrics/traded_pairs` 的输出 HDF5，默认 `backtest_results.h5`。
- `--out`：绩效图 PNG 路径，默认 `backtest_report.png`。

脚本会打印：
- 回测耗时与最终组合价值。
- PyFolio `perf_stats`（年化收益、夏普、最大回撤、Calmar 等）。
- 平均杠杆、平均同时持有的配对数。

并保存一张包含「组合累计收益」「多/空配对持仓数量」「杠杆」三个子图的 PNG，
以及一个包含 `returns/positions/transactions/gross_lev/metrics/traded_pairs` 的 HDF5 结果文件
（可再用 `pyfolio.create_full_tear_sheet(returns, positions=positions, transactions=transactions)` 生成完整报告）。

## 依赖

```bash
pip install backtrader pyfolio-reloaded pandas numpy matplotlib seaborn tables panda_data
```

- 本仓库原书用的是较老的 `pyfolio`（对新版 pandas 有兼容问题），推荐用社区维护的 `pyfolio-reloaded`。
- HDF5 读写需要 `tables`（PyTables）。

## 结果解读要点（回复用户时提醒）

- 这是**逐配对市场中性**策略：每个配对同时做多一腿、做空另一腿（按 hedge ratio 加权），
  组合层面的多空头寸通常大致对冲，杠杆（`gross_lev`）体现的是总名义敞口而非方向性风险。
- `risk_limit` 是配对层面的止损，不是组合层面的；触发频率高说明协整关系不稳定或 hedge ratio 估计滞后。
  它拦不住组合层面的杠杆风险——上面提到的并发配对数太少导致的敞口过大，`risk_limit` 无能为力。
- 价格数据要覆盖到**最后一个信号之后若干个交易日**：backtrader 的订单在下一根 bar 成交，
  如果价格正好截止在最后一个平仓信号当天，那笔平仓单永远不会成交、回测会带着未平头寸结束。
  用 `--panda-prices` 时脚本已自动多取 15 个自然日；自备 CSV/HDF5 时需要自己留出余量（脚本会告警）。
- `adjust_pairs` 每日按最新价格再平衡两腿头寸比例，保持名义中性；交易成本/滑点未在本策略中显式建模，
  实盘表现通常会低于回测（真实换手成本更高）。
- 若 PyFolio 的 `gross_lev` 长期显著大于 1，说明组合总敞口（多腿+空腿）超过净值本身，需要关注保证金/杠杆约束。
