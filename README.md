# 跨行业联动异常监测框架

论文《面向股票市场系统性风险的跨行业联动异常监测框架》的全部计算代码.

## 内容

- `graphspecad.py`: 核心方法 (相关图、归一化 Laplacian 谱基、多尺度岭回归残差、分量能量), 仅依赖 NumPy.
- `paper/scripts/finance_case_graphspecad.py`: 数据抓取与主方法 (联动图、谱基、多尺度残差与 HBOS 密度评分); 生成主方法的区块 bootstrap 置信区间、分量消融 (附录表 A10)、联动图统计与主要边 (附录表 A2、A3)、标签与参数稳健性 (附录表 A5、A9), 并绘制图 1 与附录图 A1.
- `paper/scripts/finance_revision_experiments.py`: 文献指标对照、配对区块 bootstrap、Newey-West 回归、预先定义的事件库与随机基线、板块先验图与超参数网格、机制验证、行业口径标签、可复现细节表.
- `paper/scripts/make_revision_paper_tables.py`: 把上述输出整理为论文中的表格, 并绘制图 2 与附录图 A2、A3.
- `paper/scripts/temporal_robustness.py`: 固定校准起点、滚动验证窗口的稳健性表 (附录表 A6).
- `paper/data/industry_sector_map.csv`: 80 个行业到 15 个板块的映射 (板块先验图与 DY 总溢出指数使用).

## 运行

```bash
pip install -r requirements.txt
# 1. 抓取数据并运行主方法 (首次运行需联网, 通过 AKShare 抓取同花顺行业指数与沪深300; 抓取后缓存在 paper/data/)
python paper/scripts/finance_case_graphspecad.py --refresh-data
# 2. 对照与检验: 文献指标、配对区块 bootstrap、事件库等 (约 1 分钟)
python paper/scripts/finance_revision_experiments.py
# 3. 论文表格与图 (中间结果在 paper/results/, 论文用表写入 paper/tables/)
python paper/scripts/make_revision_paper_tables.py
# 4. 多时段稳健性表
python paper/scripts/temporal_robustness.py
```

协议: 校准期 2014-01-03 至 2019-12-31, 验证期 2020-01-02 至 2026-04-30; 所有阈值仅由校准期分数的 0.99 分位确定; 事件库规则、外部事件锚定日、板块映射、HAC 滞后阶数与超参数网格均在脚本中写定. 论文数值基于 2026-05-04 抓取的数据快照, 由附录表 A1 所列软件环境 (Python 3.8、numpy 1.19、scikit-learn 0.23 等) 计算; 重新抓取的数据若被数据源修订, 或使用较新版本的数值库, 个别数值可能出现微小差异.

## 许可证

MIT, 见 [LICENSE](LICENSE).
