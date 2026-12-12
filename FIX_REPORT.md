# 因子研究修复记录

## 范围与版本

分支 fix/second-audit，起点 main 641780ce72a6c0afbf81ea158330ec35ca436465，终点 38f9dc3789b74a52c8aa730641d2341f7d06c70e。以下按提交列出全部修改。

```
c1a2138 F-1: describe entry-date filtering and residual survivorship bias

README.md
README.zh-CN.md
e092ef9 F-3: document all three holdout looks and timestamp limits

README.md
README.zh-CN.md
f0c1394 F-2: prevent future missing quotes from rewriting portfolio NAV

README.md
README.zh-CN.md
backtest.py
capstone/portfolio.py
tests/test_audit.py
vol/portfolio.py
7a73b44 F-4: accrue observed bill rates and compare excess Sharpe

README.md
README.zh-CN.md
capstone/engine.py
capstone/rates.py
experiments/irx_comparison.py
experiments/results/irx_saved_comparison.csv
metrics.py
tests/test_audit.py
vol/targeting.py
44ee006 F-6: bind prediction caches to data, spec and fold calendars

README.md
README.zh-CN.md
capstone/engine.py
tests/test_audit.py
fba6b68 F-7: specify physical isolation for future price archives

README.md
README.zh-CN.md
2a7d25c F-5: document separate portfolio and overlay turnover costs

README.md
README.zh-CN.md
f35affd F-8: separate stock label screening from SPY volatility forecasts

README.md
README.zh-CN.md
44d6d88 F-9: describe optional external timestamps for paper records

README.md
README.zh-CN.md
ecd6f61 F-7: document the isolated development snapshot and cutoff checks

README.md
README.zh-CN.md
113a63c F-2: verify full development NAV and weekly compounding

README.md
README.zh-CN.md
experiments/results/dev_nav_check.csv
38f9dc3 F-4: report full development cash accrual and excess Sharpe

README.md
README.zh-CN.md
experiments/results/dev_irx_comparison.csv
experiments/results/dev_weekly_comparison.csv
```

## 逐项验证

- F-1，原表名暗示使用完整时点股票池。核对 pipeline、engine、universe，改为当前名单加买入日过滤。排名、去均值标签和训练仍含未来成分，缺剔除和退市公司。偏差方向和幅度未证实。
- F-3，核对 git log 与 COMMIT_MAP。S7、最终规格、次日开盘依次为三次查看，冻结规格只运行一次。11 月 20 日 18:35:56 规格、18:43:19 阶段 A、18:46:27 结果，历史重写后本地时间不能独立验证执行时间。上述均为表述核对，无新回测。
- F-2，原期末有效性掩码会抹掉已经实现的日收益。日周统一按最后已知估值向前计价，缺报价不交易，恢复时计入跨缺口变动。同步修复 vol/portfolio.py 中相同的期末掩码，避免原日周测试和周回测出现两套规则。缺失不等于退出，确认退出须另有结算依据。周、双周缺价路径前缀、恢复报价、漂移、成本和日周复利测试通过。原加载器前五日已填充的价格无法标出停牌。
- F-4，已先检查保存文件。三个日收益 CSV 只有 date、main、v1、v2、v3、SPY、SPY_VT 和 EW，另两个开盘对照也只有收益，JSON 是平均仓位。未用平均仓位还原交易。保留集主策略、Qwen、SPY_VT 仍为零现金收益旧口径。正利率通常提高闲置资金收益，净影响还取决于仓位漂移、调仓带和成本。新增可选现金计息和超额夏普接口，旧调用默认不变。开发期用真实 ^IRX 重跑，保留集本次未重算，合成组合另测收息、周末、信号滞后、漂移、缺利率拒绝及夏普。
- F-6，旧预测缓存仅按名称命中。新键含清单 SHA256、X/y 哈希、规格哈希和折分日期边界及日历哈希。读取时核对元数据和预期日期及股票，多余、缺失、重复或越界拒绝。临时目录合成测试覆盖命中、清单/规格/折分/特征变化与篡改。旧缓存未读取或覆盖。
- F-7，按补充授权完成开发期物理隔离。独立账户权限仍为建议。原守卫、加载器和缓存未变。
- F-5，核对组合与仓位层。首日底层建仓收益被移位丢弃，外层再建仓。同日两层费用未抵消。原规则未动，沿用已有成本测试。
- F-8，核对 fut_ok 用未来五日填充状态，影响个股标签筛选。未估计真实覆盖率。独立 SPY 波动率预测 16.7% 不受该筛选影响，未重算。
- F-9，仅文档讨论外部时间戳与可选自动推送，未运行模拟盘或启用推送。

## F-7 物理隔离方案的开发期部分

按补充授权仅一次从原目录做日期筛选写出，运行命令为 `python -I -B "$D/isolate.py"`。源文件只读。原价格文件含跨界行组，Arrow 过滤可能在内存解码混合数据页。除文件级 SHA-256 和筛选所需读取外，未对截止日及以后记录做分析、统计、打印或写出。输出禁用字典编码，回读逐行验证日期无空值且严格早于 2024-11-01。源价格 SHA-256 为 `d5d7d292c795d00f5d580d2b9000317bac4a672f155eaf49cc2d166c7a050ad2`。逐文件源哈希含 Qwen 各分片见 data/cache/dev/manifest.json。

|副本|行数|起日|止日|副本 SHA-256|
|---|---:|---|---|---|
|prices.parquet|2253066|2005-01-03|2024-10-31|0186b48ddb1690d1c482c6eed5bd4bfde7afb654f23112d770cd81edfe74514e|
|filings.parquet|62813|2015-01-02|2024-10-31|0ab3100e7d234dd2679d9fe7110bb724f777eb5777f8e1281bc495c0855d6e50|
|scores.parquet|19468|2015-01-07|2024-10-31|3db589d09eb04ba8e3a0795d082c6c3a30d089e8dadc500a1f0a3dee5b6970fb|
|entries.parquet|463|1957-03-04|2024-09-23|5286991e492df7c9df8fa6c49c6d94af7e73e2fdf83bcdf73a98d86e81bc366c|
|irx.parquet|5014|2004-12-01|2024-10-31|f9a87eb7923c72749ece8cfb4efaadd68cb604074acd1094d3a0c749eaea3be6|

价格含 SPY。成分按 date_added，公告按 available_date，评分按符合日期的公告 accession 对应，利率按报价时间过滤。波控用持仓篮子或 SPY 的 EWMA，无需 VIX。隔离后只使用经哈希和截止日校验的副本及其新生成预测。旧开发期汇总仅用于核对。严禁使用默认加载器复跑。

## 完整开发期实验

28 个滚动窗口，5 年训练、5 日隔离、半年测试。预测 2011-01-03 至 2024-10-31，动量、岭回归、LightGBM 和加入原文 Qwen 评分的 LightGBM 各 1,636,383 条。种子 42。冻结规格 fda75f5b063dfddd，主策略买入前 10%，双周调仓，目标 15%，调整带 5 个百分点，单边 10 bp。共同日收益 2011-01-11 至 2024-10-31，共 3,475 日。

F-2 先固定零利率，8 个篮子各 721 周，日复利与周收益最大误差 1.78e−15，新旧篮子单日差异上限同量级。14 行收尾指标误差小于 1e−10。S6 的 21 行年化收益、波动、夏普、最大回撤均复现。合成例证明修复有效，实际样本没有可见的净值修订。

F-4 按实际报价计息，按未舍入值计算差额。收益及相对 SPY 的差额均为百分点。SPY 满仓收益不变，因此两者变动幅度相同。现金利息提高了波控组合收益，扣除无风险利率后夏普下降。入指过滤的主策略仍落后 SPY，完整成分池的结果仍受幸存者偏差影响。

|股票池与组合|CAGR 旧 → 新|相对 SPY 旧 → 新|两者变化|夏普 旧 → 新|夏普变化|
|---|---|---|---:|---|---:|
|full main|14.26% → 14.64%|+0.71% → +1.10%|+0.382|0.998 → 0.934|-0.064|
|full v1_step1_weekly|19.51% → 19.51%|+5.96% → +5.96%|+0.000|0.794 → 0.747|-0.047|
|full v2_no_voltarget|22.40% → 22.40%|+8.85% → +8.85%|+0.000|0.890 → 0.843|-0.047|
|full v3_plus_qwen|13.18% → 13.57%|-0.37% → +0.02%|+0.388|0.931 → 0.867|-0.064|
|full SPY|13.55% → 13.55%|+0.00% → +0.00%|+0.000|0.831 → 0.757|-0.074|
|full SPY_VT|11.21% → 11.35%|-2.34% → -2.20%|+0.143|0.916 → 0.825|-0.090|
|full EW|17.76% → 17.76%|+4.21% → +4.21%|+0.000|0.996 → 0.926|-0.070|
|pit main|10.08% → 10.33%|-3.47% → -3.22%|+0.256|0.747 → 0.675|-0.073|
|pit v1_step1_weekly|11.18% → 11.18%|-2.37% → -2.37%|+0.000|0.539 → 0.490|-0.049|
|pit v2_no_voltarget|15.92% → 15.92%|+2.37% → +2.37%|+0.000|0.701 → 0.653|-0.049|
|pit v3_plus_qwen|9.44% → 9.72%|-4.11% → -3.83%|+0.286|0.707 → 0.637|-0.070|
|pit SPY|13.55% → 13.55%|+0.00% → +0.00%|+0.000|0.831 → 0.757|-0.074|
|pit SPY_VT|11.21% → 11.35%|-2.34% → -2.20%|+0.143|0.916 → 0.825|-0.090|
|pit EW|15.26% → 15.26%|+1.71% → +1.71%|+0.000|0.889 → 0.818|-0.071|

S6 满仓收益不变，周无风险收益由日收益复利得到，按 52 周年化。多空诊断不计融资。

|组合|旧夏普|超额夏普|变化|
|---|---:|---:|---:|
|12-1 动量 · 每周|1.006|0.948|-0.057|
|12-1 动量 · 每两周|1.038|0.980|-0.057|
|12-1 动量 · 缓冲区 20%|1.001|0.944|-0.057|
|pit::12-1 动量 前10%（扣 10bp）|0.753|0.691|-0.062|
|岭回归 · 每周|0.639|0.595|-0.044|
|岭回归 · 每两周|0.785|0.740|-0.045|
|岭回归 · 缓冲区 20%|0.720|0.676|-0.044|
|pit::岭回归 前10%（扣 10bp）|0.541|0.496|-0.045|
|LightGBM · 每周|0.787|0.741|-0.046|
|LightGBM · 每两周|0.887|0.840|-0.047|
|LightGBM · 缓冲区 20%|0.836|0.790|-0.046|
|pit::LightGBM 前10%（扣 10bp）|0.530|0.483|-0.047|
|SPY|0.865|0.787|-0.078|
|等权股票池（不扣成本）|1.009|0.938|-0.071|
|pit::等权股票池（不扣成本）|0.902|0.829|-0.072|

新增汇总在 experiments/results/ 下的 dev_nav_check.csv、dev_irx_comparison.csv、dev_weekly_comparison.csv。无新增图。临时脚本全文附后。复验时只提取 dev_inputs.py、check.py、weekly.py 到新的系统临时目录 D，将三者中的 dev_run_01 统一换为未用过的目录名。沿用下方测试的环境与工作目录。保留现有隔离副本，无需再运行一次性脚本。

```zsh
git show 641780c:capstone/portfolio.py > "$D/before.py"
PYTHONPATH="$PWD" python -Bu "$D/dev_inputs.py" lgbm:price lgbm:price+qwen_raw momentum:price ridge:price
PYTHONPATH="$PWD" python -Bu "$D/check.py"
PYTHONPATH="$PWD" python -Bu "$D/weekly.py"
```

按顺序核对新目录 nav.csv、rates.csv、weekly.csv 和以上三份汇总。

## 数字对照

以下为此前已保存的保留集对照，补充验收未重算。下表是另列的可核实满仓行。原文件 511 天，首笔缺起始日，两列仅比较余下 510 个区间。只改超额收益分母与分子，原始 CAGR 相同。差按未舍入结果计算。

|组合|旧→新 CAGR|旧夏普|超额夏普|变化|
|---|---|---|---|---|
|V1|16.53%→16.53%|0.650|0.519|−0.131|
|V2|19.57%→19.57%|0.741|0.608|−0.133|
|SPY|13.64%→13.64%|0.841|0.603|−0.238|
|EW|12.48%→12.48%|0.854|0.587|−0.266|

不能把 510 区间的结果直接与首页 511 天比较，不能据此宣称策略胜出。F-2 合成例首段原整期被置平仅扣费为 −0.1%，新值为 1.1×0.999−1=9.89%，增加 9.99 个百分点；不代表历史影响。

## 测试与复现

静态检查 pytest.ini、conftest、导入及实际调用。只选择合成面板、日期、数值计算和临时缓存路径。测试禁用自动加载插件及字节码写入，原仓库只复用解释器。没有修改已有断言。

```zsh
cd ~/Project/factor_lab_fix
export PATH="$PWD/../factor_lab/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -o addopts='' -q -p no:cacheprovider tests/test_{audit,cv,data,data_manifest,env,features,labels,models_backtest,vol_features,vol_models_eval,vol_targeting}.py --deselect=tests/test_data.py::test_split_adjusted_prices_are_continuous --deselect=tests/test_data.py::test_real_cache_shape_and_no_holdout_by_default --deselect=tests/test_vol_features.py::test_vix_cache_excludes_holdout
```

收集 139，主动排除 4，执行 135，通过 135，失败 0，正常跳过 0，耗时 8.63 秒。排除拆股连续性两例、真实面板形状一例（会走全期夹具）、VIX 全期读取一例。另 12 个文件未收集，未计入跳过或排除项数。capstone 两个可能访问受限入口，paper 四个为模拟盘，regime 和 text_network 含真实面板，另四个 text 文件与本轮无关。日期切分测试只构造日期，不访问行情。

^IRX 从 Yahoo Finance 下载，2004-12-01 至 2026-11-19，5528 个时间戳含 5 个空报价，使用实际 Close。SHA256 为 4c32d0d16d34591bc048cc6369d1e62c27d871a623fa414310f5e7e7c1a892c4。新环境可在独立工作树缓存不存在时下载。

```sh
curl -fsSL -A 'Mozilla/5.0' 'https://query1.finance.yahoo.com/v8/finance/chart/%5EIRX?period1=1101859200&period2=1795132800&interval=1d' -o data/cache/irx_yahoo.json
```

区间起日前最近有效收盘，报价除 100，按 91 天贴现券 P=1−91d/360，实际日历日数 n 计 P^(−n/91)−1。周末同计，未编造任何报价。收益按 252 年化，超额日收益样本标准差。此前保留集对照的输入仅 experiments/results/capstone_holdout_daily_pit.csv 中许可的满仓日收益。新增结果 experiments/results/irx_saved_comparison.csv，无新增图。合成数据生成种子 0，打平键 42。

## 未完成与新发现

F-2、F-4 完整开发期验收通过。未解锁或重算保留集。已存日收益无法还原每日仓位，主策略保留集 6.4% 和 0.49 仅适用于零现金利息。F-7 尚未部署系统权限隔离，通用加载器仍可能访问混合文件。没有新增待修复编号。

原工作目录 main 641780c、领先远端 6 个提交，原有未跟踪 SECOND_AUDIT.md 和一页纸总结.md 不变。工作树无链接至原缓存，未解锁、未跑保留期脚本，未写入原缓存、模拟盘、规格、预注册或已有结果。新增文件只在独立工作树。


## Git 检查

main 与起点一致。无未提交的跟踪文件改动，未改审计报告，未推送或合并。生成本报告前的状态如下。

```
## fix/second-audit
?? FIX_REPORT.md
```

## 附录 isolate.py

```python
"""Single-use filter. Run from factor_lab_fix with -I -B."""
import hashlib, json, datetime as dt
from pathlib import Path
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pyarrow.csv as csv

root = Path.cwd().resolve()
assert root == Path.home()/'Project/factor_lab_fix'
src = root.parent/'factor_lab/data/cache'
dst = root/'data/cache/dev'
assert dst.resolve() == dst
dst.mkdir(exist_ok=False)
cut = dt.datetime(2024,11,1)
log = {}

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def write(name, table, field, inputs):
    out = dst/name
    with out.open('xb') as f:
        pq.write_table(table.replace_schema_metadata(None), f, use_dictionary=False)
    verify = pq.read_table(out, columns=[field])[field]
    assert verify.null_count == 0 and len(verify) and pc.all(pc.less(verify,cut)).as_py()
    log[name] = dict(rows=len(verify), first=str(pc.min(verify).as_py()), last=str(pc.max(verify).as_py()),
                     sha256=sha(out), sources={p.name:sha(p) for p in inputs})
    print(name, len(verify), log[name]['first'], log[name]['last'], flush=True)

price = src/'prices.parquet'
write('prices.parquet', ds.dataset(price,format='parquet').to_table(filter=ds.field('date')<cut),
      'date',[price])
filing = src/'edgar/filings_8k.parquet'
filings = ds.dataset(filing,format='parquet').to_table(filter=ds.field('available_date')<cut,
          columns=['accession','tickers','available_date','reaction_date','is_earnings','acceptance_et'])
write('filings.parquet',filings,'available_date',[filing])
# Scores have no market date. Filter by accession of eligible announcements.
dir_ = src/'text_scores/Qwen_Qwen2.5-7B-Instruct__a09a35458c__qwen-v2-nf4__raw'
parts=sorted(dir_.glob('part-*.parquet'))
eligible=filings['accession'].combine_chunks()
scores=ds.dataset(parts,format='parquet').to_table(columns=['accession','sentiment','scored_at'],
        filter=ds.field('accession').isin(eligible))
dates=pc.take(filings['available_date'],pc.index_in(scores['accession'],value_set=eligible))
write('scores.parquet',scores.append_column('available_date',dates),'available_date',parts)
members=src/'sp500_constituents.csv'
cons=csv.read_csv(members,convert_options=csv.ConvertOptions(include_columns=['ticker','date_added'],
            column_types={'ticker':pa.string(),'date_added':pa.timestamp('ns')}))
write('entries.parquet',cons.filter(pc.less(cons['date_added'],cut)),'date_added',[members])
irx=root/'data/cache/irx_yahoo.json'
series=json.loads(irx.read_text())['chart']['result'][0]
assert series['meta']['symbol']=='^IRX'
pairs=[(dt.datetime.utcfromtimestamp(t),v) for t,v in zip(series['timestamp'],series['indicators']['quote'][0]['close'])
       if t<1730419200]
write('irx.parquet',pa.table({'date':[t for t,v in pairs],'close':[v for t,v in pairs]}),'date',[irx])
with (dst/'manifest.json').open('x') as out:
    json.dump(log,out,indent=2)

```

## 附录 dev_inputs.py

```python
from pathlib import Path
import hashlib, json
import pandas as pd
import config
from data.loader import to_panel
from data.universe import universe_mask
from features import build_features
from labels import make_labels
from pipeline import Dataset
from capstone.data import Bundle, holdout_unlocked
from capstone import spec
from text.features import event_table, sentiment_features
from text.config import EDGAR_START
from models import MODELS, walk_forward_predict

root=config.CACHE_DIR/'dev'
assert root.resolve()==root and not holdout_unlocked()
manifest=json.loads((root/'manifest.json').read_text())

def read(name,field='date'):
    path=root/(name+'.parquet')
    assert path.resolve()==path
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==manifest[path.name]['sha256']
    df=pd.read_parquet(path)
    assert df[field].lt(config.HOLDOUT_START).all()
    return df

def bundle():
    panel=to_panel(read('prices'))
    assert str(panel.dates[-1].date())=='2024-10-31'
    mask=universe_mask(panel, panel.tickers)
    X=build_features(panel, mask)
    ds=Dataset(panel, mask, X, make_labels(panel,mask).reindex(X.index),panel.dates[config.FEATURE_WARMUP_DAYS:])
    b=Bundle('dev',ds,config.HOLDOUT_START,constituents=read('entries','date_added'))
    assert len(b.splits)==28 and str(b.test_dates[0].date())=='2011-01-03'
    return b

def train(b,model,features):
    X=b.ds.X
    if features=='price+qwen_raw':
        filings=read('filings','available_date')
        scores=read('scores','available_date').sort_values('scored_at',kind='stable').drop_duplicates('accession').sort_index()
        events=event_table(scores.rename(columns={'sentiment':'score'}),filings)
        events=events[events.available_date>=pd.Timestamp(EDGAR_START)].reset_index(drop=True)
        S=sentiment_features(events,b.ds.panel.dates,b.ds.mask)
        X=X.join(S).fillna({c:.5 for c in S.columns})
    pred,info=walk_forward_predict(MODELS[model],X,b.ds.y,b.splits,verbose=True)
    assert pred.index.get_level_values('date').unique().equals(b.test_dates)
    assert len(info)==28 and len(pred)==1636383
    return pred

if __name__=='__main__':
    import sys
    target=config.CACHE_DIR/'dev_run_01'
    target.mkdir(exist_ok=True)
    b=bundle()
    for tag in sys.argv[1:]:
        model,features=tag.split(':')
        print(model,features,flush=True)
        p=train(b,model,features)
        with (target/(model+'_'+features+'.parquet')).open('xb') as out:
            p.to_frame('pred').to_parquet(out)
        print('finished',tag,len(p),flush=True)

```

## 附录 check.py

```python
from dev_inputs import *
from capstone import engine as e
from capstone.rates import cash_returns
from experiments.irx_comparison import compare
import numpy as np, before
b=bundle()
adj=b.ds.panel.adj_close
target=config.CACHE_DIR/'dev_run_01'
def pred(name):
    p=pd.read_parquet(target/(name+'.parquet')).pred
    assert len(p)==1636383 and p.index.get_level_values('date').unique().equals(b.test_dates)
    return p
ps={k:pred('lgbm_'+k) for k in ['price','price+qwen_raw']}
results=Path('experiments/results')
archive=json.loads((results/'capstone_dev.json').read_text())['table']
nav=[]
def run(tag,rate):
    uni=b.universe(None if tag=='full' else tag)
    series={}
    for s in spec.STRATEGIES:
        p=ps[s.features]
        r=e.run_strategy(b,s,p,universe=uni,risk_free=rate)
        series[s.key]=r.daily
        if rate is None:
            q=e.restrict(p,uni)
            rb=e.rebal_dates(b,q)
            args=dict(top_frac=s.top_frac,cost_bps=spec.COST_BPS,every=s.every,buffer_frac=s.buffer_frac)
            old=before.daily_long_only(e.to_wide(q),adj,rb,**args)
            ref=e.backtest_long_only(e.to_wide(q),adj,rb,**args)
            d=r.port.daily
            comp=(1+d).groupby(np.searchsorted(rb[1:],d.index)).prod()-1
            err=np.max(np.abs(comp.to_numpy()-ref.returns.to_numpy()))
            assert err<1e-10 and d.index.equals(old.daily.index)
            print(tag,s.key,err,(d-old.daily).abs().max())
            nav.append([tag,s.key,len(comp),err,(d-old.daily).abs().max()])
    idx=e.common_index(list(series.values()))
    series['SPY']=e.spy_daily(b,idx)
    series['SPY_VT']=e.spy_vol_target(b,idx,risk_free=rate)
    series['EW']=e.equal_weight_daily(b,e.rebal_dates(b,e.restrict(ps['price'],uni)),uni)
    df=pd.DataFrame(series).loc[idx]
    print(tag,len(idx),idx[0],idx[-1])
    assert idx[-1]==pd.Timestamp('2024-10-31') and df.notna().all().all()
    return df
zero={tag:run(tag,None) for tag in archive}
pd.DataFrame(nav,columns=['universe','strategy','weeks','max_compound_error','max_daily_change_vs_old_basket']).to_csv(target/'nav.csv',index=False)
for tag,z in zero.items():
    for key,a in zip(z,archive[tag].values(),strict=True):
        now=e.perf(z[key],z.SPY)
        print(tag,key,{k:now[k]-a[k] for k in now if k in a and abs(now[k]-a[k])>1e-10})
x=read('irx')
quotes=pd.Series(x.close.to_numpy(),index=x.date.dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()).dropna()
rf=cash_returns(b.ds.panel.dates,quotes)
out={}
for tag,z in zero.items():
    f=run(tag,rf)
    t=compare(z,f,rf)
    for k in ['zero','IRX']:
        t['vs_SPY_'+k]=t['CAGR_'+k]-t.loc['SPY','CAGR_'+k]
    print(t)
    out[tag]=t
pd.concat(out,names=['universe','strategy']).to_csv(target/'rates.csv')

```

## 附录 weekly.py

```python
from dev_inputs import *
from experiments import common as c
from capstone import engine as e
from capstone.rates import cash_returns
from backtest import equal_weight_returns
from metrics import perf_stats
b=bundle()
ds=b.ds
pit=b.universe('pit')
target=config.CACHE_DIR/'dev_run_01'
archive=json.loads(Path('experiments/results/s6_backtest.json').read_text())
x=read('irx')
quotes=pd.Series(x.close.to_numpy(),index=x.date.dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None).dt.normalize()).dropna()
rf=cash_returns(ds.panel.dates,quotes)
rows=[]
def record(name,r,ls=False):
    old=archive[name]
    now=c.perf_row(r)
    delta=max(abs(old[k]-now[k]) for k in ['年化收益','年化波动','夏普','最大回撤'])
    print(name,len(r),delta)
    rows.append([name,len(r),delta,old['年化收益'],now['年化收益'],old['夏普'],now['夏普'],None if ls else perf_stats(r,52,wr)['sharpe']])
for m in c.MODEL_ORDER:
    p=pd.read_parquet(target/(m+'_price.parquet')).pred
    assert p.index.get_level_values('date').unique().equals(b.test_dates)
    rb=c.eval_dates(p,ds)
    wr=(1+rf).cumprod().loc[rb].pct_change().iloc[1:]
    label=c.LABELS[m]
    for desc,kw in [('每周',{}),('每两周',dict(every=2)),('缓冲区 20%',dict(buffer_frac=config.BUFFER_FRAC))]:
        record(label+' · '+desc,c.portfolio(p,ds,**kw).returns)
    q=e.restrict(p,pit)
    record('pit::'+label+' 前10%（扣 10bp）',c.portfolio(q,ds).returns)
    record('ls_'+m,c.long_short(p,ds),True)
    record('pit::'+label+' 多空（不扣成本）',c.long_short(q,ds),True)
record('SPY',c.spy(p,ds))
record('等权股票池（不扣成本）',c.equal_weight(p,ds))
record('pit::等权股票池（不扣成本）',equal_weight_returns(pit,ds.panel.adj_close,rb))
pd.DataFrame(rows,columns=['strategy','weeks','max_abs_change_zero','CAGR_archive','CAGR_rerun','Sharpe_archive','Sharpe_rerun','Sharpe_IRX']).to_csv(target/'weekly.csv',index=False)

```
