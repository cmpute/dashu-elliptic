# AGENTS.md

给在这个仓库干活的 agent（和人）：怎么构建、有什么规矩、**动了什么之后哪里要重新 tune**。

仓库两个 crate：`ecpp/`（`dashu-ecpp`，ECPP 素性证明）和 `monty-cuda/`（GPU 梯乘，`dashu-monty-cuda`）。
性能待办在 `ecpp/PERF.md`；设计文档（PLAN.md）已完成，删了，git 历史里有。

## 构建与测试（只有 release）

```sh
# 带 GPU 引擎的二进制（compat 驱动的 LD_LIBRARY_PATH 不能少）
LD_LIBRARY_PATH=/usr/local/cuda/compat/lib.real cargo build --release --features gpu -p dashu-ecpp --examples
# 二进制在 target/release/examples/ecpp；子命令 prove / descend / verify / is-prime / log

cargo test --release -p dashu-ecpp                                   # CPU 测试
LD_LIBRARY_PATH=… DASHU_ECPP_TEST_GPU=1 cargo test --release --features gpu -p dashu-ecpp   # 含 GPU
```

- **永远不跑 debug 测试**（慢两个数量级，若干测试在 debug 下直接超时）。
- `.cargo/config.toml` 默认 `-C target-cpu=native`，且开了 dashu-int 的 `fma-ntt`：产物不可移植，换机器要重编。
- 改动之后，证书是回归的硬标准：同一个 n、种子、线程数，证书的步骤段（`[1]`..`[n]`）必须逐字节相同；整份文件只差 `Created` 一行、`[Running Times (Wall-Clock)]` 段和 `[Comments]` 里的 Engine 行——`ecpp prove` 默认写这三处的实时内容（2026-12-21 起），时间和硬件每次都变。CPU 引擎和 GPU 引擎的证书在步骤段上也要逐字节相同（Engine 行随引擎而异）。`Certificate::to_primo()`（`PrimoInfo::default()`）仍然只写步骤，不带这三处。

## 规矩

- `monty-cuda/` 一行不改（另有人维护；需要它配合的优化在 PERF.md 里标了"不在本仓库改"）。
- 不对 `ecpp/` 的文件跑 rustfmt：风格照周围代码，注释是简短的英文，行长不设限；`monty-cuda/src/host.rs` 永远不格式化。
- 不入 git 的：`.zcode/`、用户的 `cert*`、`check.gp` 等演示文件。提交：一行总结 + 正文（英文），**不 push**，除非明确说了。
- 版本号各 crate 自己的：workspace 里不放 `version`，`ecpp/Cargo.toml` 和 `monty-cuda/Cargo.toml` 各写各的（0.2.1 起如此），发哪个 crate 的版就升哪个，两边不连坐。
- 不在文件系统根目录下搜索（这台机器挂了网络目录，全盘 find/grep 会卡死）。
- 上游 crate 用 git pin（工作区 `Cargo.toml` 的 `[patch.crates-io]`）；升上游要跑全套测试并重看"实现段的计时"（有过一次升级后单线程实现 60 s → 95 s 没定位的先例）。

## 大的改动之后，哪里要重新 tune

这里的多数常数是**这台机器的实测**（2×L20，24 线程配额，Xeon Gold 6462C，rustc 1.100，
fma-ntt 开）。改了乘法后端、GPU 内核、算法或换了机器，下面的表就是过时的，要重量。

| 改了什么 | 要重 tune 的 | 在哪 | 怎么量 |
|---|---|---|---|
| 换机器 / 换 GPU 型号 | `eta.rs` 的全部表（`TOP_GPU/TOP_CPU`、`SHAPE_*`、`FIRST`、`POOL`、`CHECKS`、`VERIFY`、`GAIN`）；`AUTO_GPU_BITS`；`ALTERNATE_BITS` | `ecpp/src/eta.rs`、`engine/mod.rs`、`prove.rs` | 见下面"怎么量" |
| dashu-int / fma-ntt / 大数乘除 | `TOP_CPU`、`SHAPE_CPU`、`POOL`、`FIRST`；`cst::tune` 的 tdivexp 列；`disc::scalar_multiplication` 的系数；`AUTO_GPU_BITS`（CPU 侧快了交叉点会移） | `eta.rs`、`params.rs`、`disc.rs`、`engine/mod.rs` | 整证明对照 + 微基准（乘、除、BPSW 对 GMP 的比值变了就要跟） |
| monty-cuda 的内核 | `TOP_GPU`、`SHAPE_GPU`、`CHECKS`；`gpu.rs` 的 `HOST_POWER`/`KERNEL_POWER`（挑批的代价模型）、`POW_WAVE`（一波平到 192）、`WIDE_POW_BITS`（18_000）、`ladder_shape` | `eta.rs`、`engine/gpu.rs` | `pow_bench`（它的 PLAN）、一层的阶检验对 CPU 同层 |
| 扫描 / 评分 / 池的算法 | `eta.rs::GAIN`（每层平均增益）；`scan.rs::PATIENCE`（40）、评分里扫描代价的权重；`params.rs::MIN_PRIME`（4.0）、`cst::tune`；`downrun.rs::BACKTRACKS`（1）；`scan.rs::delta`（tdivexp/2+1，最小增益） | `eta.rs`、`scan.rs`、`params.rs`、`downrun.rs` | 十个随机素数的平均/最慢（链长、下行、单步最贵），每改一个旋钮一组 |
| 调度（交替 / 后台作业） | `ALTERNATE_BITS`（2048）；`Scheduler::limit_of`（`b_max` 只量过 threads/2）；抢占做没做（PERF.md 第 3 条） | `prove.rs`、`schedule.rs` | 两阶段对交替，同一批素数；4 线程和 24 线程都要 |
| 验证器 | `eta.rs::VERIFY` | `eta.rs` | 整证明的 verify_ms（注意它超线性：4096 位 0.37 s → 10000 位 9.5 s） |
| 类多项式的数值（dashu-ball / 精度公式） | `disc::cost` 里塔和 H_D 数值的单价；`kummer_wanted` 的取舍阈值；`root_finding` 的常数（扩域那段是低估的，PERF.md 第 11 条） | `disc.rs` | 对着实测的塔/H_D 用时回归（现有测试要求 25% 以内） |

### 怎么量

- **整证明**：`ecpp prove N --engine cpu|gpu0 --log FILE`，位数 1000/2000/3000/4096/5000/6646/8192
  各两个种子，机器空闲。日志的 `level_ms/trees_ms/eta_ms/lost_ms`、总结里的 `pool_ms/verify_ms`
  就是全部原料；`ecpp log FILE` 最后一行直接给 ETA 在 10/25/50/75/90% 处的实际误差。
- **`AUTO_GPU_BITS`**：同一批素数 `--engine cpu` 对 `--engine gpu0`，找交叉（2026-12-20 实测
  在 2500–3000，取了 3000）。CPU 引擎 1000–2000 位更慢是正常的（开 GPU 的 70–170 ms 和每层往返）。
- **计时示例**：`examples/timing.rs`。**坑**：每个位数的素数从同一个种子依次抽，素数取决于
  命令行上位数的列表——两次对照必须给一样的列表。
- **ETA 的表**：形状表按 b/bits₀ 分桶取中位数，顶层的表取顶层十分位层的中位数；
  `PRIOR_LEVELS = 3` 是速率先验的权重——先验只管头几个层，换机器后靠它自己收敛，不用改。
- **验收线**：改 tune 参数，看平均和最慢（最慢比平均重要：单步最贵的一次实现决定尾巴）；
  ETA 的误差以 `ecpp log` 的输出为准，开头的 −20% 到 −30% 是已知的，别按它调表。
