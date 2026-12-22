# AGENTS.md

给在这个仓库干活的 agent（和人）：怎么构建、有什么规矩、**动了什么之后哪里要重新 tune**。

仓库两个 crate：`ecpp/`（`dashu-ecpp`，ECPP 素性证明）和 `monty-cuda/`（GPU 上的 Montgomery 模乘、模幂和梯乘，`dashu-monty-cuda`）。
ecpp 的性能待办在 `ecpp/PERF.md`，它的设计文档（PLAN.md）已完成、删了，git 历史里有。`monty-cuda/PLAN.md` 还在用：第 13 节是实现记录和这台机器上的测量数据，改了 monty-cuda 的内核或接口要跟着写。

## 构建与测试（只有 release）

```sh
# ecpp：带 GPU 引擎的二进制（compat 驱动的 LD_LIBRARY_PATH 不能少）
LD_LIBRARY_PATH=/usr/local/cuda/compat/lib.real cargo build --release --features gpu -p dashu-ecpp --examples
# 二进制在 target/release/examples/ecpp；子命令 prove / descend / verify / is-prime / log

cargo test --release -p dashu-ecpp                                   # CPU 测试
LD_LIBRARY_PATH=… DASHU_ECPP_TEST_GPU=1 cargo test --release --features gpu -p dashu-ecpp   # 含 GPU

# monty-cuda：要 nvcc，build.rs 把 fatbin 编进 crate（默认档约 70 秒、57 MB；开发时加
# DASHU_MONTY_CUDA_PROFILE=min DASHU_MONTY_CUDA_LADDER_MAX_L=4）
LD_LIBRARY_PATH=… cargo build --release -p dashu-monty-cuda --examples
cargo test --release -p dashu-monty-cuda                             # 主机测试，不要 GPU
LD_LIBRARY_PATH=… DASHU_MONTY_CUDA_TEST_GPU=1 cargo test --release -p dashu-monty-cuda   # 含 GPU
```

- **永远不跑 debug 测试**（两个 crate 都是：慢两个数量级，若干测试在 debug 下直接超时）。
- 不带 `--features gpu` 的 `cargo test -p dashu-ecpp` 会把 `target/release/examples/ecpp` 重编成没有 GPU 引擎的版本，之后再跑带 `--features gpu` 的 build 还报"已完成"不重编（`touch ecpp/examples/ecpp.rs` 再 build）：跑完 CPU 测试要量 GPU 的证明，先重编。
- monty-cuda 的 GPU 测试用 `DASHU_MONTY_CUDA_TEST_DEVICE=n` 选卡；`agrees_with_gmp_ecm` 默认忽略（要 GMP-ECM 的残数文件，它的 README 写了用法）。
- monty-cuda 的静态检查：`cargo clippy --release -p dashu-monty-cuda --all-targets -- -D warnings`、`cargo fmt -p dashu-monty-cuda -- --check`、`cargo doc -p dashu-monty-cuda`。
- monty-cuda 的基准 `pow_bench`、`ladder_bench`、`shape_bench`（`cargo run --release -p dashu-monty-cuda --example 名字`）要在空闲的 GPU 上跑，机器被别的任务占着时量出来的数不能用。变换族（16384 位以上）的位数是 16384、20480、24572、32768、49152、65536、81884；`ladder_bench` 里 schoolbook 的 Weierstrass 梯乘一条曲线在 16384 位要 9 秒、50000 位以上要几分钟，用 `DASHU_MONTY_CUDA_BENCH_COUNTS=1,64`、`DASHU_MONTY_CUDA_BENCH_REPS=1`、`DASHU_MONTY_CUDA_BENCH_NOHOST=1` 限制，在变换族的形状上量用 `DASHU_MONTY_CUDA_BENCH_SHAPE=nLG,B`。
- `.cargo/config.toml` 默认 `-C target-cpu=native`，且开了 dashu-int 的 `fma-ntt`：产物不可移植，换机器要重编。
- 改动之后，证书的回归标准是**合法**：同一个 n、种子、线程数跑出来的证书要能通过 `ecpp verify`，步骤段（`[1]`..`[n]`）不要求逐字节相同（2026-12-21 放宽：动了扫描、评分或参数，路径就跟着变，都是合法的证书）。只动实现、不动数值的改动，步骤段照旧不变；变了要先说出是哪一处改的，再说没问题。整份文件本来就有三处每次都不同：`Created` 一行、`[Running Times (Wall-Clock)]` 段和 `[Comments]` 里的 Engine 行（`ecpp prove` 默认写实时内容，2026-12-21 起）。CPU 引擎和 GPU 引擎的步骤段要相同，引擎不该影响路径（Engine 行随引擎而异）。`Certificate::to_primo()`（`PrimoInfo::default()`）仍然只写步骤，不带这三处。
- monty-cuda 的回归标准：GPU 测试逐项对照主机。动手之前先跑一遍记下当时的数（2026-12-21 是 50 项通过、1 项忽略，其中 `tests_nmul` 是变换族的），改完原有的一项都不能少。

## 规矩

- 风格按 crate 来。`ecpp/` 不跑 rustfmt：风格照周围代码，注释是简短的英文，行长不设限。`monty-cuda/` 跑 rustfmt（`cargo fmt --check` 要干净），crate 根有 `#![warn(missing_docs)]`，公开项都要有文档注释，注释是英文；`monty-cuda/src/host.rs` 永远不格式化。
- `monty-cuda/kernels/gm/` 是从上游 `~/gmp-ecm-gpu-stage1` 原样拿来的文件，不改。升级只换整个文件，在 `monty-cuda/NOTICE` 记出处、commit 和 SHA-256，重跑 GPU 测试。自己写的内核放 `kernels/` 下别的文件，融合内核的边界证明写进文件头（`ladder_weier.cuh`、`pow.cuh` 是样子）。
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
| dashu-int / fma-ntt / 大数乘除 | `TOP_CPU`、`SHAPE_CPU`、`POOL`、`FIRST`；`cst::tune` 的 tdivexp 列；`params::primorial_pieces`（剩余树按 e 的分片数，树快了最有的片数会变）；`disc::scalar_multiplication` 的系数；`AUTO_GPU_BITS`（CPU 侧快了交叉点会移） | `eta.rs`、`params.rs`、`disc.rs`、`engine/mod.rs` | 整证明对照 + 微基准（乘、除、BPSW 对 GMP 的比值变了就要跟） |
| monty-cuda 的内核 | `TOP_GPU`、`SHAPE_GPU`、`CHECKS`；`gpu.rs` 的 `HOST_POWER`/`KERNEL_POWER`（挑批的代价模型）、`POW_WAVE`（一波平到 192；变换族的到 64 才平，最长的变换一个 ring 装 92）、`WIDE_POW_BITS`（18_000）、`NMUL_MIN_BITS` 和 `nmul_ms`/`ring_ms`（变换族按形状的代价表，`pow_shape` 拿它对 `KERNEL_POWER` 比着选形状）、`ladder_shape`；monty-cuda 自己的选型规则（`shape.rs` 的 `suggest`、`suggest_pow`、`suggest_ladder`、`suggest_nmul`）、窗口 `build.rs::pow_window`、变换族模幂的幂表存变换还是存数字（`kernels/nmul_kernels.cuh` 的 `dmc_nm_pow_table`，和 `shape::pow_table_hats` 必须一致） | `eta.rs`、`engine/gpu.rs`、`monty-cuda/src/shape.rs` | `pow_bench`（变换族也在里面）、`ladder_bench`（数记在 `monty-cuda/PLAN.md` 第 13 节）、一层的阶检验对 CPU 同层 |
| 扫描 / 评分 / 池的算法 | `eta.rs::GAIN`（每层平均增益）、`eta.rs::POOL`（建池时间）；`params::dmax_bits`（判别式上界，cm 的规则；`class_data` 的代价按它的 3/2 次方涨）、`POOL_HMAX`/`POOL_OMAX`（准入，池的大小卡在这里）；`scan.rs::PATIENCE`（40）、评分里扫描代价的权重；`params.rs::MIN_PRIME`（4.0）、`cst::tune`；`downrun.rs::BACKTRACKS`（1）；`scan.rs::delta`（tdivexp/2+1，最小增益） | `eta.rs`、`scan.rs`、`params.rs`、`downrun.rs` | 十个随机素数的平均/最慢（链长、下行、单步最贵），每改一个旋钮一组 |
| 调度（交替 / 后台作业） | `ALTERNATE_BITS`（2048）；`Scheduler::limit_of`（8192 位上量过 6 到 24：12 以上是平的，以下作业排队；大尺寸和 4 线程上没量）；抢占做没做（PERF.md 第 3 条） | `prove.rs`、`schedule.rs` | 两阶段对交替，同一批素数；4 线程和 24 线程都要 |
| 扫描里一批要试多少个候选（命中位置的分布） | `POW_WAVE`：变换族的波越大每个实例越便宜，但平均第 64 个候选就命中（PERF.md 第 9 条） | `ecpp/src/engine/gpu.rs` | 整证明对照，16384 位以上，波 64 对 192 |
| 验证器 | `eta.rs::VERIFY` | `eta.rs` | 整证明的 verify_ms（注意它超线性：4096 位 0.37 s → 10000 位 9.5 s） |
| 类多项式的数值（dashu-ball / 精度公式） | `disc::cost` 里塔和 H_D 数值的单价；`kummer_wanted` 的取舍阈值（扩域求根的价是低估的，PERF.md 第 12 条） | `disc.rs` | 对着实测的塔/H_D 用时回归（现有测试要求 25% 以内） |
| 求根（`poly/kron.rs`、dashu-poly 的 `root_split`、dashu-int 的大数乘除） | `disc.rs` 的 `ROOT_FIVE`、`ROOT_TWENTY_THREE`（5 次以上求根的价，按位数）；`poly::kron::BITS`（256，dashu-poly 在这以下）；`KUMMER_BITS`（数据省下的是幂，幂便宜了取舍就移）；价变了就是评分变了，"扫描 / 评分"一行的那一串（`GAIN`、`PATIENCE`、`MIN_PRIME`、`BACKTRACKS`…）也要重量（2026-12-22 改价之后只量了整证明，那一串没重 tune） | `disc.rs`、`poly/kron.rs`、`scan.rs`、`params.rs` | `poly::kron::tests::the_time_of_a_root`（4096 位以上）、`the_time_of_a_root_below`（2048 位以下，和 dashu-poly 对照）、`the_time_of_the_pieces`；整证明对照，12288 位以上求根占实现的大头 |
| Kummer 数据的下降（`classpoly/kummer.rs` 的 `in_fn`/`in_f2`、dashu-poly 的 `QuadraticExt` 和 `nth_root`、dashu-int 的模幂） | `disc.rs` 的 `ROOT_IN_F`、`ROOT_IN_F_TWICE`（F_n 里的价）、`ROOT_IN_F2`、`ROOT_IN_F2_TWICE`（F_(n²) 里的价，按位数；p² 整除 n∓1 的两张是 p-Sylow 子群里的离散对数）；`KUMMER_BITS`；5 次多项式和"F_(n²) 里 p² 整除"的价在 12288 位上下交叉（`level_cost` 取便宜的，`Kummer::descent` 按同一条规则选），改了哪一边都要看这个交叉；扫描那一串同上一行 | `disc.rs`、`classpoly/kummer.rs` | `classpoly::tower::tests::the_time_of_a_kummer_descent`（1024 到 16384 位 × 四种情形，约半小时；机器要空闲，和别的任务挤配额时量出的数不可信；找 ζ 的 g 有 1/p 的概率是 p 次幂、要重来，基准取多种子的最小值）；整证明对照 |

### 怎么量

- **整证明**：`ecpp prove N --engine cpu|gpu0 --log FILE`，位数 1000/2000/3000/4096/5000/6646/8192
  各两个种子，机器空闲（16384 位以上在用变换族；16384 位的一个证明有 449 层，两个并行、各占一张卡时各要 55 分钟，
  单独一个没量过；改了它再量）。日志的 `level_ms/trees_ms/eta_ms/lost_ms`、总结里的 `pool_ms/verify_ms`
  就是全部原料；`ecpp log FILE` 最后一行直接给 ETA 在 10/25/50/75/90% 处的实际误差。
- **`AUTO_GPU_BITS`**：同一批素数 `--engine cpu` 对 `--engine gpu0`，找交叉（2026-12-20 实测
  在 2500–3000，取了 3000）。CPU 引擎 1000–2000 位更慢是正常的（开 GPU 的 70–170 ms 和每层往返）。
- **计时示例**：`examples/timing.rs`。**坑**：每个位数的素数从同一个种子依次抽，素数取决于
  命令行上位数的列表——两次对照必须给一样的列表。
- **ETA 的表**：形状表按 b/bits₀ 分桶取中位数，顶层的表取顶层十分位层的中位数；
  `PRIOR_LEVELS = 3` 是速率先验的权重——先验只管头几个层，换机器后靠它自己收敛，不用改。
- **验收线**：改 tune 参数，看平均和最慢（最慢比平均重要：单步最贵的一次实现决定尾巴）；
  ETA 的误差以 `ecpp log` 的输出为准，开头的 −20% 到 −30% 是已知的，别按它调表。
- **monty-cuda 的内核**：单个实例（一条链的延迟）和一波（吞吐）分开量，GPU 空闲，多轮取最好；
  换了内核族要重量建 ring 的耗时（逐实例模数的 ring 每次调用都要建）。
