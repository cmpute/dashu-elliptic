# dashu-monty-cuda

dashu-int `monty` 模块的 CUDA 批量后端：一批数在 GPU 上同时做 Montgomery 模乘、模加这类运算，模数和数值进出库都用 `dashu_int::UBig`。设备端算术来自 GMP-ECM 的 GPU stage 1 分支（`kernels/gm/gpu_mont.cuh` 是 schoolbook 的 Montgomery 乘，`kernels/gm/gpu_nmul.cuh` 是数论变换的乘，都原样 vendor）。

状态：M0 到 M4 完成（见 [PLAN.md](PLAN.md)）。有逐元素运算、模幂、两种曲线的梯乘（Montgomery 曲线给 ECM，短 Weierstrass 曲线给 ECPP）、主机侧的数论收尾，以及 ECM、ECPP 两个示例。M4 之后的效果评估已在空闲的 L20 上做完（[PLAN.md](PLAN.md) 的 13.6），跨模数合批也加了（13.7）；模幂内核的测量在 13.8；变换族（数论变换的乘法，14300 到 81884 位）在 13.9；M5 的运行时选型基准还没做。

## 模型

- `Device`：一块 GPU。`Device::ring` 给一个奇模数建一个 `MontgomeryRing`。
- `MontgomeryBuf`：一批 Montgomery 形式的剩余，放在显存里，借用它所属的 ring。`from_ubig` 进，`to_ubig` 出。
- 只有批量运算，每次调用是一次内核启动：`mul`、`sqr`、`add`、`sub`、`neg`、`dbl`、`mul_small`、`reduce`、`select`、`is_zero`。每个运算分配自己的结果；带 `_to` 的版本写进调用方给的缓冲区。
- 调用在内核入队后就返回，按流顺序执行。`to_ubig` 和 `is_zero` 会等数据回来；其余用 `CudaStream::synchronize` 等。
- **结果不约减到 N 以下**，只保证低于 2N、3N 或 4N（见 `Level`）。`mul`、`sqr`、`reduce`、`is_zero` 接受任何级别；`add`、`sub`、`dbl`、`neg`、`mul_small` 要求输入低于 2N，遇到更宽的输入库会自己先约减。
- `mul_small(a, d)` 算的是 a · d / 2³² mod N（一次行乘，便宜），不是 a · d。它是给"系数以 d / 2³² 的形式给出"的场合准备的，比如 Suyama 曲线的 a24 = σ / 2³²。
- `ladder`：一次内核启动跑完整个纯量乘，见下。
- `pow`：一次内核启动跑完整个模幂，每个实例自己的指数，见下面的“模幂”。
- `inv`、`gcd` 在 ring 上有，但是在主机上算的（下载、dashu、上传）。`host` 模块直接给出这几个数论函数（模幂的主机版 `pow_mod` 也在）和 ECM、ECPP 的收尾（`recover`、`recover_per_modulus`）。
- 一个 ring 可以只有一个模数（所有实例共用），也可以有几个（每个实例自己的），见下面的“多个模数”。

## 梯乘

```rust
use dashu_monty_cuda::{host, shape, Device, LadderInput, Scalar, UBig};

let dev = Device::new(0)?;
let stream = dev.default_stream();

// ECM：一个 N，几千条曲线，共用纯量 k
let ring = dev.ring(n.clone(), shape::suggest_ladder(n.bit_len()))?;   // 有梯乘内核的形状
let sigmas: Vec<u32> = (0..curves).map(|i| 6 + i as u32).collect();
let (x, z) = ring.ladder(&stream, &LadderInput::Suyama { sigmas: &sigmas },
                         &Scalar::Shared(&k), 0..k.bit_len() as u64)?;
let points = host::recover(&ring.to_ubig(&stream, &x)?, &ring.to_ubig(&stream, &z)?, &n)?;
// Point::Factor(g) 是找到的因子；Point::Zero 是无穷远点；Point::Affine 是 [k]P 的 x 坐标

// ECPP：一个 N，几条曲线，各有自己的纯量
let (x, z) = ring.ladder(&stream, &LadderInput::Weierstrass { a: &as, b: &bs, x: &xs },
                         &Scalar::PerInstance(&fs), 0..longest)?;
let at_infinity = ring.is_zero(&stream, &z)?;             // Z ≠ 0 才通过
```

- `LadderInput` 有三种：`Suyama`（GMP-ECM 的曲线，只给 σ）、`Montgomery`（任意 Montgomery 曲线，给 x(P) 和 a24）、`Weierstrass`（短 Weierstrass 曲线 y² = x³ + ax + b，给 a、b、x(P)）。每种的字段都是一批，一个实例一项。
- `Scalar::Shared` 全体共用一个纯量；`Scalar::PerInstance` 每个实例一个，长度可以不同（内核按最长的循环，短的后出发）。`bits` 是纯量的取位窗口，`0..k.bit_len()` 就是 k 本身；窗口为零的实例得到 (0 : 0)，即无穷远点。
- 返回 ([k]P) 的 (X, Z)，都在 Montgomery 形式、`Level::Lazy2`。要判无穷远点用 `is_zero(z)`；要仿射坐标或找因子用 `host::recover`。
- `ring.ladder_capacity()` 是梯乘内核能同时常驻的实例数，按占用率算（比 `capacity()` 小，梯乘内核用的寄存器多）。它不是饱和点：总时间在批量到它的四分之一左右以前基本不变，之后开始上涨，到它本身时大约是单条曲线的 2.3 到 3 倍（L20 上的实测，见 PLAN.md 的 13.6）。
- **不完备。** 两种梯乘都是 x-only 的：某一步两个点的 x 坐标相同，或有点是无穷远点时，结果没有定义。对 ECM 无所谓（模某个素因子出事，恰好暴露因子）；对 ECPP，证书最后要独立验证。
- 梯乘的好处主要在批量。L20 空闲时量到（Montgomery 梯乘）：单条曲线的延迟在 1024 bit 是主机单核（dashu）的 3.2 倍，2048 bit 是 1.9 倍，4096 bit 持平，8192 bit 起比主机单核快三到四成；满批量时每秒曲线数是 24 核主机按线性折算的 30 到 40 倍（1 到 8 kbit）。所以 ECM 这种一个 N 几千条曲线的场合很适合；ECPP 一个 N 只试几条曲线的场合，4 kbit 以下不如直接用主机（4 kbit 持平，8 kbit 起 GPU 更快），这时用下面的“多个模数”把几个 N 合成一批。数字和读法见 PLAN.md 的 13.6，`cargo run --release --example ladder_bench` 可以重量。

### 多个模数

一个 N 只有几条曲线时 GPU 吃不饱。把几个 N 的曲线放进同一批：

```rust
let ring = dev.ring_per_modulus(&[n1, n2, n3], shape::suggest_ladder(n1.bit_len()))?;
// 实例 i 用 moduli[i % 3]：N1 的曲线放在实例 0、3、6…，N2 的放在 1、4、7…
let (x, z) = ring.ladder(&stream, &LadderInput::Weierstrass { a: &as, b: &bs, x: &xs },
                         &Scalar::PerInstance(&fs), 0..longest)?;
let points = host::recover_per_modulus(&ring.to_ubig(&stream, &x)?,
                                       &ring.to_ubig(&stream, &z)?, ring.moduli())?;
```

- `ring.moduli()` 是模数的列表，`ring.modulus_of(i)` 是实例 i 的那个。`ring.modulus()` 只对单模数的 ring 有意义，多模数时 panic。
- **一批只能有一个形状**，所有模数都按最大的那个算，小一半的模数花的工夫一样多。所以一批里的模数大小要接近（比如 ECPP 的证明树按节点大小分桶）。形状按最大的模数选；要用梯乘就传 `shape::suggest_ladder(最大模数的位数)`。
- 模数必须都是奇数，都放得进这个形状。只给一个模数时，得到的就是普通的 ring。
- 设备上给 `capacity()` 个实例各存了一份常量（每个实例两个数加一个字），所以**批量不能超过 `capacity()`**，超过返回 `Error::BatchTooLarge`。1024 bit 时约 2.5 MB。
- 内核不用改：逐实例模数的路径（`Frame.n_shared = 0`）本来就有，梯乘内核和逐元素内核共用读模数的那段代码，两种梯乘都验证过。
- `pow`、`inv`、`gcd`、`from_ubig` 和 `host::recover_per_modulus` 都按实例自己的模数算。

`examples/ecpp_batch.rs` 是这个用法：几个 N，每个几个 D，[s]P 一批，[q]([s]P) 一批。

## 模幂

```rust
use dashu_monty_cuda::{shape, Device, UBig};

let dev = Device::new(0)?;
let stream = dev.default_stream();

// 素性筛的一批候选：每个候选一个模数，各算 2^(N-1) mod N
let ring = dev.ring_per_modulus(&candidates, shape::suggest_pow(candidates[0].bit_len()))?;
let base = ring.from_ubig(&stream, &vec![UBig::from(2u8); candidates.len()])?;
let exps: Vec<UBig> = candidates.iter().map(|n| n - UBig::from(1u8)).collect();
let powers = ring.pow(&stream, &base, &exps)?;          // 一次启动
let one = UBig::from(1u8);
let passes: Vec<bool> = ring.to_ubig(&stream, &powers)?.iter().map(|p| *p == one).collect();
```

- `pow(a, exp)`：每个实例算 `a[i]^exp[i] mod N`，每实例一个自己的指数，长度任意。底可以是任何级别的缓冲区，结果在 Montgomery 形式、`Level::Lazy2`；指数为 0 给 1。一个模数的 ring 和多个模数的 ring 都行。
- 一次启动跑完整个批。内核按窗口从最高的窗口往下做固定轮数（最长指数的位数除以窗口宽度，向上取整）的 square-and-multiply，一轮 W 位：r ← r^(2^W) · a^digit，W 次平方加一次乘法。乘法要求一组线程步调一致，所以不按数据分支：digit 用 select 在内核开头算好的 a¹ … a^(2^W−1) 里选；指数短的实例在自己最高位以上 digit 都是 0，乘的是 1，原地不动。窗口在构建时按变体定，`shape::pow_window(shape)` 查：默认 4 位，warp 族 L = 5 和 solo 族 L ≥ 18 的形状是 3 位（量出来的，见 PLAN.md 的 13.8）；`DASHU_MONTY_CUDA_POW_W` 可以改。
- 时间是一条链的延迟：批量不大时总时间和批量无关（4096 位上 1 个和 256 个实例都是 27 ms），批量上去了才涨。形状要按延迟选，和按单次乘法的吞吐选（`shape::suggest`）不一样：只做模幂的 ring 用 `shape::suggest_pow(位数)`（每线程最多 7 个 limb），1024 位 1.8 ms 对默认形状的 2.5 ms，4096 位 27 ms 对 37 ms，20000 位 1.29 s 对 1.58 s。主机版 `host::pow_mod` 还在，给单个数和收尾用。
- **划不划算看位数和批量。** 一条链的延迟在 1024 位和 4096 位还比主机单核慢（L20 对 dashu：1.8 ms 对 0.36 ms，27 ms 对 19 ms），20000 位起比单核快（1.29 s 对 1.8 s）；所以小位数要一批里实例够多，才赢过整台主机。64 个一批：1024 位 24 核的主机快 1.2 倍，4096 位 GPU 快 1.9 倍，20000 位 GPU 快 3.7 倍。256 个一批：3.2 倍、7.4 倍、12 倍。满形状时 15 到 25 倍。超过 18428 位时 `suggest_pow` 的形状只适合一百多个实例以内的批量，再大用 `shape::suggest` 的。数和读法见 PLAN.md 的 13.8，`cargo run --release --example pow_bench` 可以重量。

## 变换族

14300 位以上，乘法可以走数论变换（上游的 `gpu_nmul.cuh`）：一批数变成 2^lg 个带符号的 b 位数字，乘积是数字的循环和负循环卷积。这是第四个内核族，`shape::Family::Nmul`，形状 `Shape::nmul(lg, b)`，lg 取 10、11、12，一块线程算一个实例。

```rust
use dashu_monty_cuda::{shape, Device, UBig};

let dev = Device::new(0)?;
let stream = dev.default_stream();

// 素性筛的一批候选：每个候选一个模数，各算 2^(N-1) mod N
let shape = shape::suggest_nmul(candidates[0].bit_len()).expect("the build holds this size");
let ring = dev.ring_per_modulus(&candidates, shape)?;   // 不互素的候选报 TransformNotCoprime
let powers = ring.pow(&stream, &ring.from_ubig(&stream, &vec![UBig::from(2u8); candidates.len()])?, &exps)?;
```

- `shape::suggest_nmul(bits)` 给能装下这个位数的最短的变换、最小的 b；`shape::compiled_nmul()` 是构建里的全部形状。运算和别的族一样（逐元素、`pow`、两种 `ladder`），但只有融合的 `pow` 和 `ladder` 快：逐元素的 `mul` 要进出数字域，比 schoolbook 的慢。
- **模数必须和 B^D − 1 互素**（B = 2^b，D 是变换长度）。3、5、17、257 整除它，所以随机的奇数有一半不行；大素数实际上不会撞上。`shape.nmul_coprime(n)` 判断，不互素的模数建 ring 返回 `Error::TransformNotCoprime`；换一个 b（`Shape::nmul`）或者换回 schoolbook 的形状。
- **哪个族快要看位数和批量**（L20 空闲时量的，PLAN.md 的 13.9）。模幂，192 个一批：16384 位持平（0.94 对 0.97 s），20480 位 1.5 倍，32768 位 3.5 倍，81884 位 5.8 倍；64 个以内 16384 位就快 1.4 倍。Weierstrass 梯乘一条曲线：16384 位 5.9 对 9.0 s，49152 位 32 对 95 s。81885 位以上变换族没有，仍是 schoolbook。
- 一个 ring 装的实例比 schoolbook 少（模幂 644 / 368 / 92，梯乘 368 / 184 / 92，按 lg 10 / 11 / 12），超过 `capacity()` 的批要分波；建 ring 也贵一个量级（一个模数 1 到 9 ms，192 个 27 到 210 ms）。
- `cargo run --release --example pow_bench` 和 `ladder_bench` 可以重量：`DASHU_MONTY_CUDA_BENCH_BITS=16384,20480,24572,32768,49152,65536,81884`，梯乘用 `..._NOHOST=1`、`..._COUNTS=1,64`、`..._REPS=1`。

## 构建

需要 CUDA 工具包的 nvcc。`build.rs` 为每个（内核族，每线程 limb 数，或变换长度）变体编一个 fatbin，编进 crate：默认 `full` 档 72 个变体，覆盖到 98300 bit。

梯乘内核占编译时间的大头：schoolbook 的 69 个变体全编梯乘要两分多钟、嵌入 79.9 MB。所以默认只给 L ≤ 16 的 47 个变体编梯乘（这个范围内 ptxas 基本不溢出），变换族的 3 个都有；full 档约 70 秒、57.5 MB（模幂内核每个变体都有，按窗口展开，占其中约 27 MB），`min` 档更小。

| 环境变量 | 含义 | 默认 |
|---|---|---|
| `DASHU_MONTY_CUDA_ARCH` | 目标架构，如 `89`、`80;89` | `nvidia-smi` 报告的本机 GPU；探测不到就报错 |
| `DASHU_MONTY_CUDA_PROFILE` | `min`（到 L = 16，无 wide 族）或 `full` | `full` |
| `DASHU_MONTY_CUDA_NVCC` | nvcc 的路径 | 在 `PATH`、`CUDA_HOME`、`/usr/local/cuda` 里找 |
| `DASHU_MONTY_CUDA_JOBS` | 并行的 nvcc 进程数 | CPU 数 |
| `DASHU_MONTY_CUDA_LADDER_MAX_L` | 梯乘内核编到 L 为多少（最多 28；0 表示不编） | `16` |
| `DASHU_MONTY_CUDA_POW_W` | 模幂内核的窗口：一轮处理指数的多少位，所有变体同一个，1 到 4 | 按变体：4，warp 族 L = 5 和 solo 族 L ≥ 18 是 3 |

**驱动版本。** 驱动必须不低于编内核用的工具链的大版本。`Device::new` 先比较版本，驱动太旧就返回 `Error::DriverTooOld`，不加载任何内核：旧的驱动加载这些镜像会直接让进程崩溃，而不是返回错误。新机器上可以把 compat 包的目录放到 `LD_LIBRARY_PATH` 最前面，例如：

```sh
LD_LIBRARY_PATH=/usr/local/cuda/compat/lib.real cargo test
```

## 用法

```rust
use dashu_monty_cuda::{Device, UBig};

let dev = Device::new(0)?;
let stream = dev.default_stream();
let n = UBig::from(1_000_003u32) * UBig::from(1_000_003_351u32) * UBig::from(2_147_483_647u32);
let ring = dev.ring(n.clone(), None)?;            // 形状自动选

let xs: Vec<UBig> = (1..=1000u32).map(UBig::from).collect();
let a = ring.from_ubig(&stream, &xs)?;            // 进 Montgomery 形式
let b = ring.add(&stream, &ring.mul(&stream, &a, &a)?, &a)?;
let ys = ring.to_ubig(&stream, &b)?;              // 回到 [0, N)
```

### 形状

一个数有 n 个 32 位 limb，由 TPI 个线程各持 L 个（`Shape`）。L 在编译期定，TPI 是运行时参数，所以模数不需要预设位宽：solo（TPI = 1）到 28 limb，warp（TPI = 2…32）到 768 limb，wide（TPI = 64、128）到 3072 limb，也就是 98300 bit。变换族的形状是另一种：`tpi` 是 D/8（128、256、512），`l` 是每个数字的位数，一个实例一块。

不指定形状时按 `shape::suggest` 选，这条规则是在 L20 上量 Montgomery 乘的吞吐后拟合的（见 PLAN.md 的实现记录）。它按模乘的吞吐选。梯乘在批量小时看的是单条曲线的延迟，空闲 L20 上量到（PLAN.md 的 13.6）：延迟最优的是每线程 5 个 limb 左右的形状，默认形状已经是前 3 名，4096 bit 以下把线程数翻倍、L 减半还能快 11% 到 25%。要这一点的话传 `Some(shape)` 覆盖。

`MontgomeryRing::capacity` 是乘法内核能同时常驻的实例数，按占用率算。它是批量的建议上限，不是饱和点：批量再大，时间按波次线性增长。

**没有梯乘内核的形状。** L > 16 的形状里没有梯乘内核，对它们调 `ladder`、`ladder_capacity`、`ladder_kernel_registers` 返回 `Error::LadderUnavailable`。`shape::has_ladders(shape)` 可以先问。

`Device::ring(n, None)` 的默认形状按模乘的吞吐选，不看梯乘。所以有两段位宽的默认形状没有梯乘，虽然库里有能用的形状：16381–24572 bit 和 32765–49180 bit（默认形状在这两段是每线程 17 到 24 个 limb）。给梯乘用的 ring 这样建：

```rust
let ring = dev.ring(n.clone(), shape::suggest_ladder(n.bit_len()))?;
```

`shape::suggest_ladder` 在默认形状有梯乘时就返回它，否则返回线程数最少的、L 在梯乘范围内的形状（16384 bit 是 TPI = 64、L = 9）。这只是兜底，不是按时间选的。65533 bit 以上默认构建里没有带梯乘的形状，要编译时调大 `DASHU_MONTY_CUDA_LADDER_MAX_L`。

## 示例

```sh
cargo run --release --example ecm_stage1        # ECM stage 1 找出一个 40 bit 的因子
cargo run --release --example ecpp_ladder       # ECPP 的一步：一个 N、两个 D，一个成立一个不成立
cargo run --release --example ecpp_batch        # ECPP 的几步：几个 N 放一个 ring，两批算完
cargo run --release --example ladder_bench      # 两种梯乘对批量、对主机的计时（GPU 空闲时跑）
cargo run --release --example pow_bench         # 模幂对批量、对主机的计时（GPU 空闲时跑）
cargo run --release --example shape_bench       # 各形状的模乘耗时
```

## 测试和基准

```sh
cargo test                                         # 主机测试，不需要 GPU
DASHU_MONTY_CUDA_TEST_GPU=1 cargo test             # 加上 GPU 测试（兼容驱动见上文）
DASHU_MONTY_CUDA_TEST_DEVICE=1 ...                 # 指定第几块 GPU
```

GPU 测试对每个编出的（族，L，TPI）组合（变换族是每个 lg 和 b 的两端），用占满容量的模数和贴着边界的值（N−1、N、2N−1、…、4N−1）逐项对照主机。梯乘对照用 dashu 写的主机 x-only 梯乘，Weierstrass 的还对照带 y 坐标的仿射点乘法；批量大小取 1、块大小以下、非整块、超过 `ladder_capacity()` 几种。模幂对照 dashu 的 Montgomery 幂（`host::pow_mod`）：全部编译形状、三个级别的底、跨字边界的各种指数、各种批量长度、逐实例模数，以及一批候选的费马测试。

和 GMP-ECM 的交叉验证需要它的可执行文件，所以是一个默认不跑的测试：先手工跑一次参考实现得到 stage 1 残数文件，再

```sh
DASHU_MONTY_CUDA_TEST_GPU=1 DASHU_MONTY_CUDA_TEST_ECM_SAVE=ecm.txt \
  cargo test --release -- --ignored
```

（参考实现 `-gpu` 时不管 `-c` 给多少都跑整块 11776 条曲线，CPU 上的 stage 2 要 5 分钟。）2026-12-04 的结果：B1 = 10⁴、1024 bit 的素数上 11776 条曲线的残数全部一致。

## 许可

GPL-3.0-or-later，见 [COPYING](../COPYING)；第三方来源见 [NOTICE](NOTICE)。
