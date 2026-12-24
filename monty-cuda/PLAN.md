# dashu-monty-cuda 开发计划

> 状态：v0.7，2026-12-21。M0 到 M2 已实现，记录见第 13 节。
> 这是实现前的计划。接口签名在实现时可以微调；第 2 节（已确认的决策）和第 3 节（事实依据）里的硬约束不能随意改，改之前先在这份文件里记录原因。
>
> v0.3 的变化：ECPP 按 Weierstrass 曲线设计；新增批处理模型（3.4、6.1）；内核 ABI 支持逐实例模数；新增 Weierstrass 梯乘内核（6.10）。
> v0.4 的变化：ECPP 先做"同一个 N 试多个 D"；M4 之后加一步效果评估（第 9 节），用它决定是否做跨模数合批。
> v0.5 的变化：实现 M0 到 M2。和计划不同的地方都记在第 13 节：`Frame` 的 `count` 和 `flags`、流参数的类型、`mul_small` 的语义、选型规则换成了实测的规则、cudarc 的 feature。
> v0.6 的变化：模幂进了 GPU（13.8），按窗口做，另有给模幂选形状的 `shape::suggest_pow`。第 1、2、4 节里"powm 留在主机"的决定从这版起改了，原因记在 13.8。
> v0.7 的变化：上游的 `gpu_nmul.cuh`（数论变换的乘法）进了库，成为第四个内核族（`Family::Nmul`，13.9），14300 到 81884 位的模幂和两种梯乘都换了它。第 3.1 节里"NTT 路径本库不用"和第 12 节第 6 条从这版起改了：`gpu_nmul` 这一半做了，`gpu_ntt`（81884 位以上到 262140 位）还没有。

## 1. 定位

`dashu-monty-cuda` 是 dashu-int `monty` 模块的 CUDA 批量后端。

- 模数和数值进出库都用 `dashu_int::UBig`。
- 模乘、模加这类热运算在 GPU 上执行，形式是"一批数做同一个运算"，没有单个数的运算。
- gcd、模逆留在主机，基于 dashu 实现。模幂是 GPU 内核（v0.6，13.8）；主机上也有一份（`host::pow_mod`）。
- 设备端算术来自 `~/gmp-ecm-gpu-stage1` 的 `gpu_mont.cuh`。不用 CGBN，不按位宽预设。

## 2. 已确认的决策

| 事项 | 结论 |
|---|---|
| 后端 | `gpu_mont.cuh`（Greg Childers，commit `15188ce`），不用 CGBN |
| 许可 | GPL 可接受，crate 许可定为 GPL-3.0-or-later |
| gcd、模逆 | 留在主机，基于 dashu 实现 |
| powm | v0.1 留在主机；v0.6 起是 GPU 内核 `MontgomeryRing::pow`（ECPP 下降阶段的素性筛要它：ecpp/PLAN-GPU.md 的 M2）。主机版 `host::pow_mod` 保留 |
| 与 dashu 的绑定 | 对外高层 API 全部使用 `dashu_int::UBig` |
| 位宽 | 不预设，运行时由形状 (TPI, L) 决定 |
| ECPP 的曲线形式 | 先按 Weierstrass 短曲线 y² = x³ + ax + b 设计 |
| ECPP 的第一步 | 同一个 N 试多个 D（模数共用，曲线参数和纯量逐实例）；做完先量效果，再决定要不要跨模数合批 |
| API 形态 | 批量优先：只有批量运算，每种输入可以"全体共用一个"或"每个实例一个" |
| 名字 | `dashu-monty-cuda` |

## 3. 事实依据

### 3.1 后端（读 `~/gmp-ecm-gpu-stage1` 源码得到，本次没有编译运行）

- **尺寸模型**：一个数有 n = TPI × L 个 32 位 limb，TPI 个连续线程各持 L 个。L 是编译期模板参数，TPI 是运行时参数。
- **三种内核族**（`gpu_kernels.cu` 的注册规则）：
  - solo：TPI = 1，L 取 1 到 28，其中奇数 L 只到 16。
  - warp：TPI 取 2 到 32 的 2 的幂，L 取 1 到 24，TPI 作为内核参数传入。
  - wide：TPI 取 64 或 128，L 取 2 到 24，用共享内存和命名屏障。
- **运算面**（`gpu_mont.cuh`）：只有惰性的 `gm_mul`、`gm_sqr`、`gm_mul_ui`（算 a·d/2³²）、`gm_add`、`gm_sub`（需要传入 2N）、`gm_dbl`。没有比较、最终约减、Montgomery 转换、gcd、模逆、除法。
- **惰性边界**：R = 2^(32n)，要求 16N ≤ R。两个输入的乘积小于 16N² 时，Montgomery 积小于 2N。正确性靠这条全局边界，代码里没有比较和条件减法。
- **位宽上限**：warp 族 24572 bit（32·32·24 − 4）；schoolbook 三个族合计 98300 bit（32·128·24 − 4）。原仓库另有两条数论变换的路径（`gpu_nmul.cuh`、`gpu_ntt.cuh`）；前者从 v0.7 起是本库的第四个内核族（13.9），后者还没有。
- **选型规则**（`gpu_ecm_stage1_plan`）：需要的 limb 数 n_min = ceil((bits + 4) / 32)，多出的 4 位是边界余量。候选的 TPI 取 1 到 32 的 2 的幂（超过 warp 上限时到 128），L 取 ceil(n_min / TPI)，solo 的奇数 L 再多试 L + 1。多线程且 L = 1（n_min > 1）的组合跳过。候选逐个在 GPU 上计时，按每曲线每比特的耗时选最快的。
- **同步约束**：所有 shuffle 和 ballot 用整 warp 掩码，内核注释写明不能提前退出。同一 warp 的实例在 `gm_*` 运算上必须步调一致。
- **块大小固定 128**，实例数补齐到 128/TPI 的倍数。
- **梯乘内核**（`gpu_stage1_kernel.cuh`）：Montgomery 曲线的 x-only 梯乘，a24 形式。每步 8 次大数乘（Suyama 曲线）或 9 次（带基点横坐标 x0），加 1 次 u32 小数乘。
  - 纯量只有一个，全部曲线共用，32 位字数组，高位在前处理。
  - 每条曲线有 d（u32，就是 σ；a24 = σ/2³² mod N）和可选的 x0（Montgomery 形式）。
  - 状态是每条曲线 4 个数 (aX, aZ, bX, bZ)，按比特区间分片执行。
  - 初始点和最终结果在主机用 GMP 处理；每条曲线一次 `mpz_invert`，失败时改用 `mpz_gcd`。
- **依赖**：设备端只依赖 `<stdint.h>`。原仓库的主机驱动依赖 GMP、cudart 和 ecm 内部头文件，不进本库。
- **性能参考**（另一个 session 在 L20 上实测，对比 CGBN 版 gmp-ecm）：250 bit 快约 5 倍，700 bit 约 1.5 倍，1500 bit 约 1.17 倍，2000 到 8000 bit 为 1.04 到 1.25 倍，12000 bit 持平。我的解读：1024 bit 以上的收益主要是位宽不量化和上限高，不是乘法本身。

### 3.2 dashu-int 0.6.2（crates.io 最新版，2026-10-02 发布，MIT/Apache）

- `UBig::as_words() -> &[Word]`、`UBig::from_words(&[Word])`、`to_le_bytes`、`from_le_bytes`。`Word` 是机器字长，x86_64 上是 64 位，转换时按 `WORD_BITS_USIZE` 处理。
- `dashu_int::monty::{MontgomeryRepr, Montgomery, IntoMontgomeryRing}`：`MontgomeryRepr::new(m: UBig)`，`Montgomery::pow(&self, exp: &UBig)`，要求模数为奇数。
- `dashu_int::fast_div::ConstDivisor`：`new(n: UBig)`，`reduce(x)` 得到的剩余有 `pow`、`residue` 方法。
- `Gcd`、`ExtendedGcd` 对 `UBig` 的实现无条件存在（`gcd_ops.rs`），但 trait 定义在 `dashu-base`，dashu-int 只再导出了 `Sign`。要用 trait 名，必须直接依赖 dashu-base。
- `Reducer`、`IntoRing` 的实现也有（分别给 `ConstDivisor` 和 `MontgomeryRepr`），trait 定义在 `num-modular`，dashu-int 没有再导出。
- feature `num-integer` 只是加 `num_integer::Integer` 的实现。默认 feature 是 `std` 和 `num-order`。本库不需要开 `num-integer`。

### 3.3 本机环境（实测）

- nvcc 13.0，系统驱动 550（CUDA 12.4），两块 L20（sm_89，46 GB）。兼容驱动 580 在 `/usr/local/cuda/compat/lib.real`。
- 550 驱动加载任何 CUDA 13.0 产出的 cubin 都会段错误（进程直接崩，不返回错误）；PTX 报 `UNSUPPORTED_PTX_VERSION`。用兼容驱动 580 时 cubin、fatbin、PTX 都能加载。
- cudarc 用 `dlopen("libcuda.so.1")`，在这台机器上默认拿到的是 550。所以加载前必须比较驱动版本和编入产物的工具链版本。
- cudarc 0.19.10：`load_module` 被 `nvrtc` feature 门控，`Ptx::from_binary` 可以装 cubin。`CudaFunction` 上有 `num_regs`、`local_size_bytes`、`occupancy_max_active_blocks_per_multiprocessor`。
- Rust 1.100.1 stable，cargo 能访问 crates.io。

### 3.4 ECM 和 ECPP 的批量特征

以下是按两种算法的通常做法做的分析，没有测过性能。ECPP 的调度方式已定：先做同一个 N 试多个 D。

- **ECM stage 1**：一个 N，一批曲线（几千到几十万条），全部共用同一个纯量 k，每条曲线一个 σ。批量大，同模数，同纯量。
- **ECPP**（Weierstrass）：
  - 每个候选 N 一步要做的是若干个 [F]P。F = m/q 是 m 已完全分解的部分，每个 D 一条曲线，每条曲线一到两个纯量。个数通常是几个到几十个。
  - F 的长度从几位到约 |N|/2，因为要求 q 大于 (N^(1/4) + 1)²。
  - 判据是 [F]P 不是无穷远点（Z ≠ 0）才通过，是无穷远点就换下一个 D。只需要看投影坐标 Z 是否为 0，不需要求逆。
  - 一条证明链是串行的，下一步的 N 依赖这一步的结果。同一层的多个候选 N 互相独立。
- **x-only 梯乘在 Weierstrass 曲线上同样成立**，输入只要 x(P) 和曲线系数（公式见 6.10）。这样 ECPP 的内核可以复用 Montgomery 梯乘的循环骨架。

## 4. 范围

### v0.1 要做的

1. 设备端：在 `gpu_mont.cuh` 之上补齐约减、判零、选择、访存，封装成 `MontyCtx<L, SOLO, G>`。
2. 逐元素内核和 Rust API：Montgomery 转换、`mul`、`sqr`、`add`、`sub`、`neg`、`dbl`、`mul_small`、`reduce`、`select`、`is_zero`。
3. 融合梯乘内核，共用一个循环骨架：
   - Montgomery 曲线（ECM）：Suyama 曲线和任意 Montgomery 曲线。
   - Weierstrass 曲线（ECPP）：x-only 梯乘，每实例的 a、b、x(P)。
   - 纯量支持全体共用和逐实例两种，支持按比特区间分片执行。
4. 主机侧：gcd、模逆、powm，以及 ECM 收尾用的批量恢复。
5. 构建：`build.rs` 调 nvcc，cubin 嵌入二进制，运行时通过 cudarc 懒加载。
6. 内核 ABI 为"逐实例模数"预留（6.7），对应的 Rust 接口放 M5，做不做看 M4 之后的效果评估。
7. 测试和示例：设备端一致性测试（对照 dashu），两种梯乘的测试，ECM 示例，ECPP 示例。

### v0.1 不做的

- Weierstrass 曲线上雅可比坐标加窗口法的纯量乘。v0.1 先做 x-only 梯乘，量出吞吐后再决定（第 12 节第 2 项）。
- ECM stage 2、NTT 乘法路径。
- 在 GPU 上实现 gcd、模逆、powm。`MontgomeryRing` 上的 `pow`、`inv`、`gcd` 在 v0.1 都是下载到主机算完再上传，文档里写明。（`pow` 在 v0.6 进了 GPU，见 13.8；`inv`、`gcd` 仍在主机。）
- PRAC 加法链。梯乘是逐比特的定长实现。
- 让外部 crate 作者编写自定义融合内核的机制。
- 实现 num-modular 的 trait 以便接入泛型代码。
- 偶数模数。Montgomery 运算要求模数为奇数，调用方先在主机把因子 2 去掉。

## 5. 结构

单个 crate，内部模块分层。v0.1 不拆 sys crate，因为没有 C ABI，内核产物只是嵌入的字节。以后如果要做自定义内核支持，再拆出 `dashu-monty-cuda-sys`。

```
dashu-monty-cuda/
├── Cargo.toml              package 名 dashu-monty-cuda，license = "GPL-3.0-or-later"
├── PLAN.md                 本文件
├── README.md
├── COPYING                 GPL v3 全文
├── NOTICE                  第三方来源：gpu_mont.cuh 和梯乘内核的出处、commit、许可
├── build.rs
├── kernels/
│   ├── gm/gpu_mont.cuh     原样 vendor，不修改
│   ├── monty_ctx.cuh       MontyCtx<L, SOLO, G>：封装 gm_*，新增 reduce / is_zero / select / load / store
│   ├── frame.h             Frame（按值传递的参数块）和块大小常量
│   ├── elementwise.cuh     逐元素内核模板
│   ├── ladder.cuh          梯乘的循环骨架、状态读写、按比特分片
│   ├── ladder_monty.cuh    Montgomery 曲线的步函数（移植自原仓库）
│   ├── ladder_weier.cuh    Weierstrass 曲线的步函数（新写）
│   └── inst/               按 (族, L) 的实例化入口，由 build.rs 生成 include 列表
└── src/
    ├── lib.rs
    ├── error.rs            Error
    ├── device.rs           Device：上下文、模块缓存、驱动版本闸门、选型
    ├── shape.rs            Shape、Family、选型表
    ├── ring.rs             MontgomeryRing
    ├── buf.rs              MontgomeryBuf 和约减级别
    ├── limbs.rs            UBig 与 u32 limb 互转
    ├── host.rs             gcd、模逆、powm、批量恢复
    └── sys/                私有：Frame 的 repr(C) 镜像、内核名表、launch 封装
```

依赖：

```toml
[dependencies]
dashu-int = "0.6"
dashu-base = "0.6"      # Gcd、ExtendedGcd 的 trait 名
cudarc = { version = "0.19", default-features = false, features = [
    "driver", "nvrtc", "dynamic-loading", "cuda-version-from-build-system", "fallback-latest",
] }
```

## 6. 关键设计

### 6.1 批处理模型

**原则**

1. 只有批量运算。一次调用对 count 个实例做同一个运算。`count = 1` 也走同一条路，文档里说明这时 GPU 的优势只剩"TPI 个线程合作算一个数"带来的单数延迟下降。
2. 每种输入只有两种形态：全体共用一个，或者每个实例一个。内核里的指针指向一个值或 count 个值，由 Frame 的标志位选择。

   | 输入 | 全体共用 | 每实例 |
   |---|---|---|
   | 模数 N | ECM | ECPP 跨候选合批 |
   | 纯量 | ECM stage 1 | ECPP |
   | 曲线参数、基点 | 不出现 | σ；a24、x0；a、b、x(P) |

3. 长链用融合内核。逐元素内核一次启动只做一次乘法，还要把中间结果写回显存再读出来，启动开销和访存开销跟计算同量级。梯乘把整个比特循环放在内核里，状态一直留在寄存器里。

**批量带来的收益，以及边界**

- **吞吐**：批量小于饱和点时近似线性增长，超过后不再变。饱和点是 GPU 上能同时常驻的实例数：

  饱和点 = SM 数 × 每 SM 常驻线程数 ÷ TPI，受寄存器限制时更小。

  量级估计（没有实测）：小数是几万个实例，几千 bit 的大数只有几百个。库用 cudarc 的 `occupancy_max_active_blocks_per_multiprocessor` 算出来，通过 `ring.capacity()` 提供给调用方。
- **单条曲线的延迟不随批量变化**。GPU 是吞吐机器，批量再大，一条曲线也不会更快。反过来，小批量时 GPU 仍然有用，因为多个线程合作让一条曲线的延迟比单核 CPU 短，这部分收益和批量大小无关。
- **同模数的额外好处**：Montgomery 常量只算一次；形状选型只做一次；同模数加同纯量时所有实例的指令流完全一致，天然满足 warp 同步约束；收尾可以做批量求逆和批量 gcd。
- **同模数不会让计算量变少**。各条曲线的中间值互不相关，没有可以共享的乘法。能省的只有常量准备和收尾。

**对 ECM 和 ECPP 的含义**

- ECM：一个 N 有几千条以上的曲线，批量取到饱和点以上就够，再多没有收益。
- ECPP：同模数的曲线通常只有几条到几十条，远低于饱和点。GPU 的收益只来自单条曲线的延迟，批量从 1 涨到几十，总时间基本不变。
- 同一个 N 多试几个 D 是划算的。只要曲线数不超过饱和点，一步的时间就是一条曲线的延迟，多试的 D 不额外花时间。
- 要让 ECPP 的吞吐超过饱和点，只能跨模数合批，比如把证明链同一层的多个候选 N 一起算。代价几乎为零：N 和 2N 本来就是每实例的寄存器数组，np0 从内核参数变成每实例读一次。所以内核 ABI 从一开始就支持；对应的 Rust 接口放 M5，做不做由 M4 之后的效果评估决定。

### 6.2 与 dashu 的绑定

- 公共 API 里只出现 `UBig`（单个、切片、`Vec`）。limb 级的 `&[u32]` 接口是私有的。
- crate 根再导出 `dashu_int::UBig`，调用方不必自己依赖 dashu-int。
- 命名对齐 dashu-int 的 `monty` 模块：`MontgomeryRepr` 对应这里的 `MontgomeryRing`，`Montgomery<'a>` 对应 `MontgomeryBuf<'r>`，`into_monty` 对应 `from_ubig`，`residue` 对应 `to_ubig`。
- 测试里的参考实现用 dashu-int 自己的 `monty` 模块，这样主机和设备两套 Montgomery 互为对照。

### 6.3 形状与选型

```rust
pub struct Shape { pub tpi: u32, pub l: u32 }     // 容量 = tpi * l 个 limb
pub enum Family { Solo, Warp, Wide }
```

- 候选形状的生成规则照搬 3.1 的选型规则，然后过滤掉当前编译档位里没有的 (族, L)。
- v0.1 从候选里按经验表选，数据来自 3.1 提到的实测，按 limb 数分档。调用方可以传 `Some(shape)` 覆盖。
- 逐实例模数时，所有模数共用一个形状，按最大的模数选。
- 运行时计时选型（移植原仓库的 `time_plan`，用 cudarc 事件）放到 M5。

### 6.4 内存布局与 Montgomery 形式

- 缓冲区是 SoA 的 `u32` 数组，第 i 个实例占 `[i·n, (i+1)·n)`，组内第 t 个线程持 `[t·L, t·L+L)`。
- 设备上的值一律是 Montgomery 形式 x·R mod N，R = 2^(32n)。进出设备时由库转换。
- `to_mont` 是 `gm_mul(x, R² mod N)`，`from_mont` 是 `gm_mul(x, 1)`。R² mod N 由主机用 dashu 算一次，存在 ring 的设备常量里。逐实例模数时，ring 常量也是每实例一份。
- `mul` 内核有一个"第二操作数全体共用"的模式，用于转换和乘常数，不用为共用值展开整块缓冲区。
- 导出用一个融合内核（`from_mont` 接最终约减），一次启动。
- np0（−N⁻¹ mod 2³²）在主机用 u64 牛顿迭代算，不需要大数。

### 6.5 约减级别

后端不把结果约减到 [0, N)，所以缓冲区带一个运行时的约减级别：

| 级别 | 含义 | 来源 |
|---|---|---|
| `Lazy2` | 小于 2N | `mul`、`sqr`、`sub` 的结果，上传并转成 Montgomery 形式后 |
| `Lazy3` | 小于 3N | `mul_small` 的结果 |
| `Wide4` | 小于 4N | `add`、`dbl` 的结果 |

API 的规则：

- `mul`、`sqr` 接受任何级别（两个 `Wide4` 相乘是 16N²，仍在边界内），结果是 `Lazy2`。
- `add`、`sub`、`dbl`、`mul_small` 要求输入是 `Lazy2`。遇到更宽的输入，库自动先插一次 `reduce`，调用方不用管。
- `reduce` 用条件减法把值收敛到 [0, N)，`Lazy2`、`Lazy3`、`Wide4` 分别最多 1、2、3 次。
- `to_ubig`、`is_zero` 自动约减到 [0, N)。

写融合内核的人要自己维持这条边界链。

### 6.6 启动约定

- `blockDim.x = 128`，grid 大小为 ceil(实例数 × TPI / 128)。Rust 侧负责把实例数补齐到 128/TPI 的整数倍。
- 所有线程跑到内核结尾，不允许提前返回。
- 同一 warp 的实例在 `gm_*` 运算上必须步调一致。库里所有内核都满足；自定义内核（以后支持时）必须遵守。
- 逐实例纯量长度不同时，循环次数取最大位数，短的补零。控制流仍然一致。

### 6.7 内核 ABI 与实例化

所有内核共用一个按值传递的参数块：

```cpp
struct Frame {
  const uint32_t* n;        // 模数，n 个 limb
  const uint32_t* np0;      // 每实例一个；n_shared 置位时 n 和 np0 都只指向一个值
  uint32_t limbs;           // n = tpi * L
  uint32_t count;           // 有效实例数（未补齐）；补齐的实例读 flags 时读下标 0
  const uint32_t* a;
  const uint32_t* b;        // 单目运算时为 nullptr；bcast 置位时只指向一个数
  uint32_t* flags;         // select 的选择位，每个实例一个 0/1；reduce 的零标志输出，可为 nullptr
  uint32_t* r;
  uint32_t d;               // mul_small 的标量，或 lin 的操作码
  uint32_t n_shared;        // 1：全体共用模数
  uint32_t bcast;           // 1：b 全体共用
};
```

- 内核名 `dmc_<op>_<族><L>`，族是 `s`（solo）、`w`（warp）、`W`（wide）。例如 `dmc_mul_w12`、`dmc_mladder_s8`、`dmc_mul_W16`。warp 和 wide 族多一个 `tpi` 参数。
- 每个 (族, L) 生成 6 个内核，控制总数：`mul`（`sqr`、`to_mont`、`from_mont` 通过操作数指针复用）、`lin`（add、sub、dbl、neg、select，用操作码切换，分支对所有实例一致）、`mul_small`、`reduce`（可同时输出零标志）、`mladder`（Montgomery 曲线）、`wladder`（Weierstrass 曲线）。
- 编译档位：

| 档位 | solo L | warp L | wide L | 用途 |
|---|---|---|---|---|
| `min` | 1 到 16 | 1 到 16 | 无 | 开发期快速编译 |
| `full`（默认） | 1 到 28（奇数到 16） | 1 到 24 | 2 到 24 | 覆盖到 98300 bit |

  full 档有 69 个 (族, L) 变体，逐元素内核 276 个。梯乘内核占编译时间的大头（全部变体都编要 113 秒、嵌入 52 MB），所以默认只给 L ≤ 16 的 47 个变体编，共 94 个（`DASHU_MONTY_CUDA_LADDER_MAX_L`，见 13.5）。开发期要快速编译，把 `DASHU_MONTY_CUDA_LADDER_MAX_L=4` 和 `min` 档一起用。

### 6.8 主机侧数论（`host` 模块）

```rust
pub fn gcd(a: &UBig, b: &UBig) -> UBig;                            // dashu-base 的 Gcd
pub fn invert_mod(a: &UBig, n: &UBig) -> Option<UBig>;             // ExtendedGcd，gcd 为 1 时取系数 mod n
pub fn pow_mod(base: &UBig, exp: &UBig, n: &UBig) -> UBig;         // 奇数 n 用 monty，否则用 ConstDivisor
pub fn recover(xs: &[UBig], zs: &[UBig], n: &UBig) -> Vec<Point>;  // ECM 收尾，见下
pub enum Point { Affine(UBig), Factor(UBig), Zero }
```

`recover` 对一批 (x_i : z_i) 做收尾。z_i 可逆时得到 x_i·z_i⁻¹ mod N；不可逆时 gcd(z_i, N) 是因子；z_i 为 0 时是无穷远点。用批量求逆（乘积前缀加一次模逆）把 k 次模逆降到 1 次。整批的乘积和 N 不互素时，按二分定位到具体曲线，最后才逐个 gcd。

### 6.9 梯乘：Montgomery 曲线（ECM）

- 参考内核是 a24 形式的 x-only Montgomery 梯乘。每步 9 到 10 次大数乘，加 1 次 u32 小数乘。
- 输入：

  ```rust
  pub enum LadderInput<'a> {
      Suyama { sigmas: &'a [u32] },                      // P = (2 : 1)，a24 = sigma / 2^32 mod N
      Montgomery { x0: &'a [UBig], a24: &'a [UBig] },    // 任意 Montgomery 曲线，P = (x0 : 1)
      Weierstrass { a: &'a [UBig], b: &'a [UBig], x: &'a [UBig] },   // 见 6.10
  }
  ```

- `Suyama` 直接走参考内核：每条曲线的 d 是一个 u32，那一步小数乘用 `gm_mul_ui`。
- `Montgomery` 是最小的推广：a24 是完整的剩余，小数乘换成 `gm_mul`，每步多一次大数乘。边界只会更宽松（那一步的结果从小于 3N 变成小于 2N）。
- 初始状态在主机用 dashu 算好再上传，公式照搬参考实现：P = (x0 : 1)，2P = ((x0+1)²(x0−1)² : 4·x0·((x0−1)² + 4·a24·x0))。Suyama 时 x0 = 2，化简为 (9 : 64d + 8)。
- 梯乘的边界表（`gpu_stage1.cu` 文件头的证明）原样移植到 `ladder_monty.cuh` 的注释里，运算顺序不改。

### 6.10 梯乘：Weierstrass 曲线（ECPP）

- 曲线 y² = x³ + ax + b，x-only 梯乘（差分加和倍点的经典公式）。输入每实例的 a、b、x(P)，都是 Montgomery 形式；纯量逐实例或全体共用。不需要 y(P)。
- 和 Montgomery 梯乘共用 `ladder.cuh` 的循环骨架、状态布局 (aX, aZ, bX, bZ)、按比特区间分片、逐实例纯量的处理方式。差别只在步函数和常量。
- 步函数用到的两条公式（我在有理数上验证过，实现时还要对随机点做一致性测试）：

  ```
  // 倍点，Q = (X : Z)
  // x(2Q) = [(X² − aZ²)² − 8bXZ³] / [4Z·(X³ + aXZ² + bZ³)]

  // 差分加，Q 和 R，差点 x(Q − R) = x0（仿射坐标）
  // x(Q+R) = [2(xQ + xR)(xQ·xR + a) + 4b] / (xQ − xR)² − x0
  ```

  投影化以后，未优化的写法每步约 22 次大数乘，是 Montgomery 梯乘的 2 倍多。ECPP 的纯量不超过约 |N|/2，所以一条曲线的总乘法数和一个 |N| 位的 Montgomery 梯乘差不多。
- **这是新代码，原仓库没有。** 约减边界要在 M4 重新证明，写进 `ladder_weier.cuh` 的文件头，做法和原仓库的证明一样：列出每个中间值的上界，确认每次 `gm_mul` 的输入乘积小于 16N²，每次 `gm_add`、`gm_sub` 的输入小于 2N。
- 适用条件和 Montgomery 梯乘、gmp-ecm 的主机梯乘一样，不是完备的：差分加要求 x(Q) ≠ x(R)，倍点要求 y ≠ 0。对 ECPP 没有影响，证书最后会独立验证。
- 输出 [F]P = (aX : aZ)。ECPP 的判据只需要 `is_zero(aZ)`：不是零才通过，是零就换下一个 D。
- 用法是一个 N 一次试多个 D：模数共用，每条曲线有自己的 a、b、x(P) 和纯量。曲线数不超过 `capacity()` 时，这一步的时间等于一条曲线的延迟。
- 寄存器比 Montgomery 梯乘多 3 个数（a、b、x0）。大的 L 上要看 ptxas 是否溢出，溢出的 L 就不编 `wladder`，更大的位数走 wide 族。
- 以后可以换成雅可比坐标加窗口法（纯量不保密），每比特的乘法数大约减半，但要自己处理无穷远点和哑加法。M5 量出 x-only 的吞吐后再决定。

## 7. 接口草图

### 7.1 Rust

```rust
pub use dashu_int::UBig;

pub struct Device;                 // 一块 GPU
pub struct MontgomeryRing;         // 模数（共用或逐实例）加形状，对应 dashu 的 MontgomeryRepr
pub struct MontgomeryBuf<'r>;      // 一批 Montgomery 形式的剩余，借用 ring

impl Device {
    pub fn new(ordinal: usize) -> Result<Self, Error>;
    pub fn max_bits(&self) -> usize;

    pub fn ring(&self, modulus: UBig, shape: Option<Shape>) -> Result<MontgomeryRing, Error>;
    // 逐实例模数：第 i 个实例用 moduli[i % len]。已做，见 13.7
    pub fn ring_per_modulus(&self, moduli: &[UBig], shape: Option<Shape>) -> Result<MontgomeryRing, Error>;
}

impl MontgomeryRing {
    pub fn modulus(&self) -> &UBig;
    pub fn shape(&self) -> Shape;
    pub fn capacity(&self) -> usize;        // GPU 上能同时常驻的实例数，批量的建议下限

    pub fn from_ubig(&self, s: &CudaStream, xs: &[UBig]) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn to_ubig(&self, s: &CudaStream, xs: &MontgomeryBuf) -> Result<Vec<UBig>, Error>;
    pub fn zeros(&self, s: &CudaStream, len: usize) -> Result<MontgomeryBuf<'_>, Error>;

    pub fn mul(&self, s, a: &MontgomeryBuf, b: &MontgomeryBuf) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn sqr(&self, s, a) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn add(&self, s, a, b) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn sub(&self, s, a, b) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn neg(&self, s, a) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn mul_small(&self, s, a, d: u32) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn reduce(&self, s, a) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn select(&self, s, a, b, flags: &CudaSlice<u32>) -> Result<MontgomeryBuf<'_>, Error>;  // 1 取 a，0 取 b
    pub fn is_zero(&self, s, a) -> Result<Vec<bool>, Error>;

    // 每个逐元素运算有一个 *_to 版本，结果写进调用方给的缓冲区，热循环里不用每次分配
    pub fn mul_to(&self, s, r: &mut MontgomeryBuf, a: &MontgomeryBuf, b: &MontgomeryBuf) -> Result<(), Error>;

    // v0.1 在主机实现：下载、用 dashu 计算、上传（pow 自 v0.6 起是内核，13.8）
    pub fn pow(&self, s, a, exp: &[UBig]) -> Result<MontgomeryBuf<'_>, Error>;
    pub fn inv(&self, s, a) -> Result<(MontgomeryBuf<'_>, Vec<bool>), Error>;
    pub fn gcd(&self, s, a) -> Result<Vec<UBig>, Error>;

    pub fn ladder(&self, s, input: &LadderInput, k: &Scalar, bits: Range<u64>)
        -> Result<(MontgomeryBuf<'_>, MontgomeryBuf<'_>), Error>;
}

pub enum Scalar<'a> {
    Shared(&'a UBig),            // 全部实例共用
    PerInstance(&'a [UBig]),     // 每个实例一个
}
```

使用示例：

```rust
let dev = Device::new(0)?;

// ECM：一个 N，几千条曲线，共用纯量 k
let ring = dev.ring(n, None)?;                        // 自动选型
let sigmas: Vec<u32> = (0..curves).map(|i| 11 + i as u32).collect();
let (x, z) = ring.ladder(&stream, &LadderInput::Suyama { sigmas: &sigmas },
                         &Scalar::Shared(&k), 0..k.bit_len())?;
let points = host::recover(&ring.to_ubig(&stream, &x)?, &ring.to_ubig(&stream, &z)?, ring.modulus())?;

// ECPP：一个 N，几条曲线，各自的纯量
let ring = dev.ring(n, None)?;
let (x, z) = ring.ladder(&stream, &LadderInput::Weierstrass { a: &a, b: &b, x: &x0 },
                         &Scalar::PerInstance(&fs), 0..max_len)?;
let passed = !ring.is_zero(&stream, &z)?;            // [F]P 不是无穷远点才通过

// 逐元素运算
let xs = ring.from_ubig(&stream, &values)?;           // 批量进入 Montgomery 形式
let ys = ring.add(&stream, &ring.mul(&stream, &xs, &xs)?, &xs)?;
let out = ring.to_ubig(&stream, &ys)?;                // Vec<UBig>，已约减到 [0, N)
```

错误类型：

```rust
pub enum Error {
    Driver(cudarc::driver::DriverError),
    DriverTooOld { driver: u32, toolkit: u32 },   // 提示把 LD_LIBRARY_PATH 指向 compat 目录
    EvenModulus,
    ModulusTooLarge { bits: usize, max_bits: usize },
    ValueNotReduced,                              // 上传的值不小于 N
    LengthMismatch { a: usize, b: usize },
    ShapeUnavailable { tpi: u32, l: u32 },        // 该 L 没有编译
    KernelNotFound(String),
}
```

### 7.2 设备端

```cpp
template<int L, bool SOLO, class G>
struct MontyCtx {
  G g;  uint32_t n[L], n2[L];  uint32_t np0;

  // 已有：直接转调 gm_*
  __device__ void mul(uint32_t (&r)[L], const uint32_t (&a)[L], const uint32_t (&b)[L]) const;
  __device__ void sqr(uint32_t (&r)[L], const uint32_t (&a)[L]) const;
  __device__ void add(...);  __device__ void sub(...);  __device__ void dbl(...);
  __device__ void mul_small(uint32_t (&r)[L], const uint32_t (&a)[L], uint32_t d) const;

  // 新增
  __device__ void reduce(uint32_t (&r)[L], const uint32_t (&a)[L]) const;  // 小于 4N 收敛到 [0, N)
  __device__ bool is_zero(const uint32_t (&a)[L]) const;                    // 组内一致
  __device__ void select(uint32_t (&r)[L], const uint32_t (&a)[L], const uint32_t (&b)[L], uint32_t bit) const;
  __device__ void load(uint32_t (&r)[L], const uint32_t* base, size_t inst) const;
  __device__ void store(uint32_t* base, size_t inst, const uint32_t (&r)[L]) const;
};
```

`reduce` 和 `is_zero` 需要组内借位解析，直接复用 `gm_resolve` 的 ballot 恒等式，写在 `monty_ctx.cuh` 里，`gpu_mont.cuh` 保持原样。

## 8. 构建与加载

- `build.rs` 负责：定位 nvcc；按档位生成实例化列表；并行调 nvcc 出 cubin；用 `include_bytes!` 嵌入；把工具链版本号传给 crate（`cargo:rustc-env`）。
- 环境变量：
  - `DASHU_MONTY_CUDA_ARCH`：目标架构，如 `89`，可给多个。默认用 `nvidia-smi` 探测本机 GPU，探测不到就报错要求显式设置。
  - `DASHU_MONTY_CUDA_PROFILE`：`min` 或 `full`，默认 `full`。
  - `DASHU_MONTY_CUDA_NVCC`：nvcc 路径覆盖。
- 一个 (族, L) 变体一个 cubin，按需懒加载，`Device` 里缓存。
- 驱动版本闸门放在 `Device::new`：用 `cuDriverGetVersion` 和编入产物的工具链版本比较，驱动更旧就返回 `DriverTooOld`，不调用 `load_module`（原因见 3.3）。
- 同时产出 PTX 作为新驱动上的兜底，主路径是按架构预编的 SASS。

## 9. 里程碑

每个里程碑的完成标准相同：`cargo test` 通过，`DASHU_MONTY_CUDA_TEST_GPU=1 cargo test` 通过，`cargo clippy` 无警告。

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M0 骨架与工具链 | 建包；补 COPYING、NOTICE；vendor `gpu_mont.cuh`；`build.rs` 为 sm_89 编一个用到 `gm_*` 的最小内核并嵌入；`Device::new`、驱动闸门、加载并启动 | 冒烟测试在本机通过（需要 compat 驱动时给出明确提示）；记录 full 档的编译时间和产物大小 |
| M1 设备端运算 | `monty_ctx.cuh`：`reduce`、`is_zero`、`select`、`load`、`store` | 一致性测试覆盖所有编出的 (族, L) 和 TPI，包含对抗输入（模数取满容量，值取 N−1、N、2N−1、3N、4N−1） |
| M2 Rust 核心 | `Device`、`Shape`、`MontgomeryRing`、`MontgomeryBuf`、逐元素内核和 API、约减级别跟踪、`UBig` 进出、`capacity()`、Frame 的 `n_shared` | 每个逐元素运算对照 dashu-int `monty` 通过；长度不是块大小整数倍的批次通过 |
| M3 Montgomery 梯乘与 ECM | `ladder.cuh` 骨架和 `ladder_monty.cuh`；`Suyama` 加共用纯量先行，`Montgomery` 输入和逐实例纯量随后；`host::recover`；`examples/ecm_stage1.rs` | 对照主机梯乘通过；对已知合数找到正确因子；与 `~/gmp-ecm-gpu-stage1/ecm` 在相同 sigma 下结果一致 |
| M4 Weierstrass 梯乘与 ECPP | `ladder_weier.cuh` 和边界证明；`host::{gcd, invert_mod, pow_mod}`；ring 上的 `pow`、`inv`、`gcd`；`examples/ecpp_ladder.rs`（一个 N，k 个 D，逐实例纯量） | 对照 dashu 写的主机 x-only 梯乘通过（随机曲线、随机点、各种长度的纯量）；示例能正确判别无穷远点；下面的效果评估有数据 |
| M5 选型与基准 | 运行时计时选型；对照 gmp-ecm-gpu-stage1 的分位宽基准；评估 NTT 路径、雅可比坐标加窗口的 Weierstrass 内核、自定义内核支持；按效果评估的结论决定是否做 `ring_per_modulus` | 选型结果不劣于经验表；基准数据写进 README |

M0 和 M1 是风险最高的两步（工具链、新写的约减运算），先做。M4 是最大的一块新代码（新的步函数和边界证明）。

**M0 到 M4 已完成**，记录在第 13 节（M3、M4 在 13.5）。下面的效果评估也在空闲的 L20 上做完了，数据、读法和留给 M5 的问题在 13.6：总时间不变的批量只到 `ladder_capacity` 的四分之一左右；单条曲线的延迟 4 kbit 以下比主机单核长、8 kbit 起比主机单核短；满批量的吞吐是 24 核主机的 30 到 40 倍。所以"同一个 N 试多个 D"在 8 kbit 以上划算，4 kbit 以下要靠跨模数合批。

**M4 之后的效果评估**

目的：回答"同一个 N 试多个 D"在 GPU 上划不划算，以及要不要做跨模数合批。

- 规模：N 取 1024 到 16384 bit 之间的四五个点，纯量长度取约 |N|/2。
- 曲线数：1、2、4、8、16、32、64、128、256，一直取到 `capacity()` 的两倍。
- 记录：总时间、每条曲线的时间、每秒曲线数，以及 `capacity()` 的值。
- 对照：同一梯乘用 dashu 在主机上跑单核的时间，再按核数线性折算成多核的估计值。
- 同时量 Montgomery 梯乘和 Weierstrass 梯乘的每比特开销，验证"2 倍多"这个估计。
- 基准要在 GPU 空闲时跑。现在两块 L20 都被筛法任务占满，这时量出来的数不能用。

怎么读结果：

- 曲线数在 `capacity()` 以内时，总时间应该基本不变。这时每个 D 的收益是"多试一个 D 不多花时间"。
- 如果一条曲线的延迟明显短于主机单核，同模数的做法就成立，ECPP 可以直接用。
- 如果延迟不比主机短，或者一步要试的 D 数经常超过 `capacity()`，再考虑跨模数合批，或者雅可比坐标加窗口的内核。
- 每个 D 在纯量乘之前的工作（H_D 求根、Cornacchia、开方）不在库里。如果量出来纯量乘已经很快、瓶颈在那边，再单独议。

## 10. 测试策略

- 主机测试：`host` 模块和 limb 转换，对照 dashu。
- GPU 测试：默认跳过，设置 `DASHU_MONTY_CUDA_TEST_GPU=1` 才跑。
- 一致性测试的参考实现是 dashu-int 的 `monty` 模块（主机 Montgomery）。惰性结果先约减再比较。
- 对抗输入单独成一组，专打边界：模数取满容量，输入取各级别的上沿。
- 梯乘测试对照用 dashu 写的主机 x-only 梯乘，两种曲线各一份。纯量覆盖短、长、全零、全一；结果为 (2 : 1) 说明内核没跑，直接判失败（参考实现也做这项检查）。
- 批量大小覆盖 1、块大小以下、非整块、超过 `capacity()` 四种情况。
- 端到端：用已知因子构造合数，ECM 示例必须找到因子；ECPP 示例对已知素数的一步给出 Z ≠ 0。
- `~/gmp-ecm-gpu-stage1` 只读，作为交叉验证的参照，不修改。

## 11. 风险与对策

| 风险 | 对策 |
|---|---|
| 惰性边界用错，结果静默错误 | 逐元素 API 在运行时跟踪约减级别并自动插入 `reduce`；融合内核各自有写在文件头的边界证明；对抗测试 |
| Weierstrass 梯乘是新代码 | M4 单独验收，先证明边界再写内核；对照 dashu 主机实现做一致性测试 |
| 驱动或工具链不匹配导致进程崩溃 | 驱动版本闸门；README 写明 compat 驱动的用法 |
| 实例间控制流不一致导致死锁 | 库内内核全部满足启动约定；约定写进文档；测试用非整块的实例数和长度不等的逐实例纯量 |
| ECPP 同模数的曲线太少，GPU 吃不饱 | `capacity()` 让调用方看到差距；内核 ABI 已支持逐实例模数，可以跨候选合批 |
| 新写的 `reduce`、`is_zero` 有 bug | M1 单独验收，先于其它工作 |
| GPL 传染 | crate 许可 GPL-3.0-or-later；NOTICE 记录出处；vendor 文件不修改，便于跟踪上游 |
| 上游 `gpu_mont.cuh` 继续变动 | 固定在 commit `15188ce`；升级时只换这个文件并重跑一致性测试 |
| dashu-int 0.6 的 API 与 0.4 不同 | 依赖写 `0.6`；`Word` 位宽按常量处理，不写死 64 |
| full 档编译时间或产物体积过大 | `min` 档兜底；M0 实测后再定默认档；合并小运算减少内核数 |
| `Word` 是机器字长，换平台行为不同 | `limbs.rs` 用 `WORD_BITS_USIZE` 分支，两个分支都有单元测试 |

## 12. 待定事项

1. **跨模数合批做不做。** 已定：ECPP 先做同一个 N 试多个 D。评估（13.6）的结论是同一个 N 试多个 D 只在 8 kbit 以上划算；4 kbit 以下一条曲线的延迟比主机单核长 2 到 3 倍，而满批量的吞吐是 24 核主机的 30 到 40 倍。所以小位宽的 ECPP 要用 GPU，只有跨模数合批这一条路。已做（`ring_per_modulus`，13.7）；真实证明树里怎么分桶、怎么调度还没有做。
2. Weierstrass 内核先做 x-only 梯乘。是否再做雅可比坐标加窗口的版本，M5 量完吞吐再定。现在的数（13.6）：Weierstrass 梯乘的每比特开销是 Montgomery 的 2.4 到 3 倍，批量小时延迟受限，窗口法把步数减半能直接改善 ECPP 关心的单条曲线延迟。
3. 默认编译档位：已定，默认 `full`。没有梯乘内核时实测 full 档 69 个变体编 3.4 秒、嵌入 5.6 MB；加上 L ≤ 16 的梯乘内核是 41 秒、24.3 MB（13.5）。
4. `lin` 内核用运行时操作码切换，还是拆成独立内核。前者内核少，后者代码更直白。
5. 经验选型规则目前只有 L20 的数据，模乘的是在 GPU 被占用时量的（13.4），梯乘的在空闲时量过（13.6）。其它架构先按同一规则。梯乘的结论：批量小时按延迟选，每线程 5 个 limb 左右的形状最好，默认形状是前 3 名，4096 bit 以下宽一档还能快 11% 到 25%；批量大的按吞吐选。规则怎么并进 `shape::suggest`（或者分成两个函数）在 M5 定。
6. NTT 路径（24572 bit 以上比 wide 族快）是否纳入，在 M5 评估后决定。注意 ECPP 的 N 超过 98300 bit（约 2.96 万位十进制）时 schoolbook 内核装不下，只有 NTT 能做。如果 ECPP 要处理这么大的数，NTT 必须纳入。
7. 自定义融合内核支持（导出 `monty_ctx.cuh` 和编译注册流程）是否做、何时做。
8. 梯乘内核的编译范围：现在默认编到 L = 16，覆盖到 65536 bit；再往上（solo 的 L = 18 以上、warp 和 wide 的 L = 17 以上）寄存器开始溢出，编译时间也翻倍，所以没编。98300 bit 的上限内还有 65536 bit 以上这一段没有梯乘。要么接受（ECM 的 N 很少这么大），要么对那几个变体单独放宽 ptxas 的寄存器上限重编，M5 看需要再定。
9. M4 之后的效果评估：已做（13.6）。没有量的：两块 L20 同时用；别的主机（核数、单核速度）；`ring_per_modulus` 的实际吞吐。

## 13. 实现记录

### 13.1 M0 到 M2（2026-12-04）

- 代码在 `/root/elliptic/dashu-monty-cuda`。逐元素运算和它们的 Rust API 都在；梯乘内核（`mladder`、`wladder`）当时还没写，M3、M4 补上了（13.5）。
- 验证：主机测试 16 项；GPU 测试在 debug 和 release 下各跑一遍全过。GPU 测试包括：188 个（族，L，TPI）组合上的对抗值测试（模数占满容量，值取 0、1、N−1、N、2N−1、2N、3N−1、3N、4N−1），逐实例模数的 Frame（`n_shared = 0`，solo、warp、wide 都有），各种批长度加一条经过所有约减级别的运算链，错误路径。`cargo clippy` 无警告。
- 编译（没有梯乘内核时）：full 档 69 个变体 3.4 秒，嵌入 5.6 MB；min 档 32 个变体 1.6 秒，1.5 MB。
- 驱动闸门在系统自带的 550 驱动上验证过：返回 `DriverTooOld { driver: 12040, toolkit: 13000 }`，进程不崩。测试和基准都是在 compat 驱动 580 上跑的，`LD_LIBRARY_PATH=/usr/local/cuda/compat/lib.real`。

### 13.2 和计划不同的地方

1. 流参数是 `&Arc<CudaStream>`，不是 `&CudaStream`：cudarc 的分配和拷贝方法都定义在 `&Arc<Self>` 上。调用时写 `&stream`。
2. `Frame.count` 是有效实例数（没有补齐），不是"已补齐的实例数"。补齐的实例照常计算，只有 `flags` 没有对应的补齐空间，内核给它们读下标 0。`Frame.flags` 不是 const：`reduce` 内核往里写零标志。
3. 每个变体一个 fatbin，不是 cubin：里面有每个目标架构的 SASS，外加最高那个架构的 PTX（给更新的 GPU 做 JIT）。`nvcc -cubin` 不允许带多个代码镜像，所以用 `nvcc -fatbin`。
4. 驱动闸门比较的是大版本：驱动的大版本小于工具链的大版本才拒绝。同一个大版本里驱动的小版本旧一点是允许的（CUDA 的小版本兼容）。
5. cudarc 要多开 `std` feature：`DriverError` 的 `Display` 和 `std::error::Error` 实现都在它后面。`nvrtc` feature 只是空的开关，开了才有 `load_module`。
6. `mul_small(a, d)` 算的是 a · d / 2³² mod N，和后端的 `gm_mul_ui` 一致，不是 a · d。这样正好是 ECM 要的 a24 = σ / 2³²。README 里写明了。
7. 每个变体现在是 4 个内核，不是 6 个：`mul`、`lin`、`mul_small`、`reduce`。平方和进出 Montgomery 形式靠操作数指针复用 `mul`；`reduce` 内核兼做出 Montgomery 形式和输出零标志。两个梯乘内核 M3、M4 加上了，但默认只编到 L = 16（13.5），所以 L 更大的变体仍是 4 个。
8. 选型不是查表，是一条规则（6.3 的规则和数据在 13.4）。计划的规则"线程数最少的候选"实测是最差的选择：512 bit 时它选 s18，比最快的 w9 慢 3.35 倍。
9. 多出来的接口：`MontgomeryRing::copy` 和 `kernel_registers`（乘法内核的寄存器数）；`Device` 上的 `count`、`name`、`compute_capability`、`sm_count`、`driver_version`、`toolkit_version`、`compiled_architectures`、`shapes`、`default_stream`、`new_stream`；`shape` 模块的 `min_limbs`、`compiled`、`is_compiled`、`max_bits`、`candidates`、`suggest`。错误类型多了 `RingMismatch`（缓冲区属于别的 ring）、`EmptyBatch`、`NoBinaryForDevice`，`ValueNotReduced` 带上了出错的下标。
10. dashu-int 的 `bit()`、`bit_len()` 要把 `dashu_int::ops::BitTest` 引进来才能用；`WORD_BITS_USIZE` 没有导出，limb 转换用的是 `Word::BITS`。

### 13.3 测试抓到的 bug

都在新写的代码里，都已修。记下来是因为后面的里程碑还会写同类的代码。

1. `reduce` 漏了低位 lane 向高位 lane 传借位（`gm_sub` 里有这一步）。solo 族全对，warp 族在 2N−1 这种值上出错。
2. `is_zero` 的 ballot 只让 lane 0 执行。`__ballot_sync` 用整 warp 掩码时必须所有 lane 都走到，否则结果没定义。
3. `is_zero` 用借位恒等式求 OR 时让 gen 和 prop 同时为 1。那个恒等式给出的是借位链，只在 gen 和 prop 互斥的时候才等于 OR（`gm_sub` 里它们互斥，所以 `gm_sub` 没问题）。改成 gen = "这一片非零"、prop = "这一片为零"。
4. R² mod N 的 limb 写在 `debug_assert!` 的表达式里，release 下不求值，进 Montgomery 形式就全成 0。debug 下所有测试都是过的，只有跑 release 才发现。

教训：对抗值测试要从第一版就覆盖所有 TPI；每个里程碑都要在 release 下也跑一遍 GPU 测试。

### 13.4 选型的测量数据

用 `examples/shape_bench.rs` 量的：每个形状取 2 倍 `capacity()` 的实例数（最多 20 万），一条相互依赖的乘法链，取 4 轮里最好的一轮，折成"每次乘法每个实例的纳秒数"。**量的时候两块 L20 都被筛法任务占满**，同一形状在两轮之间能差 2 倍，所以只有 3 倍以上的差距可信。等到 GPU 空闲时 M5 重量。

| 位数 | limb 数 | 最快的形状 | 其它 |
|---|---|---|---|
| 220 | 7 | s7 | TPI = 2 慢 1.52 倍 |
| 256 | 9 | s9 | TPI = 2 慢 1.26 倍 |
| 316 | 10 | w5（TPI 2） | s10 慢 1.33 倍 |
| 380 | 12 | w6（2） | s12 慢 1.37 倍 |
| 508 | 16 | w8（2） | s16 慢 2.91 倍 |
| 636 | 20 | w10（2） | s20 慢 2.07 倍 |
| 764 | 24 | w12（2） | s24 慢 2.00 倍 |
| 892 | 28 | w7（4） | s28 慢 1.82 倍 |
| 1024 | 33 | w9（4） | w17（2） 在 1.0 到 2.3 倍之间，两轮不一致 |
| 1532 | 48 | w12（4） | |
| 2048 | 65 | w9（8） | w17（4） 持平 |
| 3068 | 96 | w12（8） | |
| 4092 | 128 | w8（16） | w16（8）、w4（32） 持平 |
| 6140 | 192 | w12（16） | |
| 8188 | 256 | w8（32） | w16（16） 持平；W4（64） 慢 3.86 倍 |
| 12284 | 384 | w12（32） | |
| 16380 | 513 | w16（32） | W8（64） 慢 2.74 倍 |
| 24572 | 768 | w24（32） | W12（64） 慢 2.38 倍 |
| 49148 | 1536 | W24（64） | W12（128） 慢 1.35 倍 |

读法：

- 每个位宽都有一个平台区：每线程 8 到 16 个 limb、TPI 在 n/16 到 n/8 之间的形状，互相差距在 15% 以内。
- 同样的 TPI，L 到 20 以上明显变慢；TPI 再大一号、L 掉到 5 以下也变慢。
- wide 族在 24572 bit 以内比 warp 族慢。计划里"超过 warp 上限才考虑 wide"是对的。
- solo 只在 8 个 limb 以内最快。

`shape::suggest` 按这个定：n ≤ 8 用 solo；否则取使 L ≤ 12 的最小 TPI（2 的幂，从 2 起），最多到 32（n ≤ 768），然后 64（n ≤ 1536）、128。19 个实测点上只有 n = 9 那一点比最快的慢 26%，其余都命中最快。**这是吞吐最优**。ECPP 一步只有几条到几十条曲线，看的是单条曲线的延迟，最优形状可能不同，等 M3、M4 有了梯乘内核再量。

### 13.5 M3 和 M4（2026-12-04）

**做了什么。**

- 设备端：`kernels/ladder.cuh`（两种梯乘共用的循环：按最长的纯量循环、短纯量的实例后出发、出口把 a 约减与否交给步函数），`kernels/ladder_monty.cuh`（参考实现的 `ladder_step` 移植，运算顺序和边界表不变；多一个 MONTY 模式，a24 和 x(P) 是整个剩余，那一步小数乘换成 `gm_mul`），`kernels/ladder_weier.cuh`（新代码：短 Weierstrass 曲线上的 x-only 梯乘）。内核名 `dmc_mladder_<族><L>`、`dmc_wladder_<族><L>`，参数是 frame、一个 64 字节的梯乘参数块、TPI。
- Rust：`MontgomeryRing::ladder`、`LadderInput::{Suyama, Montgomery, Weierstrass}`、`Scalar::{Shared, PerInstance}`、`ladder_capacity`、`ladder_kernel_registers`；`host::{gcd, invert_mod, pow_mod, is_probable_prime, recover}`；ring 上的 `pow`、`inv`、`gcd`（主机实现）。
- 示例：`examples/ecm_stage1.rs`（找到放进去的因子）、`examples/ecpp_ladder.rs`（一个 N、几个 D，逐实例纯量，判别无穷远点）、`examples/ladder_bench.rs`（效果评估的计时）。

**验证。**

- 主机对照：`tests_ladder` 里 8 个 GPU 测试，默认的梯乘范围（L ≤ 16，43 个能放下测试模数的形状）全跑。Montgomery 梯乘对照 dashu 写的 A、B、C、D 形式梯乘，Weierstrass 梯乘对照直接形式，并另对照带 y 坐标的仿射点乘法。纯量取短的、长的、全零、全一、2 的幂、逐实例长短混合；批量取 1、块大小以下、非整块、2 倍 `ladder_capacity()`。
- 最后一轮测试（主机 13 项、GPU 14 项，另有 1 项忽略，加文档测试）：release 下在空闲的 1 号卡上全过，27 项通过、1 项忽略，102 秒。debug 下全套全过过一次（26 项通过，19 分钟，慢在主机侧的参考实现是 debug 编译的，当时 GPU 还被别的任务占着）；那之后加进来的 `shape::suggest_ladder`（有主机单元测试）和两处改用它的测试，在 debug 下单独重跑通过；默认忽略的对照测试也带着残数文件跑了一遍，通过。`DASHU_MONTY_CUDA_LADDER_MAX_L=0`（一个梯乘内核都不编）没有整套跑过。
- 和参考实现对照：GMP-ECM 的 GPU stage 1（`ecm -gpu -param 3`）在 B1 = 10⁴、一个 1024 bit 的素数上跑 11776 条曲线（σ = 6 起），`-save` 文件里的残数和本库 `LadderInput::Suyama` 的结果逐条相同，0 条不同。做成了默认不跑的测试 `agrees_with_gmp_ecm`（README 写了用法）。
- 无穷远点：`weierstrass_ladder_point_at_infinity` 取 p ≡ 3 (mod 4)、y² = x³ + ax（a = y₀² − 1），P = (1, y₀)，这时 [p + 1] P = O、[p] P = −P：两种结果都判对了。`ecpp_ladder` 示例里成立的那个 D 用纯量 m 乘得到 Z = 0，不成立的 D 得到 Z ≠ 0。
- 示例：`ecm_stage1` 的默认设置（40 bit 的因子乘 512 bit 的素数，B1 = 10⁴）第一批 17664 条曲线里就找到因子；`ecpp_ladder` 取到两个候选（D = −11 和 −43，纯量 15 bit 和 25 bit），一个成立、一个不成立。

**Weierstrass 这一步。** 每步 19 次 Montgomery 乘加 2 次行乘（`gm_mul_ui(v, 2³¹)` 就是 v / 2，用来把 2a 的结果缩小一半，省掉几次加法），计划里估的是"约 22 次"。证明写在 `ladder_weier.cuh` 的文件头，不变量只有一句：**状态里的每个值都小于 4N**。乘积的两个输入小于 4N（乘积小于 16N²，结果小于 2N），和的两个输入小于 2N，减法的减数小于 2N。出口把 a 约减到 N 以下再写，所以 `wladder` 的结果在 `Level::Reduced`，`mladder` 的在 `Lazy2`。

**和计划不同的地方。**

1. 梯乘内核默认只编到 L = 16（6.7 和待定事项第 8 条）。多出 `Error::LadderUnavailable { tpi, l, max_l }`、`shape::has_ladders`、`shape::ladder_max_l`，`Device::shapes` 不过滤没有梯乘的形状。
2. `LadderInput::Montgomery` 和 `Weierstrass` 的输入是普通的 `UBig`，要求小于 N（否则 `ValueNotReduced`），不是计划里说的 Montgomery 形式：进 Montgomery 形式、算 2P、上传都在库里做。计划里 6.10 说"输入每实例的 a、b、x(P)，都是 Montgomery 形式"，那是对内核说的；内核拿到的确实是 Montgomery 形式。
3. `bits` 是取位窗口（`k >> bits.start` 再截到窗口宽度），`0..k.bit_len()` 是 k 本身。窗口为零的实例得到 (0 : 0)，梯乘对它是"无穷远点"，不是"入口状态"。
4. 多出来的接口：`ladder_capacity`（梯乘内核的 `capacity`，比乘法内核的小）、`ladder_kernel_registers`（两个梯乘内核的寄存器数）、`host::is_probable_prime`（示例和测试要造素数）、`shape::suggest_ladder`（见第 6 条）。`host::recover` 对不可逆的 z 给 `Point::Factor(gcd)`，对 z ≡ 0 给 `Point::Zero`，和计划一致。
5. 示例里的 `Rng` 原来是各文件自带的一份，`odd(bits)` 没有把最高一个字截到 `bits` 位：`ecm_stage1` 默认的"40 bit 的因子"其实是 63 bit 的素数，`ladder_bench` 的 `below` 对小模数死循环。三份都改了。
6. `Device::ring(n, None)` 的默认形状有两段位宽没有梯乘：16381–24572 bit 和 32765–49180 bit。`shape::suggest` 在那里给的是每线程 17 到 24 个 limb 的形状，超出了默认的梯乘范围，而 `shape::candidates` 在 24572 bit 以内只列到 32 个线程，也找不到能用的。加了 `shape::suggest_ladder(bits)`：默认形状有梯乘就返回它，否则返回线程数最少的、L 在梯乘范围内的形状（16384 bit 是 TPI = 64、L = 9）。它只是兜底，不是按时间选的；`ring(n, None)` 本身没有动，因为默认形状是按模乘吞吐选的，改成偏向梯乘会让逐元素运算在那些位宽上慢 2 到 3 倍。要不要让 `ring(n, None)` 偏向梯乘，或者把梯乘编到全部 L，留给你定。

**测试抓到的 bug。** 都在 M3、M4 的新代码里，都已修。

5. 启动参数：梯乘内核的参数表是 `[frame, ladder, tpi]`，逐元素内核复用了它的前两格，等于把 TPI 换成了空指针，每次启动都 `CUDA_ERROR_INVALID_VALUE`。两种内核各用一张表。
6. 全零的纯量没有字可传（`s_words = 0`），内核去读空指针，`CUDA_ERROR_ILLEGAL_ADDRESS`，还会连累并行跑的其它测试。`s_words` 至少取 1。
7. Suyama 模式的 `d_list` 没有上传（`match` 掉进了不传常量的分支），内核里 d = 0，Z 全错。上传改成一个选项一个 `map`，不再靠 `match` 合并。
8. 内核：`hi`（当前字以上的纯量位）没有用第一步所在字以上的字初始化，纯量恰好是 2³² 这类"只有一个字、最高位在字边界上"的实例永远不会"出发"。
9. 内核：`load_at` 没有加 lane 的偏移，TPI > 1 的形状每个 lane 读到的都是 lane 0 的那一片，只有 solo 族是对的。单独编了一个不经过 Rust 的 nvcc 小程序对比才定位到。
10. 测试自己错：参考实现把 aX 写成 DA·CB（应为 AA·BB）；每个 1 位都交换 a、b 却没有在出口换回来（k = 3 就错）。
11. `ladder_bench` 的主机梯乘是照着内核手抄的，抄错两处（AA、BB 平方了错误的操作数；2a 的 X 里把 b·ZZ 写成 b·ZZ²）。给它写了一个对照带 y 坐标的仿射点乘法的测试才发现，参考实现自己也错了两处（倍点斜率少了 x² 项的系数 2，曲线方程少乘一个 x）。示例里凡是自己写的参考实现都要有独立的检查，这次没有例外。

教训：**每次改完接口，先把最小的一条路径在新接口上跑一遍再往下写**（bug 5 是把三个 bug 叠在一起查了半天）；**主机参考实现要和被测代码分开推导，再用第三种办法抽查**。

### 13.6 梯乘的测量数据

编译时间（24 核配额、L20 的 sm_89、CUDA 13.0，full 档 69 个变体）：

| 梯乘编到 | 编译时间 | 嵌入 |
|---|---|---|
| 不编 | 3.4 秒 | 5.6 MB |
| L ≤ 4 | 8.1 秒 | — |
| L ≤ 12 | 18.7 秒 | 15.8 MB |
| L ≤ 16（默认） | 41 秒 | 24.3 MB |
| 全部 | 127 秒 | 52.6 MB |

寄存器数（`cuobjdump -res-usage`，sm_89）：

| 变体 | `mul` | `mladder` | `wladder` |
|---|---|---|---|
| s4 | 34 | 72 | 80 |
| s8 | 46 | 124 | 148 |
| s12 | 64 | 158 | 222 |
| s16 | 86 | 196 | 255，溢出 8 字节 |
| w4 | 40 | 80 | 91 |
| w8 | 64 | 128 | 127 |
| w12 | 88 | 168 | 168，溢出 24 字节 |
| w16 | 104 | 220 | 238 |
| W4 | 45 | 86 | 114 |
| W8 | 62 | 148 | 158 |
| W12 | 79 | 160 | 202 |
| W16 | 118 | 248 | 255，溢出 16 字节 |

- L ≤ 16 里只有零星几个变体溢出 8 到 32 字节（s5、s15、s16、w11、w12、W16 的 `wladder`）。再往上 `wladder` 从 L = 17 起就溢出（s18 112 字节、w17 48 字节、W17 72 字节），到 L = 24、28 是 200 到 1300 字节；`mladder` 从 s22、w22、W18 起溢出。编译时间也是 3 倍。这两条是默认范围定在 16 的依据。
- `ladder_capacity` 由这些寄存器数算出来：1024 bit（w9，TPI = 4）是 8832 条，552 bit（w9，TPI = 2）是 17664 条。

**空闲 GPU 上的评估（2026-12-05，1 号 L20 空闲，`examples/ladder_bench`）。** 这才是第 9 节要的效果评估。取 5 个位宽，纯量长度是 N 的一半，模数是随机的奇数（梯乘不关心它是不是素数）。每个数是 1 次预热后 3 次里最好的；主机是 dashu 的 Montgomery 环，5 次里取中位数。前一天在被占满的 GPU 上量到的数（1024 bit 单条 15 ms）不用了。

| N | 形状 | 常驻 | GPU 单条曲线 M / W | 主机单核 M / W | GPU ÷ 主机 | 总时间不变的批量 | GPU 满批量（M） | 24 核主机（M） |
|---|---|---|---|---|---|---|---|---|
| 1024 | w9（TPI 4） | 8832 | 7.8 / 23.3 ms | 2.4 / 5.4 ms | 3.2 / 4.3 | ≤ 2048 | 40.1 万条/秒 | 0.99 万条/秒 |
| 2048 | w9（TPI 8） | 4416 | 29.6 / 79.3 ms | 15.8 / 36.3 ms | 1.9 / 2.2 | ≤ 1024 | 6.1 万 | 1500 |
| 4096 | w9（TPI 16） | 2208 | 115 / 289 ms | 105 / 245 ms | 1.1 / 1.2 | ≤ 512 | 8000 | 230 |
| 8192 | w9（TPI 32） | 1104 | 454 / 1100 ms | 745 / 1745 ms | 0.61 / 0.63 | ≤ 256 | 1000 | 32 |
| 16384 | W9（TPI 64） | 552 | 3801 / 8944 ms | 5382 / 12582 ms | 0.71 / 0.71 | ≤ 128 | 45 | 4.5 |

M 是 Montgomery 梯乘，W 是 Weierstrass 梯乘。"GPU ÷ 主机"是单条曲线延迟之比，小于 1 是 GPU 快。"常驻"是 `ladder_capacity()`。"24 核主机"是单核按核数线性折算。

读法：

1. **总时间不变的区间只到 `ladder_capacity` 的四分之一左右。** `ladder_capacity` 按占用率算，是能同时常驻的实例数。总时间为什么在它以下就涨，我没有单独查，多半是批量小时梯乘是延迟受限的，多放几条曲线不多花时间，等 SM 的执行单元吃满，时间就线性上涨。五个位宽上分界点都在常驻数的四分之一上下（2048、1024、512、256、128 条），到常驻数本身时是单条曲线的 2.3 到 3 倍。对 ECPP 够用（一步只有几条到十几条曲线），但 `ladder_capacity` 不能当作"免费的批量"来读，README 的说法改了。
2. **单条曲线的延迟，4 kbit 以下比主机单核长，8 kbit 起比主机单核短。** warp 族内 GPU 每翻一倍位宽慢 3.8 到 3.9 倍，主机慢 6.5 到 7.2 倍，交叉点在 4096 bit 附近。16384 bit 换到 wide 族后又慢了 8.4 倍。
3. **"同一个 N 试多个 D"划不划算：8 kbit 以上划算，4 kbit 以下不划算。** 8 kbit 以上一条曲线的延迟比主机单核短三到四成，十几条曲线不另外花时间，比让 24 个核各算一条还快一些，CPU 也空出来。4 kbit 以下一个核算一条曲线比 GPU 快 2 到 3 倍，一步的曲线数不超过核数时主机整体也快 2 到 3 倍。要让 GPU 在小位宽的 ECPP 上有用武之地，得跨模数合批（`ring_per_modulus`）。
4. **吞吐**：满批量时 GPU 每秒曲线数是 24 核主机线性折算的 30 到 40 倍（1 到 8 kbit）。ECM 这种一个 N 几千条曲线的场合，GPU 的优势很大。16384 bit 只有 10 倍，原因见下面最后一条。
5. **Weierstrass 梯乘的每比特开销是 Montgomery 的 2.4 到 3 倍**（单条曲线；满批量时 2.4 到 4.8 倍）。乘法数是 1.9 倍，多出来的部分是寄存器压力。
6. **调用开销可以忽略**：单条曲线时 0.05 到 0.18 ms；16384 条 1024 bit 的曲线时 7 ms（上传入口状态）。

**单条曲线延迟最优的形状**（`DASHU_MONTY_CUDA_BENCH_SHAPES=1`；前四个位宽扫了所有带梯乘的形状，16384 bit 那次只看每个 TPI 能装下 N 的最小的两个 L，因为 16384 bit 上一个形状要跑十几秒）：

| N | 最好的形状 | Montgomery 单条 | 表里的形状 | 它的名次 |
|---|---|---|---|---|
| 1024 | TPI 8，L 5 | 5.9 ms | w9（TPI 4）：7.8 ms | 79 个里第 3 |
| 2048 | TPI 16，L 5 | 22.6 ms | w9（TPI 8）：29.6 ms | 64 个里第 3 |
| 4096 | TPI 32，L 5 | 88.5 ms | w9（TPI 16）：115 ms | 49 个里第 2 |
| 8192 | TPI 32，L 9（就是表里的） | 454 ms | w9（TPI 32） | 34 个里第 1 |
| 16384 | TPI 128，L 5 | 3.40 s | W9（TPI 64）：3.80 s | 4 个里第 2 |

- 默认规则（线程最少、每线程不超过 12 个 limb，按模乘的吞吐拟合）在单条曲线的延迟上已经是前 3 名；4096 bit 以下再宽一档（线程数翻倍、L 减半）还能快 11% 到 25%。延迟最优的是每线程 5 个 limb 左右的形状。
- 16384 bit 的默认形状 w17 没有梯乘（13.5 第 6 条），表里用的是 W9。按模乘吞吐，16380 bit 最快的形状是 w16（TPI 32、L 16，13.4），它恰好差 4 bit 装不下 16384 bit（要留 4 个空闲位），16380 bit 以内的 N 可以用它；wide 族的乘法慢 2 到 3 倍，所以 16384 bit 上 GPU 对主机的优势从 30 倍掉到 10 倍。

留给 M5 的：

- 给梯乘用的选型规则：批量小时按延迟选（上面这张表是依据），批量大时按吞吐选。
- 跨模数合批（已做，13.7）：小位宽的 ECPP 想用 GPU 只有这条路。还没有的是在真实证明树里分桶和调度。
- 16384 bit 这种"恰好超过一个形状容量几个 bit"的位宽怎么办：给 w16 这类形状放宽空闲位，或者让梯乘在 L = 17、18 上也编（`wladder` 溢出 48 到 112 字节）。
- 两块 L20 同时用、和别的主机（核数、单核速度）的比较，都没有量。

### 13.7 跨模数合批（2026-12-05）

- 接口：`Device::ring_per_modulus(&[UBig], shape)`，实例 i 用 `moduli[i % len]`；`MontgomeryRing::moduli`、`modulus_of`；`host::recover_per_modulus`（按模数分组，每个模数做一次批量求逆）；`Error::BatchTooLarge`。只给一个模数时得到的就是普通的 ring。
- **内核没有改。** `Frame.n_shared = 0` 的路径 M1 就有，逐元素内核当时测过；梯乘内核共用 `init` 里读模数的那两行，这次在 solo、warp、wide 各一个形状上把两种梯乘都验证了，一次通过。
- Rust 这层的改动：常量从一块变成三个数组，给 `capacity()` 个实例每个一份（N、R² mod N、np0）；`frame()` 按 ring 的种类填 `n`、`np0`、`n_shared`；进 Montgomery 形式的那次乘法从"乘一个共享常量"变成"乘 R² 数组"；`from_ubig` 的范围检查、三种梯乘的入口状态、`pow`、`inv`、`gcd` 都按实例自己的模数。
- 限制是设计决定的：一批一个形状，小模数按大的算；批量不超过 `capacity()`；`modulus()` 在多模数的 ring 上 panic（用 `moduli` 和 `modulus_of`）。
- 测试：`ring_with_per_instance_moduli`（五个形状上的全部逐元素运算加 `pow`、`inv`、`gcd`，对照主机，模数位数从 40 bit 到占满形状）、`per_modulus_errors`、`ladders_with_per_instance_moduli`（solo、warp、wide 各一个形状：Suyama 配逐实例纯量、Montgomery 配共用纯量、Weierstrass 对照带 y 坐标的乘法，还有 `is_zero` 和 `recover_per_modulus`）、`ecm_stage1_per_modulus`（三个数同批，各自的因子出现在自己的实例里）。`host::recover_per_modulus` 有主机单元测试。
- 示例 `ecpp_batch`：几个 N 进一个 ring，[s]P 一批，[q]([s]P) 一批。数论部分抽到了 `examples/common/ecpp.rs`，两个 ecpp 示例共用。
- 写测试时自己弄错、被测试纠正的有三处（都是对现有接口的记错，不是实现的错）：`mul_small(a, d)` 是 a·d / 2³²，不是 a·d；`select` 的标志是 1 取 a、0 取 b；模数是随机的奇数时值要挑和它互素的，`inv` 才有解。
- 验证（最终状态，1 号卡，当时被别的任务占着）：release 全套 32 项通过、1 项忽略，140 秒；debug 下跑了 5 项新的、1 项原有的逐实例模数测试和 9 项单模数的回归，全过，全套没有重跑（要 20 分钟以上，GPU 上有别的任务）；不开 GPU 的 `cargo test` 在 debug 和 release 下都过；`cargo clippy --all-targets -- -D warnings`、`cargo doc`、`cargo fmt --check` 都干净；三个示例都跑通。
- 没有做的：跨模数批量的吞吐没有单独计时（内核和同模数的完全一样，差别只在建 ring 时上传常量，`capacity()` 个实例每个两个数）；真实证明树里的分桶和调度；超过 `capacity()` 的批量（现在报错，而不是像单模数那样分波跑）。

### 13.8 模幂内核（2026-12-19）

起因是 ECPP 下降阶段的素性筛（`ecpp/PLAN-GPU.md` 的 M2）：每层 scan 的一批候选各做一次 2^(N−1) mod N，另有 SqrtPlan 的根。第 2 节里 powm 留在主机的决定从这里改过来。

**做了什么。**

- 设备端：`kernels/pow.cuh`。固定轮数的 square-and-multiply，从最高的窗口往下做，一轮 W 位：r ← r^(2^W) · a^digit，W 次平方加一次乘法。digit 不分支（乘法要整组线程同步）：内核开头把 a¹ 到 a^(2^W−1) 做进寄存器，每轮用 select 按 digit 取。窗口从指数的第 0 位往上铺，最高的一个窗口可能探出最长指数的最高位，那些位是 0；指数短的实例在自己最高位以上都是 0 位，digit 为 0 时乘的是 1，不动。Montgomery 形式的 1（R mod N）内核里现做，一次乘 R² mod N（`Frame.b`：单模数的 ring 里是共用常量，逐实例模数的 ring 里是数组）。边界证明在文件头：r < 2N，表里的数 < 2N，因子 < 4N，乘积 < 8N²，结果 < 2N，在 `Lazy2`。
- 窗口按变体定（`build.rs` 的 `pow_window`）：默认 W = 4；warp 族的 L = 5 和 solo 族从 L = 18 起用 3。都是量出来的，见下面的"窗口"。`DASHU_MONTY_CUDA_POW_W=1..4` 让所有变体用同一个窗口，重新量的时候用。内核名不变（`dmc_pow_<族><L>`），每个变体都有，不跟 `DASHU_MONTY_CUDA_LADDER_MAX_L` 走；变体表里多了 `pow_w`，`shape::pow_window` 查。嵌入从 29.0 MB 到 51.1 MB（每次乘法的代码按窗口宽度展开），构建从约一分钟到 71 秒。
- 参数块 `dmc_pow`（16 字节）：指数的小端字数组、每实例的字数、最长指数的位数。`inst.cu` 的宏改成按参数块的类型实例化（`DMC_BKERNEL`、`DMC_BBODY`），pow 和两个梯乘共用。
- Rust：`Op::Pow`、`sys::Pow`（`dmc_pow` 的镜像）。`sys::launch` 的第二个参数改成 `Option<*const c_void>`，ring 侧用 `launch_with<P: Copy>` 按块的类型给指针，梯乘和 pow 都走它。`frame_r2` 从 `mul_r2_kernel` 里抽出来：进 Montgomery 形式和 pow 的 1 用的是同一个 R² mod N。`MontgomeryRing::pow` 的签名不变（底一个缓冲区，`exp: &[UBig]` 每实例一个），实现从主机换成内核，在 `ring/pow.rs`；主机版 `host::pow_mod` 保留。
- `shape::suggest_pow(bits)`：给以模幂为主的 ring 选形状。`shape::suggest` 的规则是按单次乘法的吞吐量量的，模幂要按一条链的延迟选，见下面的"形状"。
- 示例 `examples/pow_bench.rs`：`ecpp/PLAN-GPU.md` 的 M2 要的微基准。1024、4096、20000 位的候选，指数 N−1，批量 1、64、256 和满形状；每个位数两张表，默认形状一张，`suggest_pow` 选的形状一张（不同的时候）；每批四步分开计时（建 ring、底上传、幂、结果下载）；主机单核和 24 线程对照（`DASHU_MONTY_CUDA_BENCH_THREADS`，默认 24，就是这台机器的配额）。`DASHU_MONTY_CUDA_BENCH_DEVICE` 选卡，`DASHU_MONTY_CUDA_BENCH_SHAPES=1` 加一张按形状的单实例表；`DASHU_MONTY_CUDA_BENCH_SHAPE=TPI,L` 配上 `..._NOHOST=1`、`..._NOCAP=1`、`..._ROWS=1,64` 用来量单个形状。

**验证。**

- `tests_pow`，6 项 GPU 测试，参考实现是 `host::pow_mod`（dashu 的 Montgomery 幂），和内核不是一套写法。只在 release 下跑（内核是同一份 nvcc 产物，debug 多出来的只有 Rust 侧的溢出检查和 `debug_assert!`，`pow` 里只有下标乘法）：默认构建在两张卡上全套各 40 项通过、1 项忽略，93 秒；`DASHU_MONTY_CUDA_POW_W=3` 和 `=4` 的两套构建（梯乘也在）全套也过，所以每个变体的两种窗口都对照过主机。
  - `pow_every_shape`：全部 188 个（族，L，TPI）组合，模数占满形状，底取三个级别的边界值（0、1、N−1、N、2N−1、2N、3N−1、3N、4N−1）加随机值，指数 16 种（0、1、2、2^31−1、2^31、2^32−1、2^32、2^33−1、2^61−1、2^64−1、2^64、2^64+5 和随机的），长度不等，批量不是整块。指数的位数不都是窗口的整数倍，最高一个窗口探出末字的情况也在里面。
  - `pow_exponent_kinds`、`pow_batch_lengths`（1、不满一块、一块、非整块、2 倍 `capacity()`）、`pow_with_per_instance_moduli`（solo、warp、wide 各一个形状，模数位数从 40 位到占满形状）、`pow_errors`、`fermat_batch`（64 个候选各一个模数的 2^(n−1)，与主机逐个相同；341、561 和一个素数通过）。
- `shape::pow_window`、`shape::suggest_pow` 有主机单元测试（按规则的每个档位）。
- 寄存器（`cuobjdump -res-usage`，sm_89，默认构建）：w5（W = 3）94、W5 152、w9 222、W9 236、s18（W = 3）248，不溢出；W = 4 的 s16、w12、w16、w20、w24、W16、W24 和 W = 3 的 s28 都是 255 个，栈 88 到 1224 字节。
- `DASHU_MONTY_CUDA_POW_W=1`、`=2` 的整套构建没有跑；这两个窗口只在扫描用的构建里（四个窗口一起编）过了 `tests_pow`。
- 写的时候错过的：
  1. 内核第一版的循环体把 select 的结果写进了刚算完平方的那个临时量，再平方一次，算出来是 (r²·f)²。冒烟测试（`fermat_batch`）第一个实例就不对；单编了一个小模数、短指数的用例才看清（结果是 a² 或 1）。
  2. 测试里 `upload_monty` 的值是 Montgomery 形式的数组，代表的是 v / R，我却按 v·R⁻¹ 去造期望值。
  3. 示例里主机计时错了一次：循环体不变时 LLVM 把三次 `Instant::now()` 提到了一起，量出来的"每次"是三次的和（60 ms，真值 20 ms）。输入在计时区间内过 `black_box` 才对。
  4. 窗口第一版从最高位往下对齐，最低一个不完整的窗口只覆盖到指数的低位，却按一个整窗口算：位数不是窗口整数倍的指数都错。改成从第 0 位往上铺，不完整的是最高的一个，高出的位是 0。
  5. W = 3 的窗口会跨字，最高的一个窗口的下标落到了指数末字之外，读到后面的实例的指数。加了越界判断。
  6. 加宽块那一版把 pow 的结果补齐到加宽块的整数倍，后面的运算却按 `shape.pad` 分配、按 `a.padded()` 启动，设备缓冲区越界写。并行跑测试时随机失败才发现（结果错的是别的测试）。那一版整个撤掉了，见下面。

**测量数据**（`examples/pow_bench`，L20，dashu 的 Montgomery 幂做主机对照，24 核配额）。机器空闲时量的（后台任务停了以后），多轮里取最好的一轮。

| N | 形状 | 常驻 | 批 | GPU 幂 | GPU 合计 | 主机单核 | 主机 24 核 | 24 核 ÷ GPU |
|---|---|---|---|---|---|---|---|---|
| 1024 | w9（TPI 4），W = 4 | 20608 | 1 | 2.49 ms | 2.53 ms | 0.36 ms | | |
| | | | 64 | 2.49 ms | 3.58 ms | 23.3 ms | 2.2 ms | 0.6 |
| | | | 256 | 2.50 ms | 3.73 ms | 93.2 ms | 8.9 ms | 2.4 |
| | | | 20608 | 13.8 ms | 28.8 ms | 7.50 s | 0.72 s | 25 |
| | w5（TPI 8），W = 3 | 14720 | 1 | 1.79 ms | 1.83 ms | | | |
| | | | 64 | 1.80 ms | 2.69 ms | 23.3 ms | 2.2 ms | 0.8 |
| | | | 256 | 1.81 ms | 2.80 ms | 93.2 ms | 8.9 ms | 3.2 |
| | | | 14720 | 12.6 ms | 24.1 ms | 5.36 s | 0.51 s | 21 |
| 4096 | w9（TPI 16），W = 4 | 5152 | 1 | 37.3 ms | 37.4 ms | 19.3 ms | | |
| | | | 64 | 37.3 ms | 38.6 ms | 1.24 s | 54.3 ms | 1.4 |
| | | | 256 | 37.4 ms | 39.6 ms | 4.95 s | 217 ms | 5.5 |
| | | | 5152 | 200 ms | 225 ms | 99.5 s | 4.37 s | 19.5 |
| | w5（TPI 32），W = 3 | 3680 | 1 | 27.0 ms | 27.1 ms | | | |
| | | | 64 | 27.1 ms | 28.2 ms | 1.24 s | 54.3 ms | 1.9 |
| | | | 256 | 27.2 ms | 29.4 ms | 4.95 s | 217 ms | 7.4 |
| | | | 3680 | 189 ms | 210 ms | 71.1 s | 3.12 s | 15 |
| 20000 | w20（TPI 32），W = 4 | 1104 | 1 | 1.58 s | 1.58 s | 1.80 s | | |
| | | | 64 | 1.58 s | 1.59 s | 115 s | 4.86 s | 3.1 |
| | | | 256 | 1.58 s | 1.60 s | 461 s | 19.4 s | 12 |
| | | | 1104 | 4.57 s | 4.63 s | 1989 s | 83.7 s | 18 |
| | W5（TPI 128），W = 4 | 828 | 1 | 1.29 s | 1.29 s | | | |
| | | | 64 | 1.29 s | 1.30 s | 115 s | 4.86 s | 3.7 |
| | | | 256 | 3.87 s | 3.89 s | 461 s | 19.4 s | 5.0 |
| | | | 828 | 11.6 s | 11.7 s | 1491 s | 62.8 s | 5.4 |

每个位数的第一种形状是 `shape::suggest` 给的（和梯乘共用一个 ring 时用它），第二种是 `shape::suggest_pow` 给的。每个位数只有一行"主机单核"，后面几种形状共用。"GPU 合计"包括建 ring（给批里每个实例算 R² mod N）、底上传和结果下载：4096 位以下不到幂的 5%，20000 位的满形状是 1% 到 4%。主机两列是按批量的估计：单核的一次幂乘以批量；24 核是 24 个同时跑时折算到每个的墙钟时间乘以批量，都假设线性。

读法：

1. **一条链的延迟**：1024 位 1.8 ms、4096 位 27 ms、20000 位 1.29 s，主机单核 0.36 ms、19 ms、1.8 s。1024 位和 4096 位还是比单核慢（5 倍、1.4 倍），20000 位起一条链就比单核快了。小批量时每个调度器上只有一个 warp 在跑，乘法链严格串行，每轮的 W 次平方和一次乘法都依赖上一轮（梯乘每步的 8 次乘法里有彼此独立的，能重叠）。
2. **批量到 256 为止总时间不变**（延迟受限），只有 20000 位的 W5 例外，256 个实例 3.9 s：它的内核每个线程 152 个寄存器，一个 SM 同时住得下 3 个块，256 个块摊到这块卡的 92 个 SM 上，多数 SM 上一个调度器要轮着跑 3 条链，时间就按链数涨。所以批越大越划算：64 个一批，1024 位主机快 1.2 倍，4096 位 GPU 快 1.9 倍，20000 位 3.7 倍；256 个一批 3.2、7.4、12 倍；满形状 15 到 25 倍。
3. **对 ECPP 的含义**：块 64 在 4096 位划算了（窗口法和形状之前是和 24 核持平），1024 位还是留在主机快，进 GPU 的位数下限在两者之间，没有细量；20000 位块 64 从 1.8 倍到 3.7 倍。超过 18428 位时 `suggest_pow` 给的是 wide 形状，批量超过一百多个就该换回 `suggest` 的形状（20000 位 256 个：1.58 s 对 3.87 s）。

**让块 64 在 4096 位划算：两条路都试了。** 第一版内核每位两次乘法，4096 位一批 59 ms，和 24 核持平。当时列了三条路，结果如下。

- **一组线程交错算几个实例：试的是它最省事的形式，加宽块，更慢。** 128 线程的块里每个调度器只有一个 warp，一条链；把块加到 256、512 线程，一个调度器上就有两到四条链（块里的实例不够时用补齐的实例填，底 0、指数 0，是实实在在的乘法）。w9 在 4096 位：128 线程 60 ms，256 线程 90 ms，512 线程 165 ms。加宽没有用，说明瓶颈不是"一个调度器上只有一条链可发"，补齐的实例还要占寄存器（估计是一条链的 warp 已经把调度器的发射能力用去大半，没有用 profiler 核实）；而且 wide 族在 512 线程下静态共享内存超过 48 KiB，编不过。同一组线程里字面意义上的交错（一个线程持两条链的数据）没有做：它要改实例和线程组的对应关系，而上面的结果说明瓶颈不在这儿，寄存器还要翻倍。
- **窗口法：有效。** 乘法链的长度按位数算，每位 2 次乘法降到 (W + 1) / W 次：W = 2 是 1.5，W = 3 是 1.33，W = 4 是 1.25。每个位数取最快的形状，单实例（1 到 256 个实例时间一样）：

| N | 形状 | W = 1 | W = 2 | W = 3 | W = 4 |
|---|---|---|---|---|---|
| 1024 | w5（TPI 8） | 2.96 ms | 2.05 ms | 1.79 ms | 2.05 ms |
| 2048 | w5（TPI 16） | 11.5 ms | 7.90 ms | 6.89 ms | 7.79 ms |
| 4096 | w5（TPI 32） | 45.1 ms | 31.1 ms | 27.0 ms | 31.0 ms |
| 8192 | w9（TPI 32） | 241 ms | 176 ms | 157 ms | 148 ms |
| 12288 | w13（TPI 32） | 666 ms | 518 ms | 460 ms | 469 ms |
| 16384 | w17（TPI 32） | 1.53 s | 1.14 s | 0.99 s | 0.97 s |
| 20000 | W5（TPI 128） | 2.10 s | 1.57 s | 1.40 s | 1.29 s |
| 24000 | W6（TPI 128） | | | 2.05 s | 1.92 s |

  默认形状上：w9（TPI 4，1024 位）3.98、2.93、2.63、2.49 ms；w9（TPI 16，4096 位）60.7、44.5、39.7、37.3 ms；w20（20000 位）2.72、2.00、1.89、1.58 s。

  W = 3 和 W = 4 的差别在两成以内，方向不整齐：W = 3 只在 warp 族的 L = 5 上稳定地快（13% 到 15%，1024、2048、4096 位都是），在 w13、w14 和 solo 族从 L = 18 起快 1% 到 7%；其余大都是 W = 4 快 2% 到 16%（只有 w2 是 W = 3 快 3%）。表要 15 × L 个寄存器，W = 4 从 L = 12 起就溢出，可是溢出 776 字节的 w20 还是 W = 4 快 16%。满形状（吞吐受限）两者相差 2% 以内。所以规则就是"4，除了量出来 3 更快的两处"。
- **按延迟选形状：有效，做成了 `shape::suggest_pow`。** 每个线程的 limb 少，链上的每一步就短。单实例，按形状扫（每个线程数上能放下 N 的最小的两个 L）：

| N | 最快的形状 | 时间 | `suggest` 的形状 | 时间 |
|---|---|---|---|---|---|
| 256 | w5（TPI 2） | 0.148 ms | 同左 | |
| 384 | w7（TPI 2） | 0.336 ms | 同左 | |
| 512 | w5（TPI 4） | 0.489 ms | w9（TPI 2） | 0.686 ms |
| 768 | w7（TPI 4） | 1.18 ms | 同左 | |
| 1024 | w5（TPI 8） | 1.79 ms | w9（TPI 4） | 2.49 ms |
| 1536 | w7（TPI 8） | 4.42 ms | 同左 | |
| 2048 | w5（TPI 16） | 6.89 ms | w9（TPI 8） | 9.53 ms |
| 4096 | w5（TPI 32） | 27.0 ms | w9（TPI 16） | 37.3 ms |
| 8192 | w9（TPI 32） | 148 ms | 同左 | |
| 12288 | w13（TPI 32） | 469 ms | 同左 | |
| 16384 | w17（TPI 32） | 0.97 s | 同左 | |
| 18500 | W5（TPI 128） | 1.20 s | w19（TPI 32） | 1.34 s |
| 20000 | W5（TPI 128） | 1.29 s | w20（TPI 32） | 1.58 s |
| 24000 | W6（TPI 128） | 1.92 s | w24（TPI 32） | 2.90 s |

  时间都是各自窗口下的（w5 是 W = 3，其余 W = 4）。规则：每线程最多 7 个 limb（8 个 limb 以内同 `suggest`，solo），线程数取满足它的最小的 2 的幂，最多 32；超过 576 个 limb（18428 位）换成 128 个线程，因为 32 个线程的 warp 要 19 个 limb 以上。13.6 里梯乘在每线程 5 个 limb 左右的形状上单条延迟最短，模幂在 4096 位以下也是（w5），再大是线程数先到顶。18428 位以上这条规则只适合小批量，见读法第 3 条。

**没有做的。**

- W = 5 以上：表要 31 × L 个寄存器，L = 8 起放不下；而窗口从 3 加到 4，乘法只省 6%（每位 1.33 次对 1.25 次），实测已经在慢 15% 到快 16% 之间摇摆。
- 滑动窗口（按指数现查表、每轮的位数不固定）：和"固定轮数、整组线程步调一致、不按数据分支"的模板冲突，每实例的指数又各不相同。
- 指数长短差得多的批：短的实例在自己最高位以上空转到最长的算完。ECPP 的批里指数都是 N−1、位数相同，不是问题。
- 超过 `capacity()` 的批量（现在报错，不像单模数的乘法那样分波跑）。
- 真实证明树里的调用：`ecpp/PLAN-GPU.md` 的 M2 还没有接，这里只有微基准。

### 13.9 变换族：`gpu_nmul` 的迁移（2026-12-21）

起因是 ECPP 在 16380 位以上的瓶颈：schoolbook 的乘法时间按位数的 2.2 到 2.8 次方涨，20480 位以上 GPU 的模幂和梯乘都跟不上。上游 `gpu_nmul.cuh`（"prime95 风格"的数论变换：数字本身的循环和负循环卷积，Montgomery 形式 R' = B^D − 1）在 L20 上大数时快得多。方案定的是先迁 `gpu_nmul`、再迁 `gpu_ntt`；这一节是前一半。

**做了什么。**

- **来源。** `kernels/gm/gpu_nmul.cuh` 取上游（commit `15188ce`，分支 `gpu-stage1-dynamic`）的第 1 到 864 行，也就是设备部分，逐字节不改；出处在 NOTICE（上游全文、所取部分、本文件的三个 SHA-256）。上游的主机部分用 GMP 建表，不要，表在 `src/nmul.rs` 里用 dashu 重算。
- **内核族。** `Family::Nmul`，族号 3，字母 `n`，内核 `dmc_<op>_n<LG>`，LG 取 10、11、12。一个数是 2^LG 个带符号的 b 位数字（b 从 LG+4 到 (53−LG)/2），一块 D/8 个线程（128、256、512）算一个实例，动态共享内存 `nm_smem_bytes(LG)`。形状 `Shape::nmul(lg, b)`：tpi 是 D/8，l 是 b；缓冲区的 limb 数取 (D·b − 10)/32，所以位数从 14300 到 81884。变体从 69 个到 72 个，嵌入 51.1 到 57.5 MB，构建 70 到 76 秒。
- **数字域。** 缓冲区存 x·R（R = 2^(32W)），`gpu_nmul` 算的是 x·R'。进数字域是一次乘 K2 = R'²/R 的积，出是一次乘 S = R 的积。乘积的输入小于 8N 时输出在 (−0.6N, 2.6N)。逐元素的 `mul`、`sqr`、`add`、`sub`、`neg`、`dbl`、`mul_small`、`reduce`、`select`、`is_zero`、进出 Montgomery 形式都有，接口和别的族一样；但逐元素的一次 `mul` 是进出各一次加乘积本身，比 schoolbook 的慢。这一族的好处全在融合内核里：模幂和两种梯乘各只进出一次。
- **每个模数的常量**（`src/nmul.rs`、`src/ring/nmul.rs`）。N 和 R' mod N 的数字；N' = −N⁻¹ mod R'、K2、S、K = R'/R、SR = R'R 的数字，以及它们在设备上的变换（`nmhat` 内核，一个变换一块）；给 `nm_to_limbs` 估商用的 N 的最高位下标和 `nhi`。**和方案不同**：N' 没有做 GPU 上的乘积树，而是主机上每个模数一次 dashu 的 `gcd_ext`，多线程并行。量下来够用（见下面"建 ring"），省掉三四百行新代码。
- **互素。** 乘积模 B^D − 1 进行，N 必须和它互素。3、5、17、257 整除每个 B^D − 1，所以随机的奇数只有一半行；大素数实际上不会撞上。`Shape::nmul_coprime(n)` 判断，不互素的模数建 ring 返回 `Error::TransformNotCoprime`，小于 B⁴ 的返回 `Error::ModulusTooSmall`。
- **模幂**（`dmc_nmul_pow_body`）。和 13.8 一样的固定轮数、窗口 4。a¹ 到 a¹⁵ 的表是数字域里的一条乘积链；表的存法按变换长度分（`dmc_nm_pow_table`，主机侧 `shape::pow_table_hats`，scratch 的大小跟着走）：LG 11、12 存变换（每项 4D 个字），LG 10 存数字（每项 D 个字），见下面"幂表的存法"。
- **梯乘。** 循环骨架从 schoolbook 的两个内核里抽成 `dmc_ladder_loop`（`kernels/ladder.cuh`）：上下文给出 `enter`、`restore`、`exit`、`zero` 和状态的类型，schoolbook 的 `dmc_monty` 在寄存器里的 limb 上（`monty_ctx.cuh` 多了这几个成员），变换族的 `dmc_nm_lctx` 在数字域的 scratch 里，状态按地址存，交换不搬数字。两种梯乘的一步是 `ladder_monty.cuh`、`ladder_weier.cuh` 的公式，2N 换成 P = 2.6N，每个差带着它的 3N；边界证明在 `nmul_kernels.cuh` 的文件头。新的原语两个：`dmc_nm_half`（奇数先加 N，再对带符号的数字算术右移）和 `dmc_nm_sub`（见下面第 4 条）。Suyama 模式内核里没有：主机把 σ/2³² 和 x(P) = 2 做成常数，走通用模式（`ring/ladder.rs` 的 `suyama_state`）。每步的乘积：Weierstrass 19 次加 2 次减半，Montgomery 10 次（状态各 1 次 `nm_add`、`nm_sub`，不占变换）。
- **其余。** `build.rs` 加族号 3，梯乘的编译规则改成和别的族一样按 L ≤ 上限（LG 10 到 12 都在）；`sys::launch` 带块大小和共享内存大小，模块缓存按变体索引；`Device::ring_per_modulus` 给变换族一次建好所有模数的常量。
- **基准。** `pow_bench`：按 ring 的容量分波，候选数挪到和 B^D − 1 互素，按形状的表里有变换族的形状，`DASHU_MONTY_CUDA_BENCH_REPS` 定轮数。`ladder_bench`：按形状的表里有变换族，`DASHU_MONTY_CUDA_BENCH_SHAPE=nLG,B` 在它的形状上出批量表，`..._NOHOST=1` 只跑 GPU，`..._COUNTS=1,64,128` 和 `..._REPS=1` 定批量和轮数（schoolbook 的 Weierstrass 梯乘 16384 位一条 9 秒，50000 位以上一条要几分钟，默认的表跑不完）。

**验证。**

- `tests_nmul.rs`，6 项 GPU 测试，对照主机（`tests_pow.rs`、`tests_ladder.rs` 的参考实现，和内核不是一套写法）：
  - `nmul_every_shape`：20 个 (LG, b) 形状各取两端，模数占满形状；全部逐元素运算，输入取三个级别的边界值（0、1、N−1、N、2N−1 到 4N−1）加随机值；批量长度不一；逐实例模数。
  - `nmul_pow_every_shape`：同样的 20 个形状，底取边界值，16 种指数（0、1、2、2^31−1 到 2^64+5 和随机的）。
  - `nmul_ladders`：两种梯乘在每个 LG 两端的 b 上，标量长短混在一批（0、1、2、2^32+5、2^37−1、随机），共享标量，标量的一个窗口；逐实例模数的 ring 把模数绕一圈。
  - `nmul_with_per_instance_moduli`、`nmul_errors`（含不互素和太小）、`nmul_ring_creation_time`。
- 单元测试：`nmul.rs` 里变换表按上游的规则重算一遍对照、数字的来回转换、每个模数的常量（含 `nhi` 的最高位数字不为零的情形，见下面第 1 条）；`shape.rs` 里变换族的形状跟着构建走。
- schoolbook 的内核只动了共用的循环骨架，它们的梯乘测试原样通过。两张卡各一遍全套：50 项通过、1 项忽略（原来的 40 项逐项都在）。clippy、fmt、doc 干净。
- 写的时候错过的：
  1. `nhi`（N 的最高四个数字的值，给估商用）的数字读反了，从最高位往下拼成了从次高位往上拼。只在最高位数字不满、后面又有非零数字的模数上错，所以是间歇的：整批的输出都是乱码。临时在内核里 printf、主机用精确算术对照才定位到；现在单元测试里有这个模数。
  2. 幂表第一版建到 a¹⁶，多出的一项正好写在下一个实例的 scratch 开头（表只需 a¹ 到 a¹⁵）。块之间错开几百纳秒到几微秒才撞上：GPU 空闲时各块锁步前进，所以"先做点主机活再启动"或"每次新建 ring"都不出错，300 次里错 225 次的只有 rounds = 0 的实例和紧跟在长指数后面的实例。我一开始按竞态查了很久，回头数 scratch 才看见。
  3. 梯乘的出口少了乘 S 的积：出来的是 x·R' 不是 x·R。X、Z 同差一个因子，`same_point` 的检查看不出来。
  4. `dmc_nm_sub` 第一版先减、负了再加 2N。D 个数字表示不了负数：规范化时溢出顶位的是 B^D，它不是 N 的倍数，之后加多少个 N 都补不回来，结果差了一个 B^D mod N。改成先把 3N 加到被减数上（一步里的每个减数都是乘积，小于 2.6N，所以差一定非负），结果的数字还是规范的。
  5. `dmc_nm_half` 加 N 的时候只改了各位的数字，"上一位是奇数"的判断没有把上一位加的 N 算进去。奇数路径一半的概率错。
  6. Weierstrass 翻倍的 X′ 写成了 XZ·2G（G = (b ZZ) ZZ），schoolbook 的内核是 XZ·2(b ZZ)，差一个 Z²。入口的 Z = 1 时看不出来，k = 3、5 的结果取自加法输出也看不出来；把第二步的每个中间量单独导出来和主机比才定位到，而我头两次的主机参照照抄了写错的公式，结果是"全对"。
  7. 测试里的参照写错过三次：取了 `random_curves` 末尾那条全零的曲线；窗口那段拿一条曲线的期望去比所有实例；下标错了一位。都是编译完才发现，每次一两分钟。
  8. ecpp 的测试并发跑的时候报 `CUDA_ERROR_INVALID_CONTEXT`：线程第一次碰驱动如果是加载模块或建 ring（不是启动内核），上下文没有绑到这个线程上。现在 `Device::ring`、`ring_per_modulus` 和 `ModuleSet::load` 都先 `bind_to_thread`。

**测量数据**（GPU 1 空闲，多轮取最好；schoolbook 的数和变换族的数是同一台机器、同一天量的）。

模幂（`pow_bench`，指数 N−1，内核的时间，秒；一批 1、64、192 个实例）：

| N | schoolbook 的形状 | 1 | 64 | 192 | 变换族 | 1 | 64 | 192 | 192 个 | 1 个 |
|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | w17 | 0.97 | 0.97 | 0.97 | n10 b17 | 0.71 | 0.69 | 0.94 | 1.04 | 1.36 |
| 20480 | w21 | 1.78 | 1.78 | 1.78 | n10 b21 | 0.90 | 0.87 | 1.17 | 1.52 | 1.98 |
| 24572 | w24 | 2.97 | 2.97 | 2.97 | n11 b15 | 1.44 | 1.43 | 2.56 | 1.16 | 2.06 |
| 32768 | W17 | 5.94 | 5.94 | 11.85 | n11 b17 | 1.90 | 1.90 | 3.41 | 3.48 | 3.13 |
| 49152 | W13 | 13.7 | 13.7 | 41.2 | n12 b16 | 3.98 | 4.11 | 12.6 | 3.27 | 3.45 |
| 65536 | W17 | 23.8 | 23.8 | 71.5 | n12 b17 | 5.32 | 5.49 | 16.8 | 4.25 | 4.48 |
| 81884 | W20 | 40.9 | 40.9 | 122.7 | n12 b20 | 6.64 | 6.87 | 21.2 | 5.80 | 6.16 |

后两列是变换族对 schoolbook 的倍数。schoolbook 一列是 `suggest` 给的形状（16384 位也是 `suggest_pow` 的），20480 位另有 W6（128 线程）：1.64 / 1.64 / 4.91 s，32768 位另有 W9：4.85 / 4.85 / 14.5 s。变换族一批超过容量就分波：n10 的容量 644，n11 368，n12 92；192 个在 n12 上是三波（92 + 92 + 8）。

幂表的存法（同一批形状，秒，1 / 64 / 192）：

| N | 变换族 | 存变换 | 存数字 |
|---|---|---|---|
| 16384 | n10 | 0.78 / 0.78 / 1.06 | 0.71 / 0.69 / 0.94 |
| 20480 | n10 | 0.98 / 0.99 / 1.36 | 0.90 / 0.87 / 1.17 |
| 24572 | n11 | 1.44 / 1.45 / 2.62 | 1.48 / 1.47 / 2.67 |
| 32768 | n11 | 1.90 / 1.92 / 3.50 | 1.97 / 1.95 / 3.56 |
| 49152 | n12 | 3.98 / 4.17 / 12.8 | 4.21 / 4.28 / 12.9 |
| 65536 | n12 | 5.33 / 5.55 / 17.0 | 5.61 / 5.71 / 17.3 |
| 81884 | n12 | 6.65 / 6.94 / 21.4 | 7.01 / 7.14 / 21.6 |

梯乘（`ladder_bench`，一条曲线，纯量是模数的一半长，秒；Montgomery / Weierstrass）：

| N | schoolbook | 变换族 | Weierstrass 的倍数 |
|---|---|---|---|
| 16384 | W9：3.80 / 8.96 | n10 b17：2.83 / 5.88 | 1.52 |
| 20480 | W11：6.55 / 15.7 | n10 b21：3.51 / 7.39 | 2.13 |
| 24572 | W12：8.59 / 20.7 | n11 b15：5.59 / 11.3 | 1.83 |
| 32768 | W9（128 线程）：15.4 / 36.3 | n11 b17：7.46 / 15.1 | 2.41 |
| 49152 | W13：40.6 / 95.3 | n12 b16：17.6 / 32.3 | 2.95 |
| 65536 | 没量 | n12 b17：22.9 / 42.6 | |
| 81884 | 没量 | n12 b20：28.5 / 53.2 | |

schoolbook 一列是基准里表用的形状（线程数最少的有梯乘的形状），不是 ecpp 的 `ladder_shape` 给的（16384 位是 w16）。两族的时间到 64 条曲线都不变；变换族 16384 位 128 条 3.2 / 6.8 s，192 条 3.9 / 8.1 s，368 条（梯乘的容量）4.6 / 9.3 s；schoolbook 16384 位到 128 条不变，256 条 7.6 / 18.1 s。

建 ring（主机，毫秒）：1 个模数 1.0（16384 位）到 8.8（81884 位）；64 个 10 到 70；192 个 27 到 210。schoolbook 的对应是 0.05 到 0.1、5 到 17、12 到 27。

读法：

1. **模幂在 20480 位起都该换。** 192 个一批快 1.5 倍（20480）到 5.8 倍（81884），64 个以内从 16384 位起就快（1.4 到 6.2 倍）。只有 16384 位的一波 192 个是持平的（0.94 对 0.97，算上建 ring 还多 0.02 s），所以 ecpp 在那里只给 64 个以内的批（`ecpp/src/engine/gpu.rs` 的 `NMUL_POW_BITS`、`NMUL_SMALL_BATCH`）。
2. **波不是平的。** n10、n11 的内核到 64 个实例时间不变，192 个是 64 个的 1.35 倍（LG 10）或 1.8 倍（LG 11）；n12 一个 ring 只装 92 个，64 个和 92 个一样。所以每个实例的代价随波变大而下降（16384 位：64 个 10.8 ms，192 个 4.9 ms），但扫描平均第 64 个候选就找到素数，波太大尾巴白算；ecpp 的波仍是 192（`POW_WAVE`），n12 按 ring 的容量自动切成 92。这个波的大小没有按扫描里"第几个候选命中"的真实分布调过。
3. **变换长度越大，每个数字位的效率越低。** 变换的代价约是 D·log D，所以同一长度里 b 越大越划算：24576 位落在 n11 的最低端（b = 15），梯乘比 20480 位的 n10 慢一半以上（11.3 对 7.4 s）。`suggest_nmul` 取能装下的最短长度、最小的 b，在给定的长度里是对的；长度之间的空档（21505 到 30719 位、43009 到 65535 位）是这一族的固有损失。b 在同一长度里差 20% 的位数，时间只差百分之几（按形状的表，16384 到 49152 位量过）。
4. **梯乘的收益比模幂小一档**（16384 位 1.5 倍对 1.4 倍差不多，49152 位 3 倍对 3.3 倍），因为每步要算的状态变换和乘积一样多。ecpp 一层的 twist 只有 2 到 6 条，一批就是一条曲线的延迟，所以从 16384 位起就换（`NMUL_MIN_BITS`）。
5. **建 ring 贵了一个量级**，但和一次模幂（0.7 到 6.6 s）比仍是 0.1% 到 3%。每个模数的 `gcd_ext`（求 N'）是大头，n12 上一个模数 5 到 9 ms；要再快就是方案里原本的乘积树。

**没有做的，和方案不同的。**

- 方案里 N' 的 GPU 乘积树没做（见上）。新建一个基准例程也没做，两个基准都是扩已有的。
- 81885 到 98300 位这一段变换族覆盖不到，还是 schoolbook；要等第二阶段的 `gpu_ntt`（到 262140 位）。
- 族名是 `Nmul`（跟上游的文件名），不是方案里的 `Ntt`。
- 窗口宽度没有按变换族重量（仍是 4）；WG 11、12 存变换省下的是乘法里的正向变换，窗口加宽到 5 的收益没有评估。
- `dmc_mul_small_*` 的静态共享内存 `xchg[DMC_NMUL_MAX_THREADS]`（4304 字节）在变换族里用不上，没清。
- 变换族梯乘在 65536、81884 位的 schoolbook 对照没有量（一条要几分钟）；按模幂的倍数推，大约是 5 倍和 6 倍。
- `suggest`、`suggest_pow`、`suggest_ladder` 仍只给 schoolbook 的形状；变换族的形状要调用方自己拿（`suggest_nmul`），ecpp 这么做了。别的调用方（ECM 的示例）没接。
- 真实证明树里的证据只有间接的。ecpp 的单元测试里走了引擎 `powers` 的是模幂（16384 位 60 个、20480 位 66 个的 Miller–Rabin，20480 位 130 个和 49152 位 93 个的短指数模幂，里面有和 B^D − 1 不互素的模数）；梯乘在 ecpp 里的路径（`check` 的逐模数 ring 和回退）靠的是 monty-cuda 自己的 `nmul_ladders`。16384 位的整证明新旧二进制各跑了一次（2026-12-21，同一个素数、种子 1、24 线程，449 步，两个并行各占一张卡，都是 3292 s）：步骤段逐字节相同，但这个证明走不到变换族——第 0 层是 192 个的一波（16384 位时只有 64 个以内的批才换族），第 1 层起就在 16384 位以下——它说明的只是其余的地方没变。20480 位以上的整证明没有跑过。

### 13.10 按互异模数建的常数（2026-12-23）

ecpp 的平方根一批几百个数模同一个 n（x³ + ax + b 的根），`ring_per_modulus` 却给每个实例
算一份常数，每份一个 `gcd_ext`。改了两处：

- **本库**：`ring::distinct_of` 把批次按互异模数去重，常数算一遍、重复条目展开时复用
  （schoolbook 的 R²/np0 和变换族的 `nmul::moduli` 都是）；设备上的常数数组仍是每实例一份，
  内核不动。`nmul_with_repeated_moduli` 测重复模数的 ring。
- **ecpp**：`powers` 认出"整批一个模数"后不走 `ring_per_modulus`，走 `Device::ring`——
  单模数 ring 常数一份、广播，整批一次调用（单模数 ring 不限批次长度，`pow_batch_lengths`
  早就测过 2 倍容量的批次）；ecpp 的 `on_gpu` 给这种批次配了按一份常数算的价
  （`gpu_ms_of_one_modulus`）。

`ring_bench`（新基准例程，仿 `pow_bench` 计时）在 GPU1/L20 上量的，机器被一个 37k 位的证明
占满 24 线程：绝对值偏大，前后同一负载，比例可信。36910 位（n11:19，容量 368）：

| ring 的构建 | 92 个 | 229 个 | 744 个 |
|---|---|---|---|
| 相同模数，前 | 28.5 ms | 99.0 ms | 369.0 ms |
| 相同模数，后 | 8.3 ms | 31.4 ms | 115.0 ms |
| 互异模数，前 / 后 | 31.0 / 30.6 ms | 105.7 / 110.7 ms | 374.4 / 399.9 ms |

去重后 3.2 倍，剩下的大头是按实例的展开（每份常数 ~50 KB 的 clone）和按实例的上传；互异
模数不变。落到 ecpp：一个 744 根的平方根调用，ring 从 3 个波 × 368 份（~450 ms）变成一份
（~5 ms）加一次调用。

**没有做的**：`ring_per_modulus` 的设备常数数组仍按实例上传（n11 上 744 份 ≈ 158 MB）；
要省得让内核按广播取常数，动参数块。整批一个模数的调用已经从 ecpp 那边走 `Device::ring`
（一份常数）了，本库这个上限只在调用方真传一串重复模数时才碰到。

### 13.11 超容量的批在构造期被拒（2026-12-23）

`ring_per_modulus` 的文档一直承诺"更长的批是 [`Error::BatchTooLarge`]"，但检查原来在操作期
（`fit`，`from_ubig` 和启动才调）：构造照常成功，到第一个操作才报错。调用方（ecpp 的
`powers`）的降波重试包在**构造**外面，接不到它——错误直接逃出去，整批静默回退到主机。
ecpp 的波 384 撞上 n11 形状的容量 368 时就是这样（cert51，36910 位的证明：一个 384 测试的
Miller–Rabin 波 155 s，是 GPU 速度的 ~28 倍；分界线精确落在容量上——349 个测试走 GPU，
384 个走主机）。现在 `new_per_modulus` 在算出容量后立刻拒绝超长的批，ecpp 的重试环当场把
波裁到容量；`per_modulus_errors` 加了构造期的断言。波被裁到容量后，LG11 上一波 368 对两波
192 每实例仍便宜 ~26%，ecpp 的 `POW_WAVE=384` 保持。

### 13.12 lg = 12 的数字位宽向下打开（2026-12-24）

`nmul_b_range` 把 lg = 12 的 b 从 16..=20 开到 12..=20（其余 lg 不动）：43008–65500 位的带里
原来没有形状（lg = 11 到 43008 封顶，lg = 12 从 65500 起），46620 位的数按 65500 位宽算。
实测（capacity_sweep，46620 位操作数、92 实例一波的墙钟）：b = 12/13/14/15 全部 3.93–4.11 s，
与 b = 16 的 4.17 s 几乎持平——**变换长度 D = 4096 才是代价的主项，数字位宽不是**，垫宽的
浪费只在 H2D 的传输量（毫秒级）。位宽打开的收益在别处：suggest_nmul(46620) 从 n12:16 改到
n12:12（49152 位宽对 46620 位，垫宽 40% → 5%），上传/下载的传输量降三分之一；lg = 12 的
容量 92/环不变。

**精度的裁决是测试，不是推导**：NM_BMIN = lg + 4 在上游文件里没有推导，我们的第一性重建
（精确重建界 b + lg < 26）反而与 b = 16 允许值矛盾。`nmul_at_the_band`（新测试）在 b = 12–15
的每个形状上、43008–49142 位的混合尺寸模数上逐项对照主机（mul、短指数 pow、全长指数 pow），
全部一致；既有的逐形状 agreement 矩阵随 compiled_nmul() 自动覆盖新形状。 kernels/gm/ 原样
未动——b 是变体的运行时参数（nmul_kernels.cuh 的文件头），fatbin 不需要重编。

## 附：相关位置

- `~/gmp-ecm-gpu-stage1`：后端来源。`gpu_mont.cuh`、`gpu_common.cuh`、`gpu_kset.cuh`、`gpu_kernels.cu`、`gpu_stage1_kernel.cuh`、`gpu_stage1.cu`、`gpu_dev/gpu_arith_test.cu`（一致性测试的参照）；`gpu_nmul.cuh`（变换族，13.9；`nmul_test.cu` 是它的一致性测试，主机部分要 GMP，没有用）。
- `/tmp/dashu-ref/dashu-int-0.6.2`：dashu-int 源码参考，仅用于核对 API。
- `/root/elliptic/third_party/cudarc-0.19.10`：cudarc 源码参考，仅用于核对 API。crate 本身从 crates.io 取依赖，这个目录可以删。
