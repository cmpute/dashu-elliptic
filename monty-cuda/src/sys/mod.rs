//! Private: the embedded kernels, their variant table and the launch path.
//!
//! [`Frame`] mirrors `struct dmc_frame` of `kernels/frame.h`: the parameter
//! block every kernel takes.  [`Nmul`] and [`NmJob`] mirror those of the
//! transform family, `struct dmc_nmul` and `struct dmc_nmjob` of
//! kernels/nmul_kernels.cuh, which its kernels take in place of the TPI.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::result::{self, DriverError};
use cudarc::driver::{CudaContext, CudaFunction, CudaStream};
use cudarc::nvrtc::Ptx;

use crate::error::Error;
use crate::shape::{self, Shape};

/// Block size of every kernel (`DMC_TPB` in kernels/frame.h).
pub(crate) const TPB: u32 = 128;

/// One of the kernels of a variant; also the part of its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    /// r = a · b / R: also squaring, into and out of Montgomery form.
    Mul,
    /// add, sub, dbl, neg or select by the opcode.
    Lin,
    /// r = a · d / 2^32.
    MulSmall,
    /// r = a mod N, optionally out of Montgomery form, optionally zero flags.
    Reduce,
    /// r = a^e mod N, the whole bit loop (`dmc_pow` in kernels/pow.cuh).
    Pow,
    /// The ladder on a Montgomery curve (`dmc_ladder` in kernels/ladder.cuh).
    MLadder,
    /// The ladder on a Weierstrass curve.
    WLadder,
    /// r = a · R: into Montgomery form, in one product (`dmc_tomonty` of
    /// the transform family; the schoolbook kernels do it with mul and the
    /// R^2 mod N of the ring).
    ToMonty,
    /// The hats of numbers: how a ring of the transform family makes its
    /// constants (`dmc_nmhat`).
    NmHat,
}

impl Op {
    /// The kernels every variant has.
    const ALWAYS: [Op; 5] = [Op::Mul, Op::Lin, Op::MulSmall, Op::Reduce, Op::Pow];
    /// The kernels only the transform family has, in the order
    /// [`ModuleSet::extra`] keeps them.
    const NMUL_ONLY: [Op; 2] = [Op::ToMonty, Op::NmHat];

    /// Whether the kernel needs [`Ladder`].
    pub(crate) fn is_ladder(self) -> bool {
        matches!(self, Op::MLadder | Op::WLadder)
    }
}

/// Every operation with the part of the kernel names.
pub(crate) const OPS: [(Op, &str); 9] = [
    (Op::Mul, "mul"),
    (Op::Lin, "lin"),
    (Op::MulSmall, "mul_small"),
    (Op::Reduce, "reduce"),
    (Op::Pow, "pow"),
    (Op::MLadder, "mladder"),
    (Op::WLadder, "wladder"),
    (Op::ToMonty, "tomonty"),
    (Op::NmHat, "nmhat"),
];

include!(concat!(env!("OUT_DIR"), "/variants.rs"));

/// The parameter block of the kernels: `struct dmc_frame` in
/// kernels/frame.h.  The pointers are device addresses.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    pub n: u64,
    pub np0: u64,
    pub limbs: u32,
    pub count: u32,
    pub a: u64,
    pub b: u64,
    pub flags: u64,
    pub r: u64,
    pub d: u32,
    pub n_shared: u32,
    pub bcast: u32,
}

// No padding where the C struct has none.
const _: () = assert!(std::mem::size_of::<Frame>() == 72);

/// The ladder kernels' parameter block: `struct dmc_ladder` in
/// kernels/ladder.cuh.  The pointers are device addresses.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ladder {
    /// The scalars: `s_words` words per instance, one for all if `s_shared`.
    pub s_bits: u64,
    /// Suyama's sigmas, one word per instance; 0 without.
    pub d_list: u64,
    /// The constants of the step, per instance.
    pub consts: u64,
    /// On entry, per instance: aX, aZ, bX, bZ.
    pub state: u64,
    /// On exit: aX, per instance.
    pub rx: u64,
    /// On exit: aZ, per instance.
    pub rz: u64,
    pub s_words: u32,
    /// Steps: one less than the bit length of the longest scalar.
    pub b_count: u32,
    pub s_shared: u32,
}

// No padding where the C struct has none.
const _: () = assert!(std::mem::size_of::<Ladder>() == 64);

/// The power kernel's parameter block: `struct dmc_pow` in kernels/pow.cuh.
/// The pointer is a device address.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pow {
    /// The exponents: `e_words` little-endian words per instance.
    pub e_bits: u64,
    pub e_words: u32,
    /// Rounds: the bit length of the longest exponent.
    pub b_count: u32,
}

// No padding where the C struct has none.
const _: () = assert!(std::mem::size_of::<Pow>() == 16);

/// The parameter block of the transform kernels: `struct dmc_nmul` in
/// kernels/nmul_kernels.cuh.  The pointers are device addresses.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Nmul {
    pub p: [u32; 2],
    /// -1/p mod 2^32.
    pub pinv: [u32; 2],
    /// 2^32 / D mod p, and its Shoup constant.
    pub sc: [u32; 2],
    pub sc_sh: [u32; 2],
    /// The tables of the transforms: w^k, w^-k (D/2 Shoup pairs each),
    /// psi^i and psi^-i 2^32 / D (D each).
    pub w: [u64; 2],
    pub wi: [u64; 2],
    pub psi: [u64; 2],
    pub ipsi: [u64; 2],
    /// 1/p0 mod p1, and its Shoup constant.
    pub g: u32,
    pub g_sh: u32,
    pub p01: u64,
    /// Digit bits.
    pub b: u32,
    /// Moduli of the ring: instance i takes i % moduli.
    pub moduli: u32,
    /// Per modulus: N, then R' mod N; D digits each.
    pub dig: u64,
    /// Per modulus: the hats of N', N, K2, S, K, SR; 4 D words each.
    pub hats: u64,
    /// Per modulus: the index of N's top nonzero digit.
    pub ntops: u64,
    /// Per modulus: N / B^(ntop - 3).
    pub nhis: u64,
    /// Per modulus: 2 N, `Frame.limbs` words.
    pub n2: u64,
    /// Scratch of the batch: `stride` words per instance.
    pub scratch: u64,
    pub stride: u32,
}

// No padding where the C struct has none.
const _: () = assert!(std::mem::size_of::<Nmul>() == 176);

/// The work of the hat kernel: `struct dmc_nmjob` in
/// kernels/nmul_kernels.cuh.  The pointers are device addresses.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NmJob {
    /// The numbers: D digits each, `sa` words apart.
    pub a: u64,
    /// Their hats: 4 D words each, `sh` words apart.
    pub h: u64,
    pub count: u32,
    pub sa: u32,
    pub sh: u32,
}

// No padding where the C struct has none.
const _: () = assert!(std::mem::size_of::<NmJob>() == 32);

/// The kernels of one variant, loaded.
pub(crate) struct ModuleSet {
    shape: Shape,
    /// The kernels every variant has, indexed by [`Op::ALWAYS`].
    funcs: [CudaFunction; 5],
    /// The kernels of the transform family, indexed by [`Op::NMUL_ONLY`];
    /// None for the schoolbook variants.
    extra: Option<[CudaFunction; 2]>,
    /// The ladder kernels, when the variant was built with them.
    ladders: Option<[CudaFunction; 2]>,
    /// Threads of a block, and the dynamic shared memory a launch takes:
    /// the schoolbook kernels [`TPB`] and none; the transform kernels
    /// 2^lg / 8 and the transforms' own.
    pub threads: u32,
    pub shared: usize,
}

impl ModuleSet {
    /// Loads the variant of `shape` into the context.  The shapes of one
    /// transform length share a variant whatever their digit bits.
    pub(crate) fn load(ctx: &Arc<CudaContext>, shape: Shape) -> Result<ModuleSet, Error> {
        // the loading is a driver call like any other: the context has to be
        // the calling thread's, whichever thread it is (a kernel's launch
        // binds it too, but this may come first)
        ctx.bind_to_thread().map_err(Error::Driver)?;
        let family = shape::family_index(shape.family());
        let variant_l = shape::variant_l(shape);
        let variant = VARIANTS
            .iter()
            .find(|v| v.family == family && v.l == variant_l)
            .ok_or(Error::ShapeUnavailable {
                tpi: shape.tpi,
                l: shape.l,
            })?;
        let module = ctx
            .load_module(Ptx::from_binary(variant.fatbin.to_vec()))
            .map_err(|e| load_error(ctx, e))?;
        let load = |op: Op| -> Result<CudaFunction, Error> {
            let (_, part) = OPS.iter().find(|(o, _)| *o == op).expect("a kernel");
            let name = format!("dmc_{part}_{shape}");
            module.load_function(&name).map_err(|e| match e.0 {
                cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_FOUND => Error::KernelNotFound(name),
                other => Error::Driver(DriverError(other)),
            })
        };
        let funcs = match Op::ALWAYS.map(load) {
            [a, b, c, d, e] => [a?, b?, c?, d?, e?],
        };
        let ladders = if variant.ladders {
            Some([load(Op::MLadder)?, load(Op::WLadder)?])
        } else {
            None
        };
        let (extra, threads, shared) = if variant.family == 3 {
            let extra = match Op::NMUL_ONLY.map(load) {
                [a, b] => [a?, b?],
            };
            // the transforms' shared memory: 2 * NM_PADDED (D) words
            let d = 8 * shape.tpi as usize;
            let shared = 2 * (d + d / 32) * 4;
            for f in funcs.iter().chain(extra.iter()) {
                set_shared_memory(f, shared)?;
            }
            (Some(extra), shape.tpi, shared)
        } else {
            (None, TPB, 0)
        };
        Ok(ModuleSet {
            shape,
            funcs,
            extra,
            ladders,
            threads,
            shared,
        })
    }

    /// The function of an operation; a ladder is missing when the variant
    /// was built without them.
    pub(crate) fn get(&self, op: Op) -> Result<&CudaFunction, Error> {
        if op.is_ladder() {
            self.ladders
                .as_ref()
                .map(|[m, w]| if op == Op::MLadder { m } else { w })
                .ok_or(Error::LadderUnavailable {
                    tpi: self.shape.tpi,
                    l: self.shape.l,
                    max_l: LADDER_MAX_L,
                })
        } else if let Some(index) = Op::NMUL_ONLY.iter().position(|o| *o == op) {
            self.extra
                .as_ref()
                .ok_or(Error::ShapeUnavailable {
                    tpi: self.shape.tpi,
                    l: self.shape.l,
                })
                .map(|e| &e[index])
        } else {
            let index = Op::ALWAYS.iter().position(|o| *o == op).expect("an op");
            Ok(&self.funcs[index])
        }
    }

    /// Launches an operation for `blocks` blocks in the configuration of
    /// the variant; `params` point to the kernel's parameters, which are
    /// copied at launch.
    pub(crate) fn launch(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &CudaStream,
        op: Op,
        params: &mut [*mut c_void],
        blocks: u32,
    ) -> Result<(), Error> {
        launch_cfg(
            ctx,
            stream,
            self.get(op)?,
            params,
            self.threads,
            self.shared,
            blocks,
        )
    }
}

/// Lets a kernel take `shared` bytes of dynamic shared memory: the default
/// is 48 KiB, and the longest transforms need more.
fn set_shared_memory(func: &CudaFunction, shared: usize) -> Result<(), Error> {
    unsafe {
        cudarc::driver::sys::cuFuncSetAttribute(
            func.cu_function(),
            cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            shared as std::ffi::c_int,
        )
    }
    .result()
    .map_err(Error::Driver)
}

fn load_error(ctx: &Arc<CudaContext>, e: DriverError) -> Error {
    match e.0 {
        cudarc::driver::sys::CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => {
            let compute_capability = ctx.compute_capability().unwrap_or((0, 0));
            Error::NoBinaryForDevice {
                compute_capability,
                compiled_for: ARCHES.to_vec(),
            }
        }
        other => Error::Driver(DriverError(other)),
    }
}

/// The version the CUDA driver reports (13000 for 13.0); initialises the
/// driver.
pub(crate) fn driver_version() -> Result<u32, Error> {
    result::init().map_err(Error::Driver)?;
    let mut version: std::ffi::c_int = 0;
    unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) }
        .result()
        .map_err(Error::Driver)?;
    Ok(version as u32)
}

/// Launches a schoolbook kernel `func` for `blocks` blocks of [`TPB`]
/// threads on `stream` with the parameters `frame`, a parameter block
/// (`block`, for the kernels that take one: a [`Ladder`] or a [`Pow`]) and
/// the TPI.  They are copied at launch.
pub(crate) fn launch(
    ctx: &Arc<CudaContext>,
    stream: &CudaStream,
    func: &CudaFunction,
    frame: &Frame,
    block: Option<*const c_void>,
    tpi: u32,
    blocks: u32,
) -> Result<(), Error> {
    ctx.bind_to_thread().map_err(Error::Driver)?;
    let mut tpi = tpi;
    // the frame and the TPI for every kernel; the block in between
    let frame_ptr = (frame as *const Frame).cast::<c_void>().cast_mut();
    let tpi_ptr = (&mut tpi as *mut u32).cast::<c_void>();
    let block_ptr = block.map_or(std::ptr::null_mut(), |p| p.cast_mut());
    let (mut two, mut three) = ([frame_ptr, tpi_ptr], [frame_ptr, block_ptr, tpi_ptr]);
    let args: &mut [*mut c_void] = match block {
        Some(_) => &mut three,
        None => &mut two,
    };
    launch_cfg(ctx, stream, func, args, TPB, 0, blocks)
}

/// Launches `func` for `blocks` blocks of `threads` threads with `shared`
/// bytes of dynamic shared memory on `stream`; `params` point to the
/// kernel's parameters, which are copied at launch.
fn launch_cfg(
    ctx: &Arc<CudaContext>,
    stream: &CudaStream,
    func: &CudaFunction,
    params: &mut [*mut c_void],
    threads: u32,
    shared: usize,
    blocks: u32,
) -> Result<(), Error> {
    ctx.bind_to_thread().map_err(Error::Driver)?;
    unsafe {
        result::launch_kernel(
            func.cu_function(),
            (blocks, 1, 1),
            (threads, 1, 1),
            shared as u32,
            stream.cu_stream(),
            params,
        )
    }
    .map_err(Error::Driver)
}

/// Multiprocessors of the context's device.
pub(crate) fn sm_count(ctx: &Arc<CudaContext>) -> Result<u32, Error> {
    ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .map(|n| n as u32)
        .map_err(Error::Driver)
}

/// Instances of `shape` that can be resident at once for a kernel `func` of
/// the variant: multiprocessors × resident blocks per multiprocessor ×
/// instances per block.
pub(crate) fn capacity(
    func: &CudaFunction,
    variant: &ModuleSet,
    shape: Shape,
    sms: u32,
) -> Result<usize, Error> {
    let blocks = func
        .occupancy_max_active_blocks_per_multiprocessor(variant.threads, variant.shared, None)
        .map_err(Error::Driver)?
        .max(1);
    Ok(sms as usize * blocks as usize * shape.instances_per_block())
}
