//! [`MontgomeryRing`]: one or several moduli in one shape, and the batch
//! operations on its buffers.
//!
//! The ring holds what the kernels need for its moduli (N, -N^-1 mod 2^32
//! and R^2 mod N, on the device) and the kernels of its shape.  Every
//! operation is one kernel launch over a batch.  A ring of the transform
//! family holds that family's constants as well (`nmul`).

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DeviceRepr};
use dashu_int::ops::BitTest;
use dashu_int::UBig;

use crate::error::Error;
use crate::limbs;
use crate::shape::Shape;
use crate::sys::{self, ModuleSet, Op};

mod ladder;
mod launch;
mod nmul;
mod ops;
mod pow;

pub(crate) use nmul::NmulTables;

pub use ladder::{LadderInput, Scalar};

/// Opcodes of the `lin` kernel (`DMC_LIN_*` in kernels/frame.h).
pub(crate) const LIN_ADD: u32 = 0;
pub(crate) const LIN_SUB: u32 = 1;
pub(crate) const LIN_DBL: u32 = 2;
pub(crate) const LIN_NEG: u32 = 3;
pub(crate) const LIN_SELECT: u32 = 4;

/// Modes of the `reduce` kernel (`DMC_REDUCE_*`).
pub(crate) const REDUCE_PLAIN: u32 = 0;
pub(crate) const REDUCE_FROM_MONTY: u32 = 1;

/// Modes of the `mladder` kernel (`DMC_LADDER_*` in kernels/ladder.cuh).
pub(crate) const LADDER_SUYAMA: u32 = 0;
pub(crate) const LADDER_MONTY: u32 = 1;

/// A shape with the modulus of every instance, or with several: instance i
/// then computes with `moduli[i % moduli.len()]`.  Every operation is a
/// batch operation over the instances of the ring.
///
/// Make one with [`Device::ring`](crate::Device::ring), or with several
/// moduli with [`Device::ring_per_modulus`](crate::Device::ring_per_modulus).
pub struct MontgomeryRing {
    ctx: Arc<CudaContext>,
    shape: Shape,
    /// The moduli: the one of every instance, or those of the instances
    /// taken by `i % len`.
    moduli: Vec<UBig>,
    /// With one modulus, its constants on the device: [R^2 mod N | 1 | N |
    /// np0], `limbs` words each for the first three.
    single: Option<SingleConsts>,
    /// With several moduli, the constants of the instances on the device.
    per: Option<PerConsts>,
    /// With a shape of the transform family, its constants and parameter
    /// block.
    nmul: Option<nmul::NmulRing>,
    funcs: Arc<ModuleSet>,
    sms: u32,
    capacity: OnceLock<usize>,
}

/// The device constants of a ring with one modulus.  Kept for its memory;
/// the kernels are given the address.
struct SingleConsts {
    #[allow(dead_code)]
    data: CudaSlice<u32>,
    addr: u64,
}

/// The device constants of a ring with several moduli, for as many
/// instances as the ring's [`MontgomeryRing::capacity`] holds: every N_i
/// and R^2 mod N_i (a number each), and every np0_i (a word each), the
/// instances taking the moduli in turn.
struct PerConsts {
    #[allow(dead_code)]
    data: CudaSlice<u32>,
    #[allow(dead_code)]
    np0: CudaSlice<u32>,
    addr_n: u64,
    addr_r2: u64,
    addr_np0: u64,
    /// How many instances the arrays hold.
    instances: usize,
}

/// -N^-1 mod 2^32 for an odd N, by Newton iteration: x' = x (2 - N x)
/// doubles the number of correct bits, and x = N is right in one.
pub(crate) fn neg_inverse_mod_2_32(n0: u32) -> u32 {
    let mut x = n0;
    for _ in 0..5 {
        x = x.wrapping_mul(2u32.wrapping_sub(n0.wrapping_mul(x)));
    }
    x.wrapping_neg()
}

/// The distinct values of `ns`, and for every entry the index of its value
/// among them: a batch with one modulus repeated (the square roots of one
/// x³ + ax + b) has the constants of that modulus computed once.
pub(crate) fn distinct_of(ns: &[UBig]) -> (Vec<UBig>, Vec<usize>) {
    let mut seen: HashMap<&UBig, usize> = HashMap::new();
    let mut values: Vec<UBig> = Vec::new();
    let mut of = Vec::with_capacity(ns.len());
    for n in ns {
        let i = *seen.entry(n).or_insert_with(|| {
            values.push(n.clone());
            values.len() - 1
        });
        of.push(i);
    }
    (values, of)
}

/// Uploads `words`, and returns their device address once it is final.
fn upload_final<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    words: Vec<T>,
) -> Result<(CudaSlice<T>, u64), Error> {
    let data = stream.clone_htod(&words).map_err(Error::Driver)?;
    let (addr, record) = data.device_ptr(stream);
    // the constants are final: make them visible to every stream
    stream.synchronize().map_err(Error::Driver)?;
    drop(record);
    Ok((data, addr))
}

impl MontgomeryRing {
    pub(crate) fn new(
        ctx: Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        modulus: UBig,
        shape: Shape,
        funcs: Arc<ModuleSet>,
        sms: u32,
    ) -> Result<MontgomeryRing, Error> {
        let n = shape.limbs();
        let r2 = (UBig::ONE << (64 * n)) % &modulus;
        let mut consts = vec![0u32; 3 * n + 1];
        // (the calls write the limbs: keep them out of debug_assert!)
        let fits = limbs::to_limbs(&r2, &mut consts[..n]);
        consts[n] = 1;
        let fits_modulus = limbs::to_limbs(&modulus, &mut consts[2 * n..3 * n]);
        debug_assert!(fits && fits_modulus);
        consts[3 * n] = neg_inverse_mod_2_32(modulus.as_words()[0] as u32);

        let (data, addr) = upload_final(stream, consts)?;
        Ok(MontgomeryRing {
            ctx,
            shape,
            moduli: vec![modulus],
            single: Some(SingleConsts { data, addr }),
            per: None,
            nmul: None,
            funcs,
            sms,
            capacity: OnceLock::new(),
        })
    }

    /// The ring of `moduli`, which the caller has checked to be odd and to
    /// fit `shape`.
    pub(crate) fn new_per_modulus(
        ctx: Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        moduli: Vec<UBig>,
        shape: Shape,
        funcs: Arc<ModuleSet>,
        sms: u32,
    ) -> Result<MontgomeryRing, Error> {
        let n = shape.limbs();
        let count = moduli.len();
        let capacity = sys::capacity(
            funcs.get(Op::Mul).expect("the product kernel"),
            &funcs,
            shape,
            sms,
        )?;
        // the arrays hold the constants of `capacity` instances: a longer
        // batch is refused here, so that the caller splits it in waves (the
        // operations would refuse it later, when the ring is already built)
        if count > capacity {
            return Err(Error::BatchTooLarge {
                len: count,
                max: capacity,
            });
        }
        // the constants of the distinct moduli, once each
        let (values, of) = distinct_of(&moduli);
        let r2: Vec<UBig> = values.iter().map(|m| (UBig::ONE << (64 * n)) % m).collect();
        let mut words = vec![0u32; 2 * capacity * n];
        let mut np0 = vec![0u32; capacity];
        // (the calls write the limbs: keep them out of debug_assert!)
        let mut fits = true;
        for (i, word) in np0.iter_mut().enumerate() {
            let j = of[i % count];
            let at = i * n;
            fits &= limbs::to_limbs(&values[j], &mut words[at..at + n]);
            let at = (capacity + i) * n;
            fits &= limbs::to_limbs(&r2[j], &mut words[at..at + n]);
            *word = neg_inverse_mod_2_32(values[j].as_words()[0] as u32);
        }
        debug_assert!(fits);

        let (data, data_addr) = upload_final(stream, words)?;
        let (np0, np0_addr) = upload_final(stream, np0)?;
        // the number of words all the N take
        let skip = (capacity * n) as u64;
        let known = OnceLock::new();
        let _ = known.set(capacity);
        Ok(MontgomeryRing {
            ctx,
            shape,
            moduli,
            single: None,
            per: Some(PerConsts {
                addr_n: data_addr,
                addr_r2: data_addr + 4 * skip,
                addr_np0: np0_addr,
                data,
                np0,
                instances: capacity,
            }),
            nmul: None,
            funcs,
            sms,
            capacity: known,
        })
    }

    /// The moduli: one, shared by every instance, or (with a ring made by
    /// [`Device::ring_per_modulus`](crate::Device::ring_per_modulus)) those
    /// of the instances, instance i taking `moduli()[i % moduli().len()]`.
    pub fn moduli(&self) -> &[UBig] {
        &self.moduli
    }

    /// The modulus of instance `i`.
    pub fn modulus_of(&self, instance: usize) -> &UBig {
        &self.moduli[instance % self.moduli.len()]
    }

    /// The modulus, when the ring has only one.
    ///
    /// # Panics
    ///
    /// If the ring was made with several moduli: see [`MontgomeryRing::moduli`]
    /// and [`MontgomeryRing::modulus_of`].
    pub fn modulus(&self) -> &UBig {
        self.single.as_ref().expect("the ring has several moduli");
        &self.moduli[0]
    }

    /// The shape of the ring: threads and limbs per thread.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// The largest modulus this shape holds, in bits.
    pub fn max_bits(&self) -> usize {
        self.shape.max_bits()
    }

    /// Registers per thread of the product kernel of this shape (at most
    /// 255; more would spill).
    pub fn kernel_registers(&self) -> Result<i32, Error> {
        self.funcs
            .get(Op::Mul)
            .expect("the product kernel")
            .num_regs()
            .map_err(Error::Driver)
    }

    /// Registers per thread of the ladder kernels of this shape, as
    /// (Montgomery, Weierstrass).
    pub fn ladder_kernel_registers(&self) -> Result<(i32, i32), Error> {
        let m = self
            .funcs
            .get(Op::MLadder)?
            .num_regs()
            .map_err(Error::Driver)?;
        let w = self
            .funcs
            .get(Op::WLadder)?
            .num_regs()
            .map_err(Error::Driver)?;
        Ok((m, w))
    }

    /// How many instances can be resident on the GPU at once, for the
    /// kernels of this shape: multiprocessors × resident blocks per
    /// multiprocessor × instances per block.
    ///
    /// Up to this many instances are computed simultaneously; a batch no
    /// longer than this gains nothing from being shorter, and a longer one
    /// runs in as many waves.  A ring with several moduli cannot take a
    /// longer batch: it holds the moduli of this many instances.
    pub fn capacity(&self) -> usize {
        *self.capacity.get_or_init(|| {
            sys::capacity(
                self.funcs.get(Op::Mul).expect("the product kernel"),
                &self.funcs,
                self.shape,
                self.sms,
            )
            .unwrap_or(self.sms as usize * self.shape.instances_per_block())
        })
    }

    /// Limbs in a number of this shape.
    pub(crate) fn limbs(&self) -> usize {
        self.shape.limbs()
    }

    /// Whether a batch of `len` instances fits the ring.
    pub(crate) fn fit(&self, len: usize) -> Result<(), Error> {
        match &self.per {
            Some(p) if len > p.instances => Err(Error::BatchTooLarge {
                len,
                max: p.instances,
            }),
            _ => Ok(()),
        }
    }

    /// The kernels of the shape, for tests that launch frames of their own.
    #[cfg(test)]
    pub(crate) fn funcs(&self) -> &ModuleSet {
        &self.funcs
    }

    /// The CUDA context of the ring.
    #[cfg(test)]
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
}

impl fmt::Debug for MontgomeryRing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MontgomeryRing")
            .field("moduli", &self.moduli.len())
            .field(
                "largest_modulus_bits",
                &self.moduli.iter().map(|m| m.bit_len()).max(),
            )
            .field("shape", &self.shape)
            .field("capacity", &self.capacity())
            .finish()
    }
}
