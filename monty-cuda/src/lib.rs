//! Batch Montgomery arithmetic on NVIDIA GPUs, with a [dashu-int] API.
//!
//! [dashu-int]: https://docs.rs/dashu-int
//!
//! # The model
//!
//! - A [`Device`] is one GPU.  [`Device::ring`] makes a [`MontgomeryRing`]
//!   for an odd modulus, and [`Device::ring_per_modulus`] one for several:
//!   instance i then computes with its own, `moduli[i % moduli.len()]`, all
//!   in one shape.
//! - A [`MontgomeryBuf`] is a batch of residues mod N, in Montgomery form,
//!   living on the GPU.  It is made with [`MontgomeryRing::from_ubig`] and
//!   brought back with [`MontgomeryRing::to_ubig`].
//! - Every operation acts on a whole batch at once and is one kernel launch:
//!   [`MontgomeryRing::mul`], [`MontgomeryRing::sqr`], [`MontgomeryRing::add`],
//!   [`MontgomeryRing::sub`], [`MontgomeryRing::neg`], [`MontgomeryRing::dbl`],
//!   [`MontgomeryRing::mul_small`], [`MontgomeryRing::reduce`],
//!   [`MontgomeryRing::select`], [`MontgomeryRing::is_zero`].  Each allocates
//!   its result; the `_to` forms write into a buffer of the caller.
//! - Calls return as soon as the kernel is queued, in stream order.  A copy
//!   back to the host ([`MontgomeryRing::to_ubig`], [`MontgomeryRing::is_zero`])
//!   waits for its data; anything else is waited for by
//!   [`CudaStream::synchronize`].
//! - The shape of a ring says how many threads hold one number together
//!   ([`Shape`]).  A modulus needs no particular bit width: the shape is
//!   chosen for it, and the kernels carry any modulus that fits.
//! - Nothing is computed below N unless asked: the results stay below 2N, 3N
//!   or 4N according to their [`Level`], and the operations that need less
//!   reduce their operands themselves.  `to_ubig` and `is_zero` see values
//!   mod N.
//!
//! There are no scalar operations: a batch of one is a batch.  The GPU is
//! worth its while from a few hundred instances on, depending on the size of
//! the numbers; [`MontgomeryRing::capacity`] says how many it computes at
//! once.  [`MontgomeryRing::pow`] is the exception: its batch takes the
//! time of one chain of products, so a few dozen instances do.
//!
//! [`MontgomeryRing::ladder`] is the fused kernel of ECM and ECPP: a
//! scalar multiplication on a Montgomery or a Weierstrass curve, the whole
//! bit loop in one launch, on a batch of curves ([`LadderInput`],
//! [`Scalar`]).
//!
//! A ring can also be of the transform family ([`shape::Family::Nmul`],
//! made with a shape from [`shape::suggest_nmul`]): its products go through
//! number-theoretic transforms instead of the schoolbook kernels.  The
//! operations are the same, the ladders included; which family is faster is
//! a matter of the size of the numbers and of the batch.
//! A modulus there has to be coprime to B^D - 1 for the shape's digit size
//! (B = 2^b, D the transform length): 3, 5, 17 and 257 divide it, so one odd
//! number in two is out and no large prime is.  [`Shape::nmul_coprime`] says,
//! [`Error::TransformNotCoprime`] is what a ring refuses.
//!
//! [`MontgomeryRing::pow`] is a kernel as well: a^e mod N for every
//! instance, each with an exponent of its own, the square-and-multiply loop
//! in one launch, four bits of the exponent a round.  A ring made for it
//! takes the shape [`shape::suggest_pow`] picks.
//!
//! Inverses and gcds are not done on the GPU:
//! [`MontgomeryRing::inv`] and [`MontgomeryRing::gcd`] compute on the host
//! behind the same batch interface, each instance with its own modulus, and
//! [`host`] has the primitives themselves (and the power, as
//! [`host::pow_mod`]), with [`host::recover`] and
//! [`host::recover_per_modulus`] to end a batch of ladders.
//!
//! # Build
//!
//! `build.rs` needs nvcc (the CUDA toolkit).  It compiles the kernels for
//! the GPUs `nvidia-smi` reports, or for `DASHU_MONTY_CUDA_ARCH`
//! (`89`, `80;89`); `DASHU_MONTY_CUDA_PROFILE=min` builds a short variant
//! list for development.  The ladder kernels are built only for the shapes
//! of at most `DASHU_MONTY_CUDA_LADDER_MAX_L` limbs per thread (16 by
//! default): they take most of the build, and [`shape::has_ladders`] says
//! which shapes have them.  `DASHU_MONTY_CUDA_POW_W` sets the window of the
//! power kernels ([`shape::pow_window`]).  At run time the CUDA driver has
//! to be at least
//! of the toolkit's major release ([`Device::new`] checks).
//!
//! # Example
//!
//! Squares and sums a batch mod a prime:
//!
//! ```no_run
//! use dashu_monty_cuda::{CudaStream, Device, UBig};
//!
//! # fn main() -> Result<(), dashu_monty_cuda::Error> {
//! let dev = Device::new(0)?;
//! let stream = dev.default_stream(); // Arc<CudaStream>
//! let n = UBig::from(0x1u8) << 1000;
//! let ring = dev.ring(n.clone(), None)?;
//!
//! let xs: Vec<UBig> = (1..=500u32).map(UBig::from).collect();
//! let xs = ring.from_ubig(&stream, &xs)?;
//! let ys = ring.add(&stream, &ring.mul(&stream, &xs, &xs)?, &xs)?;
//! let out = ring.to_ubig(&stream, &ys)?;
//! assert_eq!(out[7], UBig::from(8u32) * UBig::from(8u8) + UBig::from(8u8));
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

pub use dashu_int::UBig;

mod buf;
mod device;
mod error;
pub mod host;
mod limbs;
mod nmul;
mod ring;
pub mod shape;
mod sys;

#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tests_gpu;
#[cfg(test)]
mod tests_ladder;
#[cfg(test)]
mod tests_nmul;
#[cfg(test)]
mod tests_pow;

pub use buf::{Level, MontgomeryBuf};
pub use cudarc::driver::{CudaStream, DriverError};
pub use device::Device;
pub use error::Error;
pub use ring::{LadderInput, MontgomeryRing, Scalar};
pub use shape::{Family, Shape};
