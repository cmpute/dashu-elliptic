//! The ladders: scalar multiplication on a Montgomery or a Weierstrass
//! curve, the whole bit loop in one kernel.

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};
use dashu_int::ops::BitTest;
use dashu_int::UBig;

use super::{MontgomeryRing, LADDER_MONTY, LADDER_SUYAMA};
use crate::buf::{Level, MontgomeryBuf};
use crate::error::Error;
use crate::limbs;
use crate::sys::{Ladder, Op};

/// What a ladder multiplies on.  Every member is a batch: one item per
/// instance, all of the same length.
#[derive(Clone, Copy, Debug)]
pub enum LadderInput<'a> {
    /// The curves of GMP-ECM's GPU stage 1, by their sigmas.
    Suyama {
        /// Instance i takes the Montgomery curve with (A + 2) / 4 =
        /// a24 = σ / 2³² mod N for σ = `sigmas[i]`, and the point
        /// P = (2 : 1).  (On y² = x³ + ax² + x that is A = σ / 2³⁰ − 2;
        /// whether P is on the curve or its quadratic twist mod a prime
        /// factor makes no difference to ECM.)  The 32-bit σ is all the
        /// kernel keeps: its small product is by σ / 2³²
        /// ([`MontgomeryRing::mul_small`]).
        sigmas: &'a [u32],
    },
    /// Any Montgomery curve, and a point on it.
    Montgomery {
        /// The x-coordinate of P = (`x0` : 1), per instance, below the
        /// modulus.
        x0: &'a [UBig],
        /// (A + 2) / 4 of the curve y² = x³ + Ax² + x, per instance, below
        /// the modulus.
        a24: &'a [UBig],
    },
    /// A short Weierstrass curve, and the x-coordinate of a point on it.
    Weierstrass {
        /// The coefficient a of y² = x³ + ax + b, per instance.
        a: &'a [UBig],
        /// The coefficient b, per instance.
        b: &'a [UBig],
        /// The x-coordinate of P, per instance: y(P) is not needed.
        x: &'a [UBig],
    },
}

impl LadderInput<'_> {
    fn len_checked(&self) -> Result<usize, Error> {
        let same = |a: usize, b: usize| -> Result<usize, Error> {
            if a == b {
                Ok(a)
            } else {
                Err(Error::LengthMismatch { a, b })
            }
        };
        Ok(match self {
            LadderInput::Suyama { sigmas } => sigmas.len(),
            LadderInput::Montgomery { x0, a24 } => same(x0.len(), a24.len())?,
            LadderInput::Weierstrass { a, b, x } => same(same(a.len(), b.len())?, x.len())?,
        })
    }
}

/// The number an instance is multiplied by.
#[derive(Clone, Copy, Debug)]
pub enum Scalar<'a> {
    /// Every instance multiplies by the same number (ECM stage 1).
    Shared(&'a UBig),
    /// Instance i multiplies by `k[i]` (ECPP).  The kernel loops over the
    /// longest, and the others wait for their own top bit.
    PerInstance(&'a [UBig]),
}

/// The bits of `k` in `bits`: k >> bits.start, cut down to the width of
/// the range.
fn window(k: &UBig, bits: &Range<u64>) -> UBig {
    let width = bits.end.saturating_sub(bits.start);
    if width == 0 {
        return UBig::from(0u8);
    }
    let mut m = k.clone();
    if bits.start > 0 {
        m = &m >> bits.start as usize;
    }
    if m.bit_len() as u64 > width {
        m = &m & &((UBig::from(1u8) << width as usize) - UBig::from(1u8));
    }
    m
}

/// What the kernels take besides the frame, per curve form.
struct Curve {
    /// The mode in `Frame.d`.
    mode: u32,
    /// Per instance: aX, aZ, bX, bZ, the limbs of each one after the other.
    state: Vec<u32>,
    d_list: Option<Vec<u32>>,
    /// Per instance, `consts` numbers one after the other.
    consts: Option<Vec<u32>>,
}

impl MontgomeryRing {
    /// Multiplies P by the scalar on every curve of `input`, and returns
    /// `[k]P` as (X, Z): the projective point (X : Z), both in Montgomery
    /// form, at level [`Level::Lazy2`].
    ///
    /// The multiplier is the window `bits` of the scalar: its bits from
    /// `bits.start` (least significant) up to `bits.end`, so `0..k.bit_len()`
    /// is k itself.  With `Scalar::PerInstance` the instances may have
    /// scalars of different lengths; a zero window gives the point at
    /// infinity, (0 : 0), for that instance.
    ///
    /// The ladders are not complete: the formulas need `x([m]P) ≠ x([m+1]P)`
    /// at every step and both points finite, which a point of an order
    /// dividing a small number violates.  A factor of the modulus found
    /// by accident shows as a point with Z sharing that factor; see
    /// [`host::recover`](crate::host::recover).
    ///
    /// For the curve forms see [`LadderInput`].
    pub fn ladder<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        input: &LadderInput<'_>,
        k: &Scalar<'_>,
        bits: Range<u64>,
    ) -> Result<(MontgomeryBuf<'r>, MontgomeryBuf<'r>), Error> {
        let count = input.len_checked()?;
        if count == 0 {
            return Err(Error::EmptyBatch);
        }
        let (shared, scalars): (bool, Vec<&UBig>) = match k {
            Scalar::Shared(k) => (true, vec![k]),
            Scalar::PerInstance(ks) => {
                if ks.len() != count {
                    return Err(Error::LengthMismatch {
                        a: count,
                        b: ks.len(),
                    });
                }
                (false, ks.iter().collect())
            }
        };
        let n = self.limbs();
        let padded = self.shape.pad(count);

        // The scalars, as the kernel reads them: the window of each one in
        // little-endian words, `s_words` of them.
        let ms: Vec<UBig> = scalars.iter().map(|k| window(k, &bits)).collect();
        let longest = ms.iter().map(|m| m.bit_len()).max().unwrap_or(0);
        // one word at least: the kernel looks at bit 0 when no step runs
        let s_words = longest.div_ceil(32).max(1);
        let mut s_host = vec![0u32; s_words * if shared { 1 } else { padded }];
        for (i, m) in ms.iter().enumerate() {
            let at = i * s_words;
            assert!(limbs::to_limbs(m, &mut s_host[at..at + s_words]));
        }

        // A shape has the ladder kernels or not: say so before any work.
        let op = match input {
            LadderInput::Suyama { .. } | LadderInput::Montgomery { .. } => Op::MLadder,
            LadderInput::Weierstrass { .. } => Op::WLadder,
        };
        self.funcs.get(op)?;

        let curve = match input {
            LadderInput::Suyama { sigmas } => self.suyama_state(sigmas, count, padded, n),
            LadderInput::Montgomery { x0, a24 } => self.monty_state(x0, a24, count, padded, n)?,
            LadderInput::Weierstrass { a, b, x } => self.weier_state(a, b, x, count, padded, n)?,
        };

        let s_dev = s.clone_htod(&s_host).map_err(Error::Driver)?;
        let state_dev = s.clone_htod(&curve.state).map_err(Error::Driver)?;
        let upload = |v: &Vec<u32>| s.clone_htod(v).map_err(Error::Driver);
        let d_dev = curve.d_list.as_ref().map(&upload).transpose()?;
        let consts_dev = curve.consts.as_ref().map(&upload).transpose()?;
        let mut rx = self.alloc(s, count)?;
        let mut rz = self.alloc(s, count)?;

        let (ps, keep_s) = s_dev.device_ptr(s);
        let (pstate, keep_state) = state_dev.device_ptr(s);
        let keep_d = d_dev.as_ref().map(|d| d.device_ptr(s));
        let keep_c = consts_dev.as_ref().map(|c| c.device_ptr(s));
        let (prx, keep_rx) = rx.device_ptr_mut(s);
        let (prz, keep_rz) = rz.device_ptr_mut(s);
        let params = Ladder {
            s_bits: ps,
            d_list: keep_d.as_ref().map_or(0, |(p, _)| *p),
            consts: keep_c.as_ref().map_or(0, |(p, _)| *p),
            state: pstate,
            rx: prx,
            rz: prz,
            s_words: s_words as u32,
            b_count: longest.saturating_sub(1) as u32,
            s_shared: u32::from(shared),
        };
        let mut frame = self.frame(count);
        frame.d = curve.mode;
        self.launch_with(s, op, &frame, Some(&params), padded)?;
        drop((keep_s, keep_state, keep_d, keep_c, keep_rx, keep_rz));
        Ok((
            self.buf(rx, count, Level::Lazy2),
            self.buf(rz, count, Level::Lazy2),
        ))
    }

    /// R mod N for every modulus of the ring, in the order of `moduli`.
    fn r_moduli(&self, n: usize) -> Vec<UBig> {
        self.moduli
            .iter()
            .map(|m| (UBig::from(1u8) << (32 * n)) % m)
            .collect()
    }

    /// The first instance whose value in one of the slices is not below its
    /// modulus.
    fn not_reduced(&self, count: usize, slices: &[&[UBig]]) -> Option<usize> {
        (0..count).find(|&i| slices.iter().any(|xs| &xs[i] >= self.modulus_of(i)))
    }

    /// Suyama's entry state: P = (2 : 1), 2P = (9 : 64 d + 8) with
    /// d = σ / 2³² mod N, all times R.
    ///
    /// The transform family has no Suyama mode in its kernel: there the
    /// step's constants are made here, a24 = d and x(P) = 2 times R, and
    /// the kernel runs in its general mode.
    fn suyama_state(&self, sigmas: &[u32], count: usize, padded: usize, n: usize) -> Curve {
        let moduli = self.moduli.len();
        let general = self.nmul.is_some();
        // per modulus: R mod N, and 2^-32 R mod N
        let r_and_dr: Vec<(UBig, UBig)> = self
            .moduli
            .iter()
            .map(|modulus| {
                let r = (UBig::from(1u8) << (32 * n)) % modulus;
                let inv32 = crate::host::invert_mod(&(UBig::from(1u8) << 32), modulus)
                    .expect("2^32 is invertible mod an odd modulus");
                let dr = &inv32 * &r % modulus;
                (r, dr)
            })
            .collect();
        let (two, nine) = (UBig::from(2u32), UBig::from(9u32));
        let (sixty_four, eight) = (UBig::from(64u32), UBig::from(8u32));
        let mut state = vec![0u32; 4 * padded * n];
        let mut d_list = vec![0u32; padded];
        let mut consts = general.then(|| vec![0u32; 2 * padded * n]);
        for i in 0..count {
            let modulus = self.modulus_of(i);
            let (r, dr) = &r_and_dr[i % moduli];
            let sigma = UBig::from(sigmas[i]);
            // d R = σ 2^-32 R mod N, then (64 d + 8) R mod N
            let d_r = dr * sigma % modulus;
            let r8 = r * &eight;
            let bz = (&d_r * &sixty_four + &r8) % modulus;
            let two_r = r * &two % modulus;
            // P = (2 : 1), and 2P = (9 : ·)
            put(&two_r, &mut state[i * 4 * n..]);
            put(r, &mut state[i * 4 * n + n..]);
            put(&(r * &nine % modulus), &mut state[i * 4 * n + 2 * n..]);
            put(&bz, &mut state[i * 4 * n + 3 * n..]);
            d_list[i] = sigmas[i];
            // the constants of the general form: a24 and x(P)
            if let Some(consts) = &mut consts {
                let at = i * 2 * n;
                put(&d_r, &mut consts[at..at + n]);
                put(&two_r, &mut consts[at + n..at + 2 * n]);
            }
        }
        Curve {
            mode: if general { LADDER_MONTY } else { LADDER_SUYAMA },
            state,
            d_list: (!general).then_some(d_list),
            consts,
        }
    }

    /// The entry state on an arbitrary Montgomery curve:
    /// P = (x0 : 1), 2P = ((x0+1)²(x0−1)² : 4 x0 ((x0−1)² + 4 a24 x0)).
    fn monty_state(
        &self,
        x0s: &[UBig],
        a24s: &[UBig],
        count: usize,
        padded: usize,
        n: usize,
    ) -> Result<Curve, Error> {
        let moduli = self.moduli.len();
        if let Some(i) = self.not_reduced(count, &[x0s, a24s]) {
            return Err(Error::ValueNotReduced { index: i });
        }
        let one = UBig::from(1u8);
        let four = UBig::from(4u32);
        let rs = self.r_moduli(n);
        let mut state = vec![0u32; 4 * padded * n];
        let mut consts = vec![0u32; 2 * padded * n];
        for i in 0..count {
            let modulus = self.modulus_of(i);
            let r = &rs[i % moduli];
            let to_monty = |v: &UBig| v * r % modulus;
            let (x0, a24) = (&x0s[i], &a24s[i]);
            let xp1 = (x0 + &one) % modulus;
            let xm1 = (x0 + modulus - &one) % modulus;
            let a = &xp1 * &xp1 % modulus;
            let b = &xm1 * &xm1 % modulus;
            let bx = to_monty(&(&a * &b % modulus));
            let four_a24_x0 = a24 * x0 % modulus * &four;
            let inner = (&b + four_a24_x0) % modulus;
            let four_x0 = x0 * &four % modulus;
            let bz = to_monty(&(inner * four_x0 % modulus));
            let ax = to_monty(x0);
            let a24m = to_monty(a24);
            let at = i * 4 * n;
            put(&ax, &mut state[at..at + n]);
            put(r, &mut state[at + n..at + 2 * n]);
            put(&bx, &mut state[at + 2 * n..at + 3 * n]);
            put(&bz, &mut state[at + 3 * n..at + 4 * n]);
            let at = i * 2 * n;
            put(&a24m, &mut consts[at..at + n]);
            put(&ax, &mut consts[at + n..at + 2 * n]);
        }
        Ok(Curve {
            mode: LADDER_MONTY,
            state,
            d_list: None,
            consts: Some(consts),
        })
    }

    /// The entry state on y² = x³ + ax + b: P = (x : 1) and, by the
    /// doubling formula of kernels/ladder_weier.cuh,
    /// 2P = ((x² − a)² − 8bx : 4(x³ + ax + b)).
    fn weier_state(
        &self,
        as_: &[UBig],
        bs: &[UBig],
        xs: &[UBig],
        count: usize,
        padded: usize,
        n: usize,
    ) -> Result<Curve, Error> {
        let moduli = self.moduli.len();
        if let Some(i) = self.not_reduced(count, &[as_, bs, xs]) {
            return Err(Error::ValueNotReduced { index: i });
        }
        let (four, eight) = (UBig::from(4u32), UBig::from(8u32));
        let rs = self.r_moduli(n);
        let mut state = vec![0u32; 4 * padded * n];
        let mut consts = vec![0u32; 3 * padded * n];
        for i in 0..count {
            let modulus = self.modulus_of(i);
            let r = &rs[i % moduli];
            let to_monty = |v: &UBig| v * r % modulus;
            let (a, b, x) = (&as_[i], &bs[i], &xs[i]);
            let x2 = x * x % modulus;
            let m = &x2 + modulus - a;
            let m2 = &m % modulus * &m % modulus;
            let eight_bx = b * x % modulus * &eight % modulus;
            let diff = &m2 + modulus - &eight_bx;
            let bx = to_monty(&(diff % modulus));
            let cubic = (x * &x2 + a * x + b) % modulus;
            let bz = to_monty(&(cubic * &four % modulus));
            let (am, bm, xm) = (to_monty(a), to_monty(b), to_monty(x));
            let at = i * 4 * n;
            put(&xm, &mut state[at..at + n]);
            put(r, &mut state[at + n..at + 2 * n]);
            put(&bx, &mut state[at + 2 * n..at + 3 * n]);
            put(&bz, &mut state[at + 3 * n..at + 4 * n]);
            let at = i * 3 * n;
            put(&am, &mut consts[at..at + n]);
            put(&bm, &mut consts[at + n..at + 2 * n]);
            put(&xm, &mut consts[at + 2 * n..at + 3 * n]);
        }
        Ok(Curve {
            mode: 0,
            state,
            d_list: None,
            consts: Some(consts),
        })
    }

    /// How many instances the ladder kernels of this shape run at once:
    /// the same count as [`MontgomeryRing::capacity`], for the ladders,
    /// which take more registers than the product.
    pub fn ladder_capacity(&self) -> Result<usize, Error> {
        let m = self.funcs.get(Op::MLadder)?;
        let w = self.funcs.get(Op::WLadder)?;
        Ok(
            crate::sys::capacity(m, &self.funcs, self.shape, self.sms)?.min(crate::sys::capacity(
                w,
                &self.funcs,
                self.shape,
                self.sms,
            )?),
        )
    }
}

/// The limbs of `x`, which is below the modulus, into the `n` words of
/// `out`.
fn put(x: &UBig, out: &mut [u32]) {
    assert!(limbs::to_limbs(x, out));
}
