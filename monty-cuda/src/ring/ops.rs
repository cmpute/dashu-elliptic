//! The batch operations of a ring.

use std::cmp::Ordering;
use std::ops::Deref;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};

use dashu_int::UBig;

use super::{
    MontgomeryRing, LIN_ADD, LIN_DBL, LIN_NEG, LIN_SELECT, LIN_SUB, REDUCE_FROM_MONTY, REDUCE_PLAIN,
};
use crate::buf::{Level, MontgomeryBuf};
use crate::error::Error;
use crate::limbs;

/// A buffer used at level [`Level::Lazy2`]: itself if it is, else its
/// reduction.
enum Lazy2<'x, 'r> {
    Same(&'x MontgomeryBuf<'r>),
    Done(MontgomeryBuf<'r>),
}

impl<'x, 'r> Deref for Lazy2<'x, 'r> {
    type Target = MontgomeryBuf<'r>;

    fn deref(&self) -> &MontgomeryBuf<'r> {
        match self {
            Lazy2::Same(b) => b,
            Lazy2::Done(b) => b,
        }
    }
}

impl MontgomeryRing {
    fn lazy2<'x, 'r>(
        &'r self,
        s: &Arc<CudaStream>,
        x: &'x MontgomeryBuf<'r>,
    ) -> Result<Lazy2<'x, 'r>, Error> {
        if x.level == Level::Lazy2 {
            Ok(Lazy2::Same(x))
        } else {
            Ok(Lazy2::Done(self.reduce(s, x)?))
        }
    }

    /// Uploads values that are in Montgomery form already, at `level`.
    /// The padding instances are zero.
    pub(crate) fn upload_monty<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        xs: &[UBig],
        level: Level,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        if xs.is_empty() {
            return Err(Error::EmptyBatch);
        }
        self.fit(xs.len())?;
        let n = self.limbs();
        let mut words = vec![0u32; self.shape().pad(xs.len()) * n];
        for (i, x) in xs.iter().enumerate() {
            if !limbs::to_limbs(x, &mut words[i * n..(i + 1) * n]) {
                return Err(Error::ValueNotReduced { index: i });
            }
        }
        let data = s.clone_htod(&words).map_err(Error::Driver)?;
        Ok(self.buf(data, xs.len(), level))
    }

    /// Multiplies by R^2 mod N, into Montgomery form.
    fn mul_r2(
        &self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'_>,
    ) -> Result<MontgomeryBuf<'_>, Error> {
        self.check(a)?;
        let mut out = self.alloc(s, a.len())?;
        self.mul_r2_kernel(s, &mut out, a)?;
        Ok(self.buf(out, a.len(), Level::Lazy2))
    }

    /// The values `xs` in Montgomery form, each below its instance's
    /// modulus.
    pub fn from_ubig<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        xs: &[UBig],
    ) -> Result<MontgomeryBuf<'r>, Error> {
        if xs.is_empty() {
            return Err(Error::EmptyBatch);
        }
        for (i, x) in xs.iter().enumerate() {
            if x.cmp(self.modulus_of(i)) != Ordering::Less {
                return Err(Error::ValueNotReduced { index: i });
            }
        }
        let plain = self.upload_monty(s, xs, Level::Lazy2)?;
        self.mul_r2(s, &plain)
    }

    /// The values of the buffer out of Montgomery form, reduced to
    /// [0, N).
    pub fn to_ubig(&self, s: &Arc<CudaStream>, xs: &MontgomeryBuf<'_>) -> Result<Vec<UBig>, Error> {
        self.check(xs)?;
        let mut out = self.alloc(s, xs.len())?;
        self.reduce_kernel(s, REDUCE_FROM_MONTY, &mut out, xs, None)?;
        let n = self.limbs();
        let words = s
            .clone_dtoh(&out.slice(..xs.len() * n))
            .map_err(Error::Driver)?;
        Ok(words.chunks_exact(n).map(limbs::from_limbs).collect())
    }

    /// `len` zeros.
    pub fn zeros<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        len: usize,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        if len == 0 {
            return Err(Error::EmptyBatch);
        }
        let data = self.alloc(s, len)?;
        Ok(self.buf(data, len, Level::Lazy2))
    }

    /// A copy of the buffer, at its level.
    pub fn copy<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        self.check(a)?;
        let mut out = self.alloc(s, a.len())?;
        s.memcpy_dtod(&a.data, &mut out).map_err(Error::Driver)?;
        Ok(self.buf(out, a.len(), a.level))
    }
}

/// The arithmetic.  Every operation is one launch over the batch; the
/// `_to` forms write into a buffer of the caller instead of allocating one
/// (and reset its level).
impl MontgomeryRing {
    /// The Montgomery product a · b mod N, at level [`Level::Lazy2`].  Both
    /// operands may be at any level.
    pub fn mul<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.mul_to(s, &mut r, a, b)?;
        Ok(r)
    }

    /// [`MontgomeryRing::mul`] into `r`.
    pub fn mul_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
    ) -> Result<(), Error> {
        self.check_pair(a, b)?;
        self.check(r)?;
        self.same_len(a, r)?;
        self.mul_kernel(s, &mut r.data, a, b)?;
        r.level = Level::Lazy2;
        Ok(())
    }

    /// The Montgomery square a² mod N, at level [`Level::Lazy2`].
    pub fn sqr<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        self.mul(s, a, a)
    }

    /// [`MontgomeryRing::sqr`] into `r`.
    pub fn sqr_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<(), Error> {
        self.mul_to(s, r, a, a)
    }

    /// a + b mod N, at level [`Level::Wide4`].  Operands at a wider level
    /// are reduced first.
    pub fn add<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.add_to(s, &mut r, a, b)?;
        Ok(r)
    }

    /// [`MontgomeryRing::add`] into `r`.
    pub fn add_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
    ) -> Result<(), Error> {
        self.check_pair(a, b)?;
        self.check(r)?;
        self.same_len(a, r)?;
        let (a, b) = (self.lazy2(s, a)?, self.lazy2(s, b)?);
        self.lin_kernel(s, LIN_ADD, &mut r.data, &a, Some(&b), 0)?;
        r.level = Level::Wide4;
        Ok(())
    }

    /// a - b mod N, at level [`Level::Lazy2`].  Operands at a wider level
    /// are reduced first.
    pub fn sub<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.sub_to(s, &mut r, a, b)?;
        Ok(r)
    }

    /// [`MontgomeryRing::sub`] into `r`.
    pub fn sub_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
    ) -> Result<(), Error> {
        self.check_pair(a, b)?;
        self.check(r)?;
        self.same_len(a, r)?;
        let (a, b) = (self.lazy2(s, a)?, self.lazy2(s, b)?);
        self.lin_kernel(s, LIN_SUB, &mut r.data, &a, Some(&b), 0)?;
        r.level = Level::Lazy2;
        Ok(())
    }

    /// 2a mod N, at level [`Level::Wide4`].  A wider operand is reduced
    /// first.
    pub fn dbl<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.dbl_to(s, &mut r, a)?;
        Ok(r)
    }

    /// [`MontgomeryRing::dbl`] into `r`.
    pub fn dbl_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<(), Error> {
        self.check(a)?;
        self.check(r)?;
        self.same_len(a, r)?;
        let a = self.lazy2(s, a)?;
        self.lin_kernel(s, LIN_DBL, &mut r.data, &a, None, 0)?;
        r.level = Level::Wide4;
        Ok(())
    }

    /// -a mod N, at level [`Level::Lazy2`].  A wider operand is reduced
    /// first.
    pub fn neg<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.neg_to(s, &mut r, a)?;
        Ok(r)
    }

    /// [`MontgomeryRing::neg`] into `r`.
    pub fn neg_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<(), Error> {
        self.check(a)?;
        self.check(r)?;
        self.same_len(a, r)?;
        let a = self.lazy2(s, a)?;
        self.lin_kernel(s, LIN_NEG, &mut r.data, &a, None, 0)?;
        r.level = Level::Lazy2;
        Ok(())
    }

    /// a · d mod N for a 32-bit d, at level [`Level::Lazy3`].  A wider
    /// operand is reduced first.
    pub fn mul_small<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
        d: u32,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.mul_small_to(s, &mut r, a, d)?;
        Ok(r)
    }

    /// [`MontgomeryRing::mul_small`] into `r`.
    pub fn mul_small_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
        d: u32,
    ) -> Result<(), Error> {
        self.check(a)?;
        self.check(r)?;
        self.same_len(a, r)?;
        let a = self.lazy2(s, a)?;
        self.mul_small_kernel(s, &mut r.data, &a, d)?;
        r.level = Level::Lazy3;
        Ok(())
    }

    /// a mod N in [0, N): the values are below N, at level [`Level::Lazy2`].
    /// Operands at any level.
    pub fn reduce<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.reduce_to(s, &mut r, a)?;
        Ok(r)
    }

    /// [`MontgomeryRing::reduce`] into `r`.
    pub fn reduce_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<(), Error> {
        self.check(a)?;
        self.check(r)?;
        self.same_len(a, r)?;
        self.reduce_kernel(s, REDUCE_PLAIN, &mut r.data, a, None)?;
        r.level = Level::Lazy2;
        Ok(())
    }
}

/// Choices and tests.
impl MontgomeryRing {
    /// For each instance, the value of a where its flag is 1, else the value
    /// of b; at the wider of the levels of a and b.
    /// `flags` holds one 0/1 word per instance (at least `a.len()`); any
    /// other bit in a word counts as 1.
    pub fn select<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
        flags: &CudaSlice<u32>,
    ) -> Result<MontgomeryBuf<'r>, Error> {
        let mut r = self.zeros(s, a.len())?;
        self.select_to(s, &mut r, a, b, flags)?;
        Ok(r)
    }

    /// [`MontgomeryRing::select`] into `r`.
    pub fn select_to<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        r: &mut MontgomeryBuf<'r>,
        a: &MontgomeryBuf<'r>,
        b: &MontgomeryBuf<'r>,
        flags: &CudaSlice<u32>,
    ) -> Result<(), Error> {
        self.check_pair(a, b)?;
        self.check(r)?;
        self.same_len(a, r)?;
        if flags.len() < a.len() {
            return Err(Error::LengthMismatch {
                a: a.len(),
                b: flags.len(),
            });
        }
        let (pflags, keep_f) = flags.device_ptr(s);
        self.lin_kernel(s, LIN_SELECT, &mut r.data, a, Some(b), pflags)?;
        drop(keep_f);
        r.level = a.level.max(b.level);
        Ok(())
    }

    /// Whether each value is 0 mod N.  Operands at any level.
    pub fn is_zero(&self, s: &Arc<CudaStream>, a: &MontgomeryBuf<'_>) -> Result<Vec<bool>, Error> {
        self.check(a)?;
        let mut out = self.alloc(s, a.len())?;
        let mut flags = s.alloc_zeros::<u32>(a.padded()).map_err(Error::Driver)?;
        self.reduce_kernel(s, REDUCE_PLAIN, &mut out, a, Some(&mut flags))?;
        let words = s
            .clone_dtoh(&flags.slice(..a.len()))
            .map_err(Error::Driver)?;
        Ok(words.into_iter().map(|f| f != 0).collect())
    }
}

/// Powers, inverses and gcds: on the host, with dashu.  The values come
/// down, are taken mod N, and go up again.
impl MontgomeryRing {
    /// a^exp mod N for every instance, each with its own exponent (of any
    /// size); in Montgomery form at level [`Level::Lazy2`].  Operands at
    /// any level.
    pub fn pow<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
        exp: &[UBig],
    ) -> Result<MontgomeryBuf<'r>, Error> {
        self.check(a)?;
        if exp.len() != a.len() {
            return Err(Error::LengthMismatch {
                a: a.len(),
                b: exp.len(),
            });
        }
        let ys: Vec<UBig> = self
            .to_ubig(s, a)?
            .iter()
            .zip(exp)
            .enumerate()
            .map(|(i, (x, e))| crate::host::pow_mod(x, e, self.modulus_of(i)))
            .collect();
        self.from_ubig(s, &ys)
    }

    /// The inverse of every value mod N, in Montgomery form at level
    /// [`Level::Lazy2`]; and, per instance, whether there was none because
    /// the value and N have a common factor (the buffer holds 0 there: take
    /// [`MontgomeryRing::gcd`] of the operand to see the factor).
    /// Operands at any level.
    pub fn inv<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<(MontgomeryBuf<'r>, Vec<bool>), Error> {
        self.check(a)?;
        let mut ys = Vec::with_capacity(a.len());
        let mut failed = Vec::with_capacity(a.len());
        for (i, x) in self.to_ubig(s, a)?.into_iter().enumerate() {
            match crate::host::invert_mod(&x, self.modulus_of(i)) {
                Some(y) => {
                    ys.push(y);
                    failed.push(false);
                }
                None => {
                    ys.push(UBig::from(0u8));
                    failed.push(true);
                }
            }
        }
        Ok((self.from_ubig(s, &ys)?, failed))
    }

    /// gcd(value, N) for every instance: 1 when the value is invertible
    /// mod N, a proper factor when the instance found one.  Operands at any
    /// level.
    pub fn gcd<'r>(
        &'r self,
        s: &Arc<CudaStream>,
        a: &MontgomeryBuf<'r>,
    ) -> Result<Vec<UBig>, Error> {
        self.check(a)?;
        Ok(self
            .to_ubig(s, a)?
            .iter()
            .enumerate()
            .map(|(i, x)| crate::host::gcd(x, self.modulus_of(i)))
            .collect())
    }
}
