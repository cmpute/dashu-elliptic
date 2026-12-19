//! Powers: the square-and-multiply loop of every instance in one kernel.

use std::sync::Arc;

use cudarc::driver::{CudaStream, DevicePtr, DevicePtrMut};
use dashu_int::ops::BitTest;
use dashu_int::UBig;

use super::MontgomeryRing;
use crate::buf::{Level, MontgomeryBuf};
use crate::error::Error;
use crate::limbs;
use crate::sys::{Op, Pow};

/// Powers: one kernel for the whole batch, as the ladders.
impl MontgomeryRing {
    /// a^exp mod N for every instance, each with its own exponent of any
    /// size; in Montgomery form at level [`Level::Lazy2`].  Operands at
    /// any level.
    ///
    /// The kernel squares and multiplies from the top bit, as many rounds as
    /// the longest exponent has bits: an instance with a shorter exponent
    /// idles above its own top bit, and an exponent of 0 gives 1.  All the
    /// instances run in step, so the batch takes the time of the longest,
    /// whatever its size up to [`capacity`](MontgomeryRing::capacity).
    ///
    /// What the batch takes is the latency of one chain of products, so a
    /// ring of the shape [`shape::suggest_pow`](crate::shape::suggest_pow)
    /// is the fastest for small batches.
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
        let longest = exp.iter().map(|e| e.bit_len()).max().expect("not empty");
        // one word at least, so that an instance has a word to its name
        let e_words = longest.div_ceil(32).max(1);
        let padded = a.padded();
        // the exponents in little-endian words, the padding instances' zero
        let mut e_host = vec![0u32; e_words * padded];
        for (i, e) in exp.iter().enumerate() {
            let at = i * e_words;
            assert!(limbs::to_limbs(e, &mut e_host[at..at + e_words]));
        }
        let e_dev = s.clone_htod(&e_host).map_err(Error::Driver)?;
        let mut r = self.alloc(s, a.len())?;

        let (pa, keep_a) = a.data.device_ptr(s);
        let (pe, keep_e) = e_dev.device_ptr(s);
        let (pr, keep_r) = r.device_ptr_mut(s);
        let pow = Pow {
            e_bits: pe,
            e_words: e_words as u32,
            b_count: longest as u32,
        };
        // the kernel makes its 1 from the R^2 mod N of frame.b
        let mut frame = self.frame_r2(a.len());
        frame.a = pa;
        frame.r = pr;
        self.launch_with(s, Op::Pow, &frame, Some(&pow), padded)?;
        drop((keep_a, keep_e, keep_r));
        Ok(self.buf(r, a.len(), Level::Lazy2))
    }
}
