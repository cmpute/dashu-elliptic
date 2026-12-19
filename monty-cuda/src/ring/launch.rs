//! The kernel launches behind the operations: buffers, frames, guards.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};

use super::MontgomeryRing;
use crate::buf::{Level, MontgomeryBuf};
use crate::error::Error;
use crate::sys::{Frame, Op};

impl MontgomeryRing {
    // ---- checks -----------------------------------------------------------

    pub(crate) fn check(&self, x: &MontgomeryBuf<'_>) -> Result<(), Error> {
        if !std::ptr::eq(x.ring, self) {
            Err(Error::RingMismatch)
        } else if x.len == 0 {
            Err(Error::EmptyBatch)
        } else {
            Ok(())
        }
    }

    pub(crate) fn same_len(
        &self,
        a: &MontgomeryBuf<'_>,
        b: &MontgomeryBuf<'_>,
    ) -> Result<(), Error> {
        if a.len == b.len {
            Ok(())
        } else {
            Err(Error::LengthMismatch { a: a.len, b: b.len })
        }
    }

    pub(crate) fn check_pair(
        &self,
        a: &MontgomeryBuf<'_>,
        b: &MontgomeryBuf<'_>,
    ) -> Result<(), Error> {
        self.check(a)?;
        self.check(b)?;
        self.same_len(a, b)
    }

    // ---- buffers and launches ---------------------------------------------

    /// A buffer of `len` instances holding `data`, which the ring pads.
    pub(crate) fn buf(&self, data: CudaSlice<u32>, len: usize, level: Level) -> MontgomeryBuf<'_> {
        MontgomeryBuf {
            ring: self,
            data,
            len,
            level,
        }
    }

    /// A zeroed output buffer for a batch of `len` instances.
    pub(crate) fn alloc(&self, s: &Arc<CudaStream>, len: usize) -> Result<CudaSlice<u32>, Error> {
        self.fit(len)?;
        s.alloc_zeros::<u32>(self.shape.pad(len) * self.limbs())
            .map_err(Error::Driver)
    }

    /// The frame of a batch of `count` instances of this ring: its shape,
    /// and where the kernels find the modulus of an instance.
    pub(crate) fn frame(&self, count: usize) -> Frame {
        let n = self.limbs() as u64;
        // the modulus: one for all, or the array of the instances'
        let (n, np0, n_shared) = match (&self.single, &self.per) {
            (Some(c), None) => (c.addr + 8 * n, c.addr + 12 * n, 1),
            (None, Some(p)) => (p.addr_n, p.addr_np0, 0),
            _ => unreachable!("a ring has one set of constants"),
        };
        Frame {
            n,
            np0,
            limbs: self.limbs() as u32,
            count: count as u32,
            a: 0,
            b: 0,
            flags: 0,
            r: 0,
            d: 0,
            n_shared,
            bcast: 0,
        }
    }

    /// The frame of a batch of `count` instances with, as `b`, the R^2 mod N
    /// that brings a number into Montgomery form: the ring's one number for
    /// all instances, or the array of the instances' (a ring with several
    /// moduli).
    pub(crate) fn frame_r2(&self, count: usize) -> Frame {
        let mut frame = self.frame(count);
        match (&self.single, &self.per) {
            (Some(c), None) => {
                frame.b = c.addr;
                frame.bcast = 1;
            }
            (None, Some(p)) => frame.b = p.addr_r2,
            _ => unreachable!("a ring has one set of constants"),
        }
        frame
    }

    /// Launches an operation for the `padded` instances of a batch.
    pub(crate) fn launch(
        &self,
        s: &CudaStream,
        op: Op,
        frame: &Frame,
        padded: usize,
    ) -> Result<(), Error> {
        let blocks = (padded / self.shape.instances_per_block()) as u32;
        crate::sys::launch(
            &self.ctx,
            s,
            self.funcs.get(op)?,
            frame,
            None,
            self.shape.tpi,
            blocks,
        )
    }

    /// The same, for a kernel that takes a parameter block after the frame:
    /// `block` is it, a [`Ladder`] or a [`Pow`](crate::sys::Pow) of the
    /// batch.
    pub(crate) fn launch_with<P: Copy>(
        &self,
        s: &CudaStream,
        op: Op,
        frame: &Frame,
        block: Option<&P>,
        padded: usize,
    ) -> Result<(), Error> {
        let blocks = (padded / self.shape.instances_per_block()) as u32;
        crate::sys::launch(
            &self.ctx,
            s,
            self.funcs.get(op)?,
            frame,
            block.map(|b| (b as *const P).cast()),
            self.shape.tpi,
            blocks,
        )
    }
}

/// The kernels, one launch each.  The `keep` values record on the stream
/// what each buffer was used for; they are dropped after the launch.
impl MontgomeryRing {
    /// `out` = a · b / R.
    pub(crate) fn mul_kernel(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<u32>,
        a: &MontgomeryBuf<'_>,
        b: &MontgomeryBuf<'_>,
    ) -> Result<(), Error> {
        let (pa, keep_a) = a.data.device_ptr(s);
        let (pb, keep_b) = b.data.device_ptr(s);
        let (pr, keep_r) = out.device_ptr_mut(s);
        let mut frame = self.frame(a.len);
        frame.a = pa;
        frame.b = pb;
        frame.r = pr;
        self.launch(s, Op::Mul, &frame, a.padded())?;
        drop((keep_a, keep_b, keep_r));
        Ok(())
    }

    /// `out` = a · R^2 / R: a into Montgomery form, by the R^2 mod N of
    /// the ring's modulus (shared by all the instances) or of each
    /// instance's modulus.
    pub(crate) fn mul_r2_kernel(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<u32>,
        a: &MontgomeryBuf<'_>,
    ) -> Result<(), Error> {
        let (pa, keep_a) = a.data.device_ptr(s);
        let (pr, keep_r) = out.device_ptr_mut(s);
        let mut frame = self.frame_r2(a.len());
        frame.a = pa;
        frame.r = pr;
        self.launch(s, Op::Mul, &frame, a.padded())?;
        drop((keep_a, keep_r));
        Ok(())
    }

    /// `out` = a · d / 2^32.
    pub(crate) fn mul_small_kernel(
        &self,
        s: &Arc<CudaStream>,
        out: &mut CudaSlice<u32>,
        a: &MontgomeryBuf<'_>,
        d: u32,
    ) -> Result<(), Error> {
        let (pa, keep_a) = a.data.device_ptr(s);
        let (pr, keep_r) = out.device_ptr_mut(s);
        let mut frame = self.frame(a.len);
        frame.a = pa;
        frame.r = pr;
        frame.d = d;
        self.launch(s, Op::MulSmall, &frame, a.padded())?;
        drop((keep_a, keep_r));
        Ok(())
    }

    /// `out` = the operation `code` of the lin kernel, on a and on b if
    /// given; `flags` is the device address of the select bits, or 0.
    pub(crate) fn lin_kernel(
        &self,
        s: &Arc<CudaStream>,
        code: u32,
        out: &mut CudaSlice<u32>,
        a: &MontgomeryBuf<'_>,
        b: Option<&MontgomeryBuf<'_>>,
        flags: u64,
    ) -> Result<(), Error> {
        let (pa, keep_a) = a.data.device_ptr(s);
        let (pb, keep_b) = match b {
            Some(x) => {
                let (p, k) = x.data.device_ptr(s);
                (p, Some(k))
            }
            None => (0, None),
        };
        let (pr, keep_r) = out.device_ptr_mut(s);
        let mut frame = self.frame(a.len);
        frame.a = pa;
        frame.b = pb;
        frame.r = pr;
        frame.d = code;
        frame.flags = flags;
        self.launch(s, Op::Lin, &frame, a.padded())?;
        drop((keep_a, keep_b, keep_r));
        Ok(())
    }

    /// `out` = a mod N in the mode `mode`; with `flags`, also whether out is
    /// zero, one word per instance.
    pub(crate) fn reduce_kernel(
        &self,
        s: &Arc<CudaStream>,
        mode: u32,
        out: &mut CudaSlice<u32>,
        a: &MontgomeryBuf<'_>,
        flags: Option<&mut CudaSlice<u32>>,
    ) -> Result<(), Error> {
        let (pa, keep_a) = a.data.device_ptr(s);
        let (pr, keep_r) = out.device_ptr_mut(s);
        let (pflags, keep_f) = match flags {
            Some(f) => {
                let (p, k) = f.device_ptr_mut(s);
                (p, Some(k))
            }
            None => (0, None),
        };
        let mut frame = self.frame(a.len);
        frame.a = pa;
        frame.r = pr;
        frame.flags = pflags;
        frame.d = mode;
        self.launch(s, Op::Reduce, &frame, a.padded())?;
        drop((keep_a, keep_r, keep_f));
        Ok(())
    }
}
