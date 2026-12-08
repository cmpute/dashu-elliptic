//! [`Device`]: one GPU, its module cache and the driver version gate.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaContext, CudaStream};
use dashu_int::ops::BitTest;
use dashu_int::UBig;

use crate::error::Error;
use crate::ring::MontgomeryRing;
use crate::shape::{self, Shape};
use crate::sys::{self, ModuleSet};

/// One GPU.
///
/// Creating a device loads no kernel: the kernels of a shape are loaded when
/// the first ring of that shape is made, and stay loaded while the device or
/// one of its rings lives.
pub struct Device {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    sms: u32,
    driver: u32,
    modules: Mutex<HashMap<Shape, Arc<ModuleSet>>>,
}

impl Device {
    /// Opens the GPU of this ordinal.
    ///
    /// This fails with [`Error::DriverTooOld`], before any kernel is loaded,
    /// when the driver belongs to an older CUDA major release than the
    /// toolkit the kernels were built with: such drivers crash the process
    /// on these images instead of reporting an error.
    pub fn new(ordinal: usize) -> Result<Device, Error> {
        let ctx = CudaContext::new(ordinal).map_err(Error::Driver)?;
        let driver = sys::driver_version()?;
        let toolkit = sys::TOOLKIT;
        if driver / 1000 < toolkit / 1000 {
            return Err(Error::DriverTooOld { driver, toolkit });
        }
        let sms = sys::sm_count(&ctx)?;
        let stream = ctx.default_stream();
        Ok(Device {
            ctx,
            stream,
            sms,
            driver,
            modules: Mutex::new(HashMap::new()),
        })
    }

    /// How many GPUs the driver sees.
    pub fn count() -> Result<usize, Error> {
        sys::driver_version()?;
        CudaContext::device_count()
            .map(|n| n as usize)
            .map_err(Error::Driver)
    }

    /// The ordinal the device was opened with.
    pub fn ordinal(&self) -> usize {
        self.ctx.ordinal()
    }

    /// The name of the GPU.
    pub fn name(&self) -> Result<String, Error> {
        self.ctx.name().map_err(Error::Driver)
    }

    /// The compute capability of the GPU, as (major, minor).
    pub fn compute_capability(&self) -> Result<(i32, i32), Error> {
        self.ctx.compute_capability().map_err(Error::Driver)
    }

    /// The number of streaming multiprocessors.
    pub fn sm_count(&self) -> u32 {
        self.sms
    }

    /// The CUDA version of the driver, as the driver reports it: 13000 for
    /// 13.0.
    pub fn driver_version(&self) -> u32 {
        self.driver
    }

    /// The CUDA version of the toolkit the kernels were built with.
    pub fn toolkit_version() -> u32 {
        sys::TOOLKIT
    }

    /// The compute capabilities the kernels carry SASS for.
    pub fn compiled_architectures() -> &'static [u32] {
        sys::ARCHES
    }

    /// The largest modulus the build can hold, in bits.
    pub fn max_bits(&self) -> usize {
        shape::max_bits()
    }

    /// The stream rings upload their constants to.  Any stream can be used
    /// for the operations; this one is handy as the default.
    pub fn default_stream(&self) -> Arc<CudaStream> {
        self.stream.clone()
    }

    /// A new stream of this device.
    pub fn new_stream(&self) -> Result<Arc<CudaStream>, Error> {
        self.ctx.new_stream().map_err(Error::Driver)
    }

    /// The shape for a modulus of `bits` bits: the caller's, or the
    /// default one; with kernels in this build, and holding the modulus.
    fn shape_for(&self, bits: usize, shape: Option<Shape>) -> Result<Shape, Error> {
        let shape = match shape {
            Some(s) => s,
            None => shape::suggest(bits).ok_or(Error::ModulusTooLarge {
                bits,
                max_bits: self.max_bits(),
            })?,
        };
        if !shape::is_compiled(shape) {
            return Err(Error::ShapeUnavailable {
                tpi: shape.tpi,
                l: shape.l,
            });
        }
        let max_bits = shape.max_bits();
        if bits > max_bits {
            return Err(Error::ModulusTooLarge { bits, max_bits });
        }
        Ok(shape)
    }

    /// A ring for `modulus`, which must be odd.
    ///
    /// With `shape` = `None` the shape comes from [`shape::suggest`]: today
    /// the candidate with the fewest threads per number, until the measured
    /// table is in.  An explicit shape must have kernels in this build and
    /// hold the modulus.
    pub fn ring(&self, modulus: UBig, shape: Option<Shape>) -> Result<MontgomeryRing, Error> {
        if !modulus.bit(0) {
            return Err(Error::EvenModulus);
        }
        let shape = self.shape_for(modulus.bit_len(), shape)?;
        let funcs = self.module(shape)?;
        MontgomeryRing::new(
            self.ctx.clone(),
            &self.stream,
            modulus,
            shape,
            funcs,
            self.sms,
        )
    }

    /// A ring whose instances have a modulus each: instance i computes with
    /// `moduli[i % moduli.len()]`, all in one shape.
    ///
    /// Every modulus must be odd and fit the shape; the shape is the one
    /// [`Device::ring`] takes for the largest of them when `shape` is
    /// `None`.  For the ladders give a shape that has them, as
    /// [`shape::suggest_ladder`](crate::shape::suggest_ladder) does.
    ///
    /// A smaller modulus is padded with zero limbs and costs as much as the
    /// largest, so batch moduli of about the same size.  The device holds
    /// the constants of [`MontgomeryRing::capacity`] instances: a longer
    /// batch is [`Error::BatchTooLarge`].  One modulus makes the ring
    /// [`Device::ring`] makes.
    pub fn ring_per_modulus(
        &self,
        moduli: &[UBig],
        shape: Option<Shape>,
    ) -> Result<MontgomeryRing, Error> {
        if moduli.is_empty() {
            return Err(Error::EmptyBatch);
        }
        if moduli.iter().any(|m| !m.bit(0)) {
            return Err(Error::EvenModulus);
        }
        let largest = moduli.iter().map(|m| m.bit_len()).max().expect("not empty");
        let shape = self.shape_for(largest, shape)?;
        if moduli.len() == 1 {
            return self.ring(moduli[0].clone(), Some(shape));
        }
        let funcs = self.module(shape)?;
        MontgomeryRing::new_per_modulus(
            self.ctx.clone(),
            &self.stream,
            moduli.to_vec(),
            shape,
            funcs,
            self.sms,
        )
    }

    /// Every shape this build has kernels for.
    pub fn shapes(&self) -> Vec<Shape> {
        shape::compiled()
    }

    pub(crate) fn module(&self, shape: Shape) -> Result<Arc<ModuleSet>, Error> {
        let mut modules = self.modules.lock().unwrap_or_else(|e| e.into_inner());
        match modules.get(&shape) {
            Some(m) => Ok(Arc::clone(m)),
            None => {
                let m = Arc::new(ModuleSet::load(&self.ctx, shape)?);
                modules.insert(shape, Arc::clone(&m));
                Ok(m)
            }
        }
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("ordinal", &self.ordinal())
            .field("driver", &self.driver)
            .field("sm_count", &self.sms)
            .finish()
    }
}
