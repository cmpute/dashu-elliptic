//! The transform family on the device: the tables of a transform length,
//! which the rings share, and the constants a ring makes for its moduli
//! when it is created (`kernels/nmul_kernels.cuh`).

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};

use super::{upload_final, MontgomeryRing, REDUCE_FROM_MONTY};
use crate::error::Error;
use crate::nmul;
use crate::shape::{self, Shape};
use crate::sys::{NmJob, Nmul, Op};

/// The tables of one transform length on the device, and the part of the
/// kernels' parameter block that carries them.
pub(crate) struct NmulTables {
    #[allow(dead_code)]
    data: CudaSlice<u64>,
    pub(crate) block: Nmul,
}

impl NmulTables {
    /// The tables of the transforms of length 2^`lg`.
    pub(crate) fn new(s: &Arc<CudaStream>, lg: u32) -> Result<NmulTables, Error> {
        let t = nmul::tables(lg);
        // w, wi, psi and ipsi of each prime, in a row
        let mut words = Vec::new();
        for pt in &t.primes {
            words.extend_from_slice(&pt.w);
            words.extend_from_slice(&pt.wi);
            words.extend_from_slice(&pt.psi);
            words.extend_from_slice(&pt.ipsi);
        }
        let (data, addr) = upload_final(s, words)?;
        let d = (1usize << lg) as u64;
        // the address of table `which` (w, wi, psi, ipsi) of prime `j`
        let at = |j: usize, which: usize| {
            let off = [0, d / 2, d, 2 * d][which];
            addr + 8 * (j as u64 * 3 * d + off)
        };
        let [a, b] = &t.primes;
        let block = Nmul {
            p: [a.p, b.p],
            pinv: [a.pinv, b.pinv],
            sc: [a.sc, b.sc],
            sc_sh: [a.sc_sh, b.sc_sh],
            w: [at(0, 0), at(1, 0)],
            wi: [at(0, 1), at(1, 1)],
            psi: [at(0, 2), at(1, 2)],
            ipsi: [at(0, 3), at(1, 3)],
            g: t.g,
            g_sh: t.g_sh,
            p01: t.p01,
            b: 0,
            moduli: 0,
            dig: 0,
            hats: 0,
            ntops: 0,
            nhis: 0,
            n2: 0,
            scratch: 0,
            stride: 0,
        };
        Ok(NmulTables { data, block })
    }
}

/// The constants of a ring of the transform family on the device, and its
/// kernels' parameter block, complete but for the scratch of a batch.
pub(crate) struct NmulRing {
    /// Per modulus: the digits of N and of R' mod N, the hats, 2 N.
    #[allow(dead_code)]
    data: CudaSlice<u32>,
    #[allow(dead_code)]
    ntops: CudaSlice<i32>,
    #[allow(dead_code)]
    nhis: CudaSlice<f64>,
    pub(crate) block: Nmul,
}

/// Words of scratch a transform kernel takes per instance: the product
/// four numbers and a hat; the way into and out of Montgomery form two
/// numbers; the power three numbers, a hat and the 2^W - 1 entries of its
/// table of powers, hats or digits ([`shape::pow_table_hats`]); the
/// ladders (kernels/nmul_kernels.cuh, `dmc_nm_lctx::WORDS`) twelve
/// numbers, eight temporaries and nine hats.
pub(super) fn scratch(shape: Shape, op: Op, mode: u32) -> usize {
    let d = 8 * shape.tpi as usize;
    match op {
        Op::Mul => 8 * d,
        Op::ToMonty => 2 * d,
        Op::Reduce if mode == REDUCE_FROM_MONTY => 2 * d,
        Op::Pow => {
            let numbers = if shape::pow_table_hats(shape.nmul_lg()) {
                4 * (1 << shape::pow_window(shape).unwrap_or(4)) + 3
            } else {
                22
            };
            numbers * d
        }
        Op::MLadder | Op::WLadder => 56 * d,
        _ => 0,
    }
}

impl MontgomeryRing {
    /// Makes the constants of the transform family for the ring's moduli:
    /// their digits on the host, their hats on the device.
    pub(crate) fn build_nmul(
        &mut self,
        s: &Arc<CudaStream>,
        tables: &NmulTables,
    ) -> Result<(), Error> {
        let shape = self.shape;
        let (lg, b) = (shape.nmul_lg(), shape.nmul_b());
        let d = 1usize << lg;
        let limbs = self.limbs();
        let k = self.moduli.len();
        let consts = nmul::moduli(&self.moduli, lg, b, limbs)?;

        // the numbers whose hats the kernels read, kind by kind, in the
        // order of the hats: N', N, K2, S, K, SR
        let kinds: [fn(&nmul::Modulus) -> &[i32]; nmul::HATS] = [
            |m| &m.np,
            |m| &m.n,
            |m| &m.k2,
            |m| &m.s,
            |m| &m.k,
            |m| &m.sr,
        ];
        let mut src = Vec::with_capacity(nmul::HATS * k * d);
        for f in kinds {
            for m in &consts {
                src.extend_from_slice(f(m));
            }
        }
        // what stays: per modulus the digits of N and of R' mod N, then
        // the hats, per modulus, then 2 N, per modulus
        let mut data = Vec::with_capacity((2 + 4 * nmul::HATS) * k * d + k * limbs);
        for m in &consts {
            data.extend(m.n.iter().map(|&x| x as u32));
            data.extend(m.one.iter().map(|&x| x as u32));
        }
        let hats_at = data.len();
        data.resize(hats_at + 4 * nmul::HATS * k * d, 0);
        let n2_at = data.len();
        for m in &consts {
            data.extend_from_slice(&m.n2);
        }
        let ntops: Vec<i32> = consts.iter().map(|m| m.ntop).collect();
        let nhis: Vec<f64> = consts.iter().map(|m| m.nhi).collect();

        let (data, data_addr) = upload_final(s, data)?;
        let (ntops, ntops_addr) = upload_final(s, ntops)?;
        let (nhis, nhis_addr) = upload_final(s, nhis)?;
        let src = s.clone_htod(&src).map_err(Error::Driver)?;

        let mut block = tables.block;
        block.b = b;
        block.moduli = k as u32;
        block.dig = data_addr;
        block.hats = data_addr + 4 * hats_at as u64;
        block.n2 = data_addr + 4 * n2_at as u64;
        block.ntops = ntops_addr;
        block.nhis = nhis_addr;

        // one launch per kind: the numbers are kind by kind, the hats per
        // modulus (HATS of 4 D words each)
        let (src_addr, keep_src) = src.device_ptr(s);
        let mut job = NmJob {
            a: 0,
            h: 0,
            count: k as u32,
            sa: d as u32,
            sh: (4 * nmul::HATS * d) as u32,
        };
        for kind in 0..nmul::HATS {
            job.a = src_addr + 4 * (kind * k * d) as u64;
            job.h = block.hats + 16 * (kind * d) as u64;
            let mut params = [
                (&job as *const NmJob).cast_mut().cast::<c_void>(),
                (&mut block as *mut Nmul).cast::<c_void>(),
            ];
            self.funcs
                .launch(&self.ctx, s, Op::NmHat, &mut params, k as u32)?;
        }
        drop(keep_src);
        // the constants are final: make their addresses so
        s.synchronize().map_err(Error::Driver)?;
        self.nmul = Some(NmulRing {
            data,
            ntops,
            nhis,
            block,
        });
        Ok(())
    }
}
