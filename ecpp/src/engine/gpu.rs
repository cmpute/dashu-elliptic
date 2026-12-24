//! The GPU engine: the order checks of a whole batch together, on the
//! Weierstrass ladders of dashu-monty-cuda (the `gpu` feature).
//!
//! A check is [k]P ≠ O and [q]([k]P) = O for the point P of a twist, k being
//! the cofactor m / q.  Every twist of the batch that has a point is an
//! instance of a ring made with `Device::ring_per_modulus`, and the checks
//! take two ladders:
//!
//! 1. [k]P for every instance at once.  A Z of 0 is the point at infinity:
//!    the order of P divides k.  A Z that is not invertible modulo n gives a
//!    factor of n.
//! 2. [q]([k]P) from x([k]P), which `host::recover_per_modulus` brings down
//!    in between (one modular inverse serves the batch).  A Z of 0 is the
//!    order m; any other Z that is not invertible gives a factor.
//!
//! The instances of a ring share a shape, and a ladder takes the time of
//! its longest scalar: so the twists go to rings by the size of their
//! moduli, the largest first, as many to a ring as run in one wave
//! (`ladder_capacity` over four, below which a batch takes the time of one
//! curve).  The jobs of a batch may come from any levels; the prover asks
//! for one level at a time, its base curves together, on a thread a level,
//! so that a ring holds the twists of one level (two to six).
//!
//! The ladders are x-only and not complete: when an intermediate point is
//! at infinity (a point of a small order, which a prime modulus makes
//! vanishingly unlikely) they go on with a point that is none.  Such a
//! twist then passes for one of the wrong order, or for one of the order m
//! with a probability of about 1/q; and a certificate is verified before
//! it is returned ([`crate::prove`]).
//!
//! The powers of the descent are the engine's too
//! ([`Engine::probable_to_base_2`], [`Engine::square_roots`]), on the power
//! kernel of dashu-monty-cuda ([`GpuEngine::powers`]):
//!
//! - The Miller–Rabin round to base 2 of a level's cofactors is one kernel,
//!   an instance a cofactor with its exponent; the strong test goes on from
//!   the powers on the host, which is a comparison and at most s squares.
//! - The square roots modulo a level's number are one kernel: the exponent
//!   depends on the number only, by the case of dashu-int's `SqrtPlan`, and
//!   the plan's own power (a root of −1, or z^q) is one instance more.  The
//!   ladder of Tonelli–Shanks and the verifications are the host's.
//!
//! From 16384 bits on the ladders are the transform family's
//! ([`shape::suggest_nmul`]), and the powers where its kernel is the
//! cheaper one ([`pow_shape`]): its products go through number-theoretic
//! transforms, and at 20480 bits its power takes 0.9 s for a few instances
//! where the schoolbook kernel takes 1.8 s, at 81884 bits 6.9 s against
//! 41 s (monty-cuda's PLAN.md, 13.9).  The family computes modulo B^D - 1, so a modulus that
//! shares a factor with that number (one with a small factor) is left to the
//! host in a batch of powers, and gets the schoolbook kernels in a batch of
//! ladders: either way the answer is what it was.
//!
//! A power kernel is not faster than a core: for up to a wave of instances
//! ([`POW_WAVE`]) it takes what one power takes a thread of the host, and
//! that is where it wins, in the instances it takes at once.  So a batch
//! goes to the GPU when the host would take longer on its threads
//! ([`GpuEngine::on_gpu`]), by what was measured on an L20 and on the cores
//! of the machine the tables come from; the other batches stay on the
//! threads, and so does one the GPU could not take.  Either way the answer
//! is the CPU's.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use dashu_base::{BitTest as _, SquareRootRem as _, UnsignedAbs as _};
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, UBig};
use dashu_monty_cuda::{host, shape, CudaStream, Device, Error, LadderInput, MontgomeryRing, Scalar, Shape};
use num_modular::ModularSymbols as _;

use super::{Engine, PointJob, PointOutcome};
use crate::engine::EngineError;
use crate::nt::bpsw::{odd_part, strong_to_base_2_from};
use crate::rng::Rng;

/// The GPUs opened so far, by ordinal: opening one starts the CUDA driver,
/// which takes longer than all the checks of a small proof, and the kernels
/// a device has loaded stay loaded while it lives.
static DEVICES: OnceLock<Mutex<HashMap<usize, Arc<Device>>>> = OnceLock::new();

/// The engine of one GPU.
#[derive(Debug)]
pub struct GpuEngine {
    /// The GPU's number, as the command line names it.
    ordinal: usize,
    device: Arc<Device>,
    stream: Arc<CudaStream>,
    /// The tests have every batch of powers on the GPU, whatever the model
    /// says of its cost.
    force_powers: bool,
}

/// One twist in the batch: its curve (a, b), the x-coordinate of its point,
/// and the two scalars, with the modulus.
struct Instance {
    job: usize,
    twist: usize,
    modulus: UBig,
    a: UBig,
    b: UBig,
    x: UBig,
    k: UBig,
    q: UBig,
}

/// What the ladders said of a twist.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Verdict {
    /// [k]P = O: the order of P divides k.
    Cofactor,
    /// [q]([k]P) ≠ O.
    Multiple,
    /// [k]P ≠ O and [q]([k]P) = O.
    Right,
    /// A Z sharing a factor with the modulus.
    Composite(UBig),
}

impl GpuEngine {
    /// The engine of the GPU number `ordinal`: an error when there is no
    /// such GPU, or its driver is older than the toolkit the kernels were
    /// built with ([`Device::new`]).  A GPU is opened once in a process; no
    /// kernel is loaded until the first check.
    pub fn new(ordinal: usize) -> Result<Self, EngineError> {
        let mut devices = DEVICES.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let device = match devices.get(&ordinal) {
            Some(device) => Arc::clone(device),
            None => {
                let opened = Arc::new(Device::new(ordinal).map_err(gpu_error)?);
                devices.insert(ordinal, Arc::clone(&opened));
                opened
            }
        };
        let stream = device.default_stream();
        Ok(Self { ordinal, device, stream, force_powers: false })
    }

    /// The name of the GPU.
    pub fn name(&self) -> Result<String, EngineError> {
        self.device.name().map_err(gpu_error)
    }

    /// The order checks of the instances `members` (their indexes), all in
    /// `ring`: the two ladders, and what they say.
    fn run(&self, ring: &MontgomeryRing, members: &[usize], instances: &[Instance], verdicts: &mut [Option<Verdict>]) -> Result<(), EngineError> {
        let s = &self.stream;
        let down = |buffer| -> Result<Vec<UBig>, EngineError> { ring.to_ubig(s, buffer).map_err(gpu_error) };
        let of = |f: &dyn Fn(&Instance) -> &UBig| -> Vec<UBig> { members.iter().map(|&i| f(&instances[i]).clone()).collect() };
        let (a, b, mut x, k, q) = (of(&|i| &i.a), of(&|i| &i.b), of(&|i| &i.x), of(&|i| &i.k), of(&|i| &i.q));

        // 1. [k]P
        let longest = k.iter().map(|k| k.bit_len()).max().expect("a batch") as u64;
        let (xs, zs) = ring
            .ladder(s, &LadderInput::Weierstrass { a: &a, b: &b, x: &x }, &Scalar::PerInstance(&k), 0..longest)
            .map_err(gpu_error)?;
        let first = host::recover_per_modulus(&down(&xs)?, &down(&zs)?, ring.moduli());

        // 2. [q]([k]P) from x([k]P); an instance without one keeps its point,
        //    and what comes out is not looked at
        for (point, x) in first.iter().zip(&mut x) {
            if let host::Point::Affine(xk) = point {
                *x = xk.clone();
            }
        }
        let longest = q.iter().map(|q| q.bit_len()).max().expect("a batch") as u64;
        let (_, zs) = ring
            .ladder(s, &LadderInput::Weierstrass { a: &a, b: &b, x: &x }, &Scalar::PerInstance(&q), 0..longest)
            .map_err(gpu_error)?;
        let zs = down(&zs)?;
        let last = host::recover_per_modulus(&zs, &zs, ring.moduli());

        for (slot, (first, last)) in first.iter().zip(&last).enumerate() {
            verdicts[members[slot]] = Some(match (first, last) {
                (host::Point::Zero, _) => Verdict::Cofactor,
                (host::Point::Factor(factor), _) => Verdict::Composite(factor.clone()),
                (host::Point::Affine(_), host::Point::Zero) => Verdict::Right,
                (host::Point::Affine(_), host::Point::Factor(factor)) => Verdict::Composite(factor.clone()),
                (host::Point::Affine(_), host::Point::Affine(_)) => Verdict::Multiple,
            });
        }
        Ok(())
    }
}

impl GpuEngine {
    /// A ring of the moduli on the shape, for the ladders; the shape it was
    /// made on.  The transform family needs every modulus coprime to B^D - 1:
    /// one that is not gets the schoolbook shape instead, the whole ring with it.
    fn ladder_ring(&self, moduli: &[(UBig, Shape)], no_shape: &dyn Fn() -> EngineError) -> Result<(MontgomeryRing, Shape), EngineError> {
        let shape = moduli[0].1;
        let make = |shape| match moduli.len() {
            1 => self.device.ring(moduli[0].0.clone(), Some(shape)),
            _ => self.device.ring_per_modulus(&moduli.iter().map(|(modulus, _)| modulus.clone()).collect::<Vec<_>>(), Some(shape)),
        };
        match make(shape) {
            Ok(ring) => Ok((ring, shape)),
            Err(Error::TransformNotCoprime { .. }) => {
                let shape = schoolbook_ladder_shape(moduli[0].0.bit_len()).ok_or_else(no_shape)?;
                make(shape).map(|ring| (ring, shape)).map_err(gpu_error)
            }
            Err(error) => Err(gpu_error(error)),
        }
    }

    /// The order checks of the jobs, at most `wave` twists to a ring.
    fn check(&self, jobs: &[PointJob<'_>], wave: Option<usize>) -> Result<Vec<PointOutcome>, EngineError> {
        // the twists with a point: the point (t l, l^2) on (a l^2, b l^3)
        let mut instances = Vec::new();
        for (j, job) in jobs.iter().enumerate() {
            let ring = MontgomeryRepr::new(job.modulus.clone());
            let k = job.m / job.q;
            for (twist, curve) in job.twists.iter().enumerate() {
                let a = ring.reduce(curve.a.clone());
                let b = ring.reduce(curve.b.clone());
                let t = ring.reduce(curve.t.clone());
                let l = &(t.sqr() * &t) + &(a.clone() * &t) + &b;
                if l.is_zero() {
                    continue;
                }
                let l2 = l.sqr();
                instances.push(Instance {
                    job: j,
                    twist,
                    modulus: job.modulus.clone(),
                    a: (&a * &l2).residue(),
                    b: (&b * &l2 * &l).residue(),
                    x: (&t * &l).residue(),
                    k: k.clone(),
                    q: job.q.clone(),
                });
            }
        }
        let mut verdicts: Vec<Option<Verdict>> = vec![None; instances.len()];

        // the rings: the largest moduli first, as many instances to a ring as
        // run in one wave
        let mut order: Vec<usize> = (0..instances.len()).collect();
        order.sort_unstable_by_key(|&i| Reverse(instances[i].modulus.bit_len()));
        let mut at = 0;
        while at < order.len() {
            let bits = instances[order[at]].modulus.bit_len();
            let no_shape = || EngineError(format!("no shape with ladders holds a modulus of {bits} bits"));
            let mut shape = ladder_shape(bits).ok_or_else(no_shape)?;
            let modulus = instances[order[at]].modulus.clone();
            let probe = self.ladder_ring(&[(modulus, shape)], &no_shape)?;
            shape = probe.1;
            let wave = match wave {
                Some(wave) => wave,
                None => (probe.0.ladder_capacity().map_err(gpu_error)? / 4).max(1),
            };
            let end = (at + wave).max(1).min(order.len());
            let members = &order[at..end];
            let ring = if members.len() == 1 {
                probe.0
            } else {
                let moduli: Vec<UBig> = members.iter().map(|&i| instances[i].modulus.clone()).collect();
                let of: Vec<(UBig, Shape)> = moduli.into_iter().map(|modulus| (modulus, shape)).collect();
                self.ladder_ring(&of, &no_shape)?.0
            };
            self.run(&ring, members, &instances, &mut verdicts)?;
            at = end;
        }

        // the outcome of a job: the first of its twists, in order, that has
        // the order m or a factor; else no twist has the order
        let mut decided: Vec<Option<PointOutcome>> = vec![None; jobs.len()];
        for (instance, verdict) in instances.iter().zip(&verdicts) {
            let verdict = match verdict {
                Some(Verdict::Right) => PointOutcome::Found(instance.twist),
                Some(Verdict::Composite(factor)) => PointOutcome::Composite(Some(factor.clone())),
                _ => continue,
            };
            decided[instance.job].get_or_insert(verdict);
        }
        Ok(jobs.iter().zip(decided).map(|(_, decided)| decided.unwrap_or(PointOutcome::WrongOrder)).collect())
    }
}

/// The instances a power kernel is given at most.  On an L20 the time of the
/// kernel is flat up to 192 instances: measured at 1000 to 24000 bits (the
/// shapes of [`shape::suggest`]), 192 instances take what 24 do, and 384 take
/// 1.4 to 3 times as long from 2500 bits on — for twice the candidates, so
/// the per-candidate cost falls.  The 384 was measured on whole descents to
/// be what the scan wants (the kernel's per-wave cost is paid once per wave,
/// and the deeper the hit, the more the bigger wave amortises it): 16384
/// bits, the descent took 709.3 s at 384 against 832.7 s at 192; 18500 bits,
/// 1219.1 s against 1419.2 s.  64 lost by 72 and 88 per cent there.  A
/// longer batch is cut into waves of this size, in the order of the scan,
/// and a wave runs only when the ones before found nothing.
const POW_WAVE: usize = 384;
/// From this many bits on, the shape of [`shape::suggest_pow`] is one of 128
/// threads, whose wave is flat only to about 48 (24000 bits: 48 instances
/// 1.92 s, 96 twice that); the batches of the scan are bigger, so the shape
/// of [`shape::suggest`] is taken there instead, whose wave is flat to 192
/// (24000 bits: 2.9 s at 48 and at 192, 4.1 s at 384).
const WIDE_POW_BITS: usize = 18_000;
/// The smallest size the transform family is taken at, for the powers and
/// for the ladders alike: the smallest it was measured at (1.4 times the
/// schoolbook kernels for one power at 16384 bits, 1.5 for one ladder); the
/// shapes of the family hold smaller numbers too, which were not measured.
const NMUL_MIN_BITS: usize = 16_384;

/// The shape of the power kernel for a wave of `count` powers of `bits`
/// bits: [`shape::suggest_pow`]'s, [`shape::suggest`]'s from
/// [`WIDE_POW_BITS`] on, or the transform family's
/// ([`shape::suggest_nmul`]) where that is the cheaper one ([`nmul_ms`]
/// against [`KERNEL_POWER`], the rings included).  The kernel of the family
/// does the same work for every number its shape holds, so its time is a
/// step of the size: at 21495 bits the transform goes from 1024 to 2048
/// digits, and from there a wave of 192 is dearer than the schoolbook
/// kernel up to 24000 bits or so, where a few instances are cheaper from
/// [`NMUL_MIN_BITS`] on.  Measured on an L20 (`pow_bench`, monty-cuda's
/// PLAN.md 13.9), a wave of 192 against the schoolbook kernel: 0.94 s
/// against 0.97 at 16384 bits, 1.2 against 1.8 at 20480, 2.6 against 2.4
/// at 22488, 2.6 against 3.0 at 24572, 3.5 against 5.9 at 32768, 12.6
/// against 41 at 49152, 21 against 123 at 81884; and 0.7 against 1.0 at
/// 16384 bits for 64 instances.
fn pow_shape(bits: usize, count: usize) -> Option<Shape> {
    power_shape(bits, count, POW_WAVE)
}

/// The same, for a batch that rides one ring (the square roots'): the shape
/// is the one the whole batch takes, not the wave's.
fn shape_of_one_modulus(bits: usize, count: usize) -> Option<Shape> {
    power_shape(bits, count, usize::MAX)
}

/// The shape of the power kernel for `count` powers of `bits` bits, the
/// prices asked for at most `cap` of them (the Miller–Rabin wave cuts the
/// batch, [`POW_WAVE`]; a batch on one ring rides whole).
fn power_shape(bits: usize, count: usize, cap: usize) -> Option<Shape> {
    let count = count.max(1).min(cap);
    let schoolbook = if bits >= WIDE_POW_BITS { shape::suggest(bits) } else { shape::suggest_pow(bits) };
    // the family where it was measured, and where its wave is the cheaper
    shape::suggest_nmul(bits)
        .filter(|_| bits >= NMUL_MIN_BITS)
        .filter(|shape| nmul_ms(count, *shape) + ring_ms(count, bits, true) <= schoolbook_ms(count, bits))
        .or(schoolbook)
}

/// The time of one power of `bits` bits, in milliseconds: on a core of the
/// host (dashu-int's, as the Miller–Rabin round of a cofactor runs it), and
/// that of the power kernel of dashu-monty-cuda for a small batch on an L20
/// (the shape `shape::suggest_pow` picks).  `pow_bench` on one machine
/// (2 x Xeon Gold 6462C): the GPU engine's choices rest on these, and are
/// only as good elsewhere as the two speeds keep their ratio.
const HOST_POWER: [(usize, f64); 12] =
    [(256, 0.012), (512, 0.065), (768, 0.183), (1000, 0.3179), (2000, 2.408), (3000, 7.37), (4000, 17.8), (5000, 33.3), (6000, 54.5), (8000, 132.3), (12000, 415.8), (24000, 3018.0)];
const KERNEL_POWER: [(usize, f64); 15] = [
    (256, 0.147), (512, 0.49), (768, 1.18), (1000, 1.56), (2000, 6.0), (2500, 8.4), (3000, 15.2), (4000, 23.4), (5000, 33.0), (6000, 60.3), (8000, 128.8), (12000, 429.1), (24000, 2901.0),
    // the schoolbook kernel's own waves at the transform family's sizes
    // (`pow_bench`, PERF.md 9): 41 s at 49152, 123 s at 81884 — past 24000
    // the powers grow faster than the old extrapolation had them
    (49152, 41000.0), (81884, 123000.0),
];

/// The time at `bits` bits from a table of times by size: a power of the
/// size between two of its sizes, and beyond the last.
fn power_of(table: &[(usize, f64)], bits: usize) -> f64 {
    let bits = bits.max(1) as f64;
    let at = |i: usize| (table[i].0 as f64, table[i].1);
    let i = table.iter().rposition(|&(size, _)| size as f64 <= bits).unwrap_or(0);
    let (x, y) = at(i);
    // with the next size up, or the one before the last: the power of the size
    let (x1, y1) = at((i + 1).min(table.len() - 1));
    let (x0, y0) = at(i.saturating_sub(1));
    let exponent = if i + 1 < table.len() { (y1 / y).ln() / (x1 / x).ln() } else { (y / y0).ln() / (x / x0).ln() };
    y * (bits / x).powf(exponent)
}

/// What the rings of a batch of `count` powers of `bits` bits cost, in
/// milliseconds: a ring of several moduli uploads a constant for every
/// instance it could hold, a millisecond whatever the batch, and more for
/// the R^2 of each of its moduli; the constants of the transform family's
/// rings are dearer ([`nmul_ring_ms`]).
fn ring_ms(count: usize, bits: usize, nmul: bool) -> f64 {
    if count <= 1 {
        return 0.1;
    }
    0.9 + count as f64 * modulus_const_ms(bits, nmul)
}

/// The constants of one modulus of `bits` bits, in milliseconds: the R^2,
/// or on the transform family the N^-1 mod (B^D - 1) with its `gcd_ext`.
fn modulus_const_ms(bits: usize, nmul: bool) -> f64 {
    if nmul { nmul_ring_ms(bits) } else { 0.9e-3 * (bits as f64 / 1000.0).powf(1.58) }
}

/// The constants of a ring of the transform family, per modulus, in
/// milliseconds at `bits` bits: the N^-1 mod (B^D - 1) of each (`gcd_ext`),
/// the dearer part; 0.14 at 16384 bits (27 ms for 192 moduli), 1.1 at
/// 81884 (210 ms).
fn nmul_ring_ms(bits: usize) -> f64 {
    0.14 * (bits as f64 / 16384.0).powf(1.28)
}

/// What a batch of `count` powers of `bits` bits takes on the GPU, the ring
/// and the results included, in milliseconds: the kernel of the shape
/// [`pow_shape`] takes, and the rings ([`ring_ms`]).  Both sides are timed
/// wave by wave: the transform family's ([`nmul_ms`]) by its rings, the
/// schoolbook kernel's by the waves the batch runs at the shape's capacity
/// ([`schoolbook_capacity`]).
fn gpu_ms(count: usize, bits: usize) -> f64 {
    let shape = pow_shape(bits, count);
    let nmul = shape.is_some_and(|shape| shape.family() == Some(shape::Family::Nmul));
    let ms = match shape {
        Some(shape) if nmul => nmul_ms(count, shape) + ring_ms(count, bits, true),
        _ => schoolbook_ms(count, bits),
    };
    ms + 0.15
}

/// The instances one wave of the schoolbook power kernel holds at `bits`
/// bits: the capacity of the shape `suggest`/`suggest_pow` picks there.
/// `capacity_sweep` (monty-cuda's example) walked the sizes on this machine
/// and printed the exact steps of the capacity wherever `suggest`'s shape
/// changes; the anchor at or below `bits` stands for the sizes up to the
/// next one.  A batch longer than a wave runs in as many waves, and the
/// kernel's latency is paid for each ([`schoolbook_waves`]).
const SCHOOLBOOK_CAPACITY: [(usize, usize); 15] = [
    (2000, 8832), (3000, 6624), (4000, 4416), (6000, 3312), (8000, 2944), (12000, 1840), (16384, 1472),
    (18000, 1472), (19472, 1104), (24592, 920), (30736, 736), (43024, 552), (49152, 460), (61456, 368), (86032, 276),
];

fn schoolbook_capacity(bits: usize) -> usize {
    SCHOOLBOOK_CAPACITY.iter().rev().find(|&&(at, _)| at <= bits).map_or(8832, |&(_, cap)| cap)
}

/// The waves a schoolbook batch of `count` powers of `bits` bits runs in.
fn schoolbook_waves(count: usize, bits: usize) -> f64 {
    (count.max(1) as f64 / schoolbook_capacity(bits) as f64).ceil()
}

/// What the schoolbook kernel of a batch of `count` powers of `bits` bits
/// takes, the rings included: the kernel's latency for each wave the batch
/// runs ([`schoolbook_waves`]), and the rings ([`ring_ms`]).
fn schoolbook_ms(count: usize, bits: usize) -> f64 {
    schoolbook_waves(count, bits) * power_of(&KERNEL_POWER, bits) + ring_ms(count, bits, false)
}

/// What a batch of `count` powers that share one modulus takes on the GPU
/// (the square roots'): one ring for the whole batch, whatever the count,
/// its constants that of the one modulus; the shape is the one the whole
/// batch takes ([`shape_of_one_modulus`]), and the schoolbook kernel is
/// paid for each of the batch's waves.
fn gpu_ms_of_one_modulus(count: usize, bits: usize) -> f64 {
    let shape = shape_of_one_modulus(bits, count);
    let nmul = shape.is_some_and(|shape| shape.family() == Some(shape::Family::Nmul));
    let power = match shape {
        Some(shape) if nmul => nmul_ms(count, shape),
        _ => schoolbook_waves(count, bits) * power_of(&KERNEL_POWER, bits),
    };
    power + 0.9 + modulus_const_ms(bits, nmul) + 0.15
}

/// The time of a wave of `count` powers on the transform family's kernel of
/// the shape `shape`, in milliseconds (`pow_bench` on an L20, monty-cuda's
/// PLAN.md 13.9).  The same for one instance and for 64: by the digits `b`
/// of the shape at a transform length, 694 ms at (10, 17) and 871 at
/// (10, 21), 1449 at (11, 15) and 1923 at (11, 17), 4167 at (12, 16), 5551
/// at (12, 17) and 6940 at (12, 20).  From 64 to 192 instances 1.35 times
/// that at LG 10 and 1.77 at LG 11; at LG 12 a ring holds 92, and takes the
/// same for 64 and for 92.
fn nmul_ms(count: usize, shape: Shape) -> f64 {
    let lg = shape.nmul_lg();
    let b = shape.nmul_b() as f64;
    let one = match lg {
        10 => 694.0 + 44.25 * (b - 17.0),
        11 => 1449.0 + 237.0 * (b - 15.0),
        _ if b <= 17.0 => 4167.0 + 1384.0 * (b - 16.0),
        _ => 5551.0 + 463.0 * (b - 17.0),
    };
    // the wave's cost, in units of the 64-instance wave: flat to
    // [`NMUL_FLAT`], 1.35 (LG 10) and 1.77 (LG 11) of it at 192
    // (`pow_bench`), 1.98 of it at 384 (the descent of the 16384-bit proof,
    // 1376 ms against 694) — the pieces linear in between and beyond, and at
    // LG 12 the wave is rings of 92
    let units = |n: usize| match lg {
        12 => n.max(1).div_ceil(92) as f64,
        11 => {
            let n = (n.max(NMUL_FLAT) - NMUL_FLAT) as f64;
            1.0 + 0.77 / 128.0 * n.min(128.0) + 0.79 / 192.0 * (n - 128.0).max(0.0)
        }
        _ => {
            let n = (n.max(NMUL_FLAT) - NMUL_FLAT) as f64;
            1.0 + 0.35 / 128.0 * n.min(128.0) + 0.63 / 192.0 * (n - 128.0).max(0.0)
        }
    };
    units(count.max(1)) * one
}

/// Up to this many instances the transform family's power kernel at LG 10
/// and 11 takes the time of one; more make it dearer (`pow_bench`).
const NMUL_FLAT: usize = 64;

/// The tests a level's cofactors take until the first probable prime, on the
/// average: they are tested in the order of their score, and the first one
/// came at the 94th at 5000 bits and at the 49th at 2000 (24 threads, three
/// proofs).
const MEAN_TESTS: usize = 64;

/// What the square roots modulo `n` need besides the powers of the
/// elements: the cases of dashu-int's `SqrtPlan`, each with the one power an
/// element takes, and for some one power more that they all share.  With
/// n − 1 = q·2^s, q odd:
enum RootPlan {
    /// No quadratic non-residue was found: no unit has a root (a composite
    /// or a square modulus).
    None,
    /// n ≡ 3 (mod 4): x^((n+1)/4) is the root when its square is x.
    Closed { exp: UBig },
    /// n ≡ 5 (mod 8): x^((n+3)/8) is, or is once multiplied by the root
    /// 2^((n−1)/4) of −1.
    Candidate { exp: UBig, sqrt_minus_one: (UBig, UBig) },
    /// n ≡ 1 (mod 8): Tonelli–Shanks from x^((q+1)/2) down the powers of
    /// z^q, z the least quadratic non-residue.
    Ladder { exp: UBig, z_pow_q: (UBig, UBig), s: usize },
}

impl RootPlan {
    /// The plan for the odd `n`.
    fn new(n: &UBig) -> Self {
        let n_minus_one = n - UBig::ONE;
        let Some(s) = n_minus_one.trailing_zeros() else { return Self::None };
        if s == 1 {
            return Self::Closed { exp: (&n_minus_one >> 2usize) + UBig::ONE };
        }
        if s == 2 {
            return Self::Candidate { exp: (&n_minus_one >> 3usize) + UBig::ONE, sqrt_minus_one: (UBig::from(2u8), &n_minus_one >> 2usize) };
        }
        let Some(z) = least_non_residue(n) else { return Self::None };
        let q = &n_minus_one >> s;
        Self::Ladder { exp: (&q + UBig::ONE) >> 1usize, z_pow_q: (UBig::from(z), q), s }
    }

    /// The power every element is raised to; `None` when no element has a
    /// root.
    fn exp(&self) -> Option<&UBig> {
        match self {
            RootPlan::None => None,
            RootPlan::Closed { exp } | RootPlan::Candidate { exp, .. } | RootPlan::Ladder { exp, .. } => Some(exp),
        }
    }

    /// The power the elements share, as its base and its exponent.
    fn shared(&self) -> Option<(&UBig, &UBig)> {
        match self {
            RootPlan::None | RootPlan::Closed { .. } => None,
            RootPlan::Candidate { sqrt_minus_one, .. } | RootPlan::Ladder { z_pow_q: sqrt_minus_one, .. } => Some((&sqrt_minus_one.0, &sqrt_minus_one.1)),
        }
    }

    /// The root of the unit `x`, of the Jacobi symbol 1, from its power
    /// `r` = x^exp and, when the case has one, the shared power reduced into
    /// the ring: the root only when its square is x, as `SqrtPlan` answers.
    fn finish<'a>(&self, r: Montgomery<'a>, x: &Montgomery<'a>, shared: Option<&Montgomery<'a>>) -> Option<Montgomery<'a>> {
        match self {
            RootPlan::None => None,
            RootPlan::Closed { .. } => (r.sqr() == *x).then_some(r),
            RootPlan::Candidate { .. } => {
                if r.sqr() == *x {
                    return Some(r);
                }
                let root = r * shared?;
                (root.sqr() == *x).then_some(root)
            }
            RootPlan::Ladder { s, .. } => tonelli_shanks(r, x, shared?, *s),
        }
    }
}

/// The least quadratic non-residue modulo the odd `n`, as dashu-int's search
/// finds it: `None` when a candidate shares a factor with `n`, when `n` is a
/// square, and when there is none below 2^16.
fn least_non_residue(n: &UBig) -> Option<u64> {
    for z in 2..=1u64 << 16 {
        match UBig::from(z).checked_jacobi(n) {
            Some(-1) => return Some(z),
            Some(0) => return None,
            _ => {}
        }
        // a square has no non-residue at all among its units: the least one
        // of a prime is almost always among the first few
        if z == 16 && n.sqrt_rem().1.is_zero() {
            return None;
        }
    }
    None
}

/// Tonelli–Shanks from the power on: the root of the unit `x` from
/// r = x^((q+1)/2), down the powers of `c` = z^q (z a quadratic non-residue,
/// n − 1 = q·2^s), as `SqrtPlan` walks it.  `None` where the ladder fails,
/// which only a composite modulus makes it do.
fn tonelli_shanks<'a>(r: Montgomery<'a>, x: &Montgomery<'a>, c: &Montgomery<'a>, s: usize) -> Option<Montgomery<'a>> {
    let (mut r, mut c, mut m) = (r, c.clone(), s);
    loop {
        // the least i < m with r^(2^(i+1)) = x^(2^i), that is t^(2^i) = 1 for
        // t = x^q: the ladder keeps r^2 = x·t and stops at t = 1
        let mut r_pow = r.sqr();
        let mut x_pow = x.clone();
        let mut i = 0;
        while r_pow != x_pow && i < m {
            r_pow = r_pow.sqr();
            x_pow = x_pow.sqr();
            i += 1;
        }
        if i == m {
            return None;
        }
        // i = 0 with m > 0: the search stopped on equality, so r^2 = x
        if i == 0 {
            return Some(r);
        }
        // r *= b makes t *= b^2, whose 2^(i − 1)-th power is then 1
        let mut b = c.clone();
        for _ in 0..m - i - 1 {
            b = b.sqr();
        }
        c = b.sqr();
        r *= &b;
        m = i;
    }
}

/// The smaller of the root `root` and its negation, as a residue.
fn smaller(root: Montgomery<'_>) -> UBig {
    if root.residue() << 1usize > root.modulus() { (-&root).residue() } else { root.residue() }
}

impl GpuEngine {
    /// Whether a batch of `count` powers of `bits` bits goes to the GPU: one
    /// kernel, whatever the batch up to a wave; against `rounds` rounds of
    /// powers on the threads, a thread a power.  The GPU is taken when it is
    /// not the slower one.  `count` is what is asked for: all there is when
    /// every power is wanted, a wave when the first probable prime is looked
    /// for ([`Self::probable_rounds`]), as a family whose kernel is dearer
    /// for a wave than for a few instances would else be charged for the
    /// waves it never runs.
    fn on_gpu(&self, count: usize, bits: usize, rounds: usize) -> bool {
        self.force_powers || gpu_ms(count, bits) <= rounds as f64 * power_of(&HOST_POWER, bits)
    }

    /// The same, for a batch whose powers share one modulus: one ring takes
    /// it, whatever the count ([`Self::powers`]).
    fn on_gpu_of_one_modulus(&self, count: usize, bits: usize, rounds: usize) -> bool {
        self.force_powers
            || gpu_ms_of_one_modulus(count, bits) <= rounds as f64 * power_of(&HOST_POWER, bits)
    }

    /// The rounds the host would need to meet the first probable prime of
    /// `count` cofactors on `threads` threads.
    fn probable_rounds(count: usize, threads: usize) -> usize {
        count.min(MEAN_TESTS).div_ceil(threads.max(1))
    }

    /// a_i^e_i mod m_i for every i, in one power kernel: an instance a
    /// modulus (or the one modulus of the batch) with an exponent.  The
    /// moduli are odd and the bases below them.  A modulus the shape's
    /// family cannot compute with (one sharing a factor with B^D - 1, on the
    /// transform family) gets the host's power, which comes to the same.
    fn powers(&self, moduli: &[UBig], bases: &[UBig], exponents: &[UBig]) -> Result<Vec<UBig>, Error> {
        if moduli.is_empty() {
            return Ok(Vec::new());
        }
        let stream = &self.stream;
        let bits = moduli.iter().map(|m| m.bit_len()).max().expect("a batch");
        // the square roots' case: every power modulo the same n.  One ring,
        // its constants once, the whole batch in one call, however long; the
        // shape is the one the whole batch takes, not the wave's ([`POW_WAVE`]
        // is the Miller–Rabin wave, and the schoolbook kernel above its
        // capacity runs in several waves).
        if moduli.iter().all(|m| m == &moduli[0]) {
            let shape = shape_of_one_modulus(bits, moduli.len()).ok_or(Error::ModulusTooLarge { bits, max_bits: self.device.max_bits() })?;
            let ring = match self.device.ring(moduli[0].clone(), Some(shape)) {
                Ok(ring) => ring,
                // the transforms cannot compute with a modulus that shares a
                // factor with B^D - 1: the host's power comes to the same
                Err(Error::TransformNotCoprime { .. }) => {
                    return Ok((moduli.iter().zip(bases).zip(exponents))
                        .map(|((m, b), e)| host::pow_mod(b, e, m))
                        .collect());
                }
                Err(error) => return Err(error),
            };
            let a = ring.from_ubig(stream, bases)?;
            let r = ring.pow(stream, &a, exponents)?;
            return ring.to_ubig(stream, &r);
        }
        let shape = pow_shape(bits, moduli.len()).ok_or(Error::ModulusTooLarge { bits, max_bits: self.device.max_bits() })?;
        // the transform family computes modulo B^D - 1, and a modulus that
        // shares a factor with it (one with a small factor) cannot go in
        let transform = shape.family() == Some(shape::Family::Nmul);
        let mut out: Vec<Option<UBig>> = vec![None; moduli.len()];
        // the instances still to go up, in the order of the batch
        let mut pending: Vec<usize> = (0..moduli.len()).collect();
        let mut cap = usize::MAX;
        'outer: while !pending.is_empty() {
            // a wave of instances, the ring's capacity the limit
            let count = POW_WAVE.min(cap).min(pending.len());
            let mut wave: Vec<usize> = pending.drain(..count).collect();
            let mut mods: Vec<UBig> = wave.iter().map(|&i| moduli[i].clone()).collect();
            let mut split = false;
            let ring = loop {
                match self.device.ring_per_modulus(&mods, Some(shape)) {
                    Ok(ring) => break ring,
                    // more instances than a ring holds: fewer, from the first again
                    Err(Error::BatchTooLarge { max, .. }) if max > 0 && max < count => {
                        cap = max;
                        pending.splice(..0, wave);
                        continue 'outer;
                    }
                    Err(Error::TransformNotCoprime { .. }) if transform && !split => {
                        // the family cannot take some of them: those get the host's power,
                        // the rest make the ring; once only, so that a ring that still
                        // refuses one is an error
                        split = true;
                        let (stay, leave): (Vec<usize>, Vec<usize>) =
                            wave.into_iter().partition(|&i| shape.nmul_coprime(&moduli[i]));
                        for &i in &leave {
                            out[i] = Some(host::pow_mod(&bases[i], &exponents[i], &moduli[i]));
                        }
                        if stay.is_empty() {
                            continue 'outer;
                        }
                        wave = stay;
                        mods = wave.iter().map(|&i| moduli[i].clone()).collect();
                    }
                    Err(error) => return Err(error),
                }
            };
            let up: Vec<UBig> = wave.iter().map(|&i| bases[i].clone()).collect();
            let exps: Vec<UBig> = wave.iter().map(|&i| exponents[i].clone()).collect();
            let a = ring.from_ubig(stream, &up)?;
            let r = ring.pow(stream, &a, &exps)?;
            for (i, value) in wave.into_iter().zip(ring.to_ubig(stream, &r)?) {
                out[i] = Some(value);
            }
        }
        Ok(out.into_iter().map(|value| value.expect("every instance is done")).collect())
    }

    /// The Miller–Rabin rounds to base 2 on the GPU; `None` when it could
    /// not take them.
    fn gpu_probable_to_base_2(&self, ns: &[&UBig]) -> Option<Vec<bool>> {
        let moduli: Vec<UBig> = ns.iter().map(|n| (*n).clone()).collect();
        let (ds, ss): (Vec<_>, Vec<_>) = ns.iter().map(|n| odd_part(n)).unzip();
        let two = vec![UBig::from(2u8); ns.len()];
        let first = self.powers(&moduli, &two, &ds).ok()?;
        Some(
            ns.iter()
                .zip(&ss)
                .zip(first)
                .map(|((n, s), x)| {
                    let ring = MontgomeryRepr::new((*n).clone());
                    strong_to_base_2_from(&ring, ring.reduce(x), *s)
                })
                .collect(),
        )
    }

    /// The square roots on the GPU; `None` when it could not take them.
    fn gpu_square_roots(&self, n: &UBig, values: &[IBig]) -> Option<Vec<Option<UBig>>> {
        let ring = MontgomeryRepr::new(n.clone());
        let plan = RootPlan::new(n);
        let mut roots: Vec<Option<UBig>> = vec![None; values.len()];
        let Some(exp) = plan.exp() else { return Some(roots) };
        // 0 and 1 are their own root; only a unit of the Jacobi symbol 1 goes on
        let mut jobs: Vec<(usize, UBig)> = Vec::new();
        for (i, value) in values.iter().enumerate() {
            let rest: IBig = value % n.as_ibig();
            let residue = if rest < IBig::ZERO { (rest + n.as_ibig()).unsigned_abs() } else { rest.unsigned_abs() };
            if residue <= UBig::ONE {
                roots[i] = Some(residue);
            } else if value.checked_jacobi(n) == Some(1) {
                jobs.push((i, residue));
            }
        }
        let shared = plan.shared();
        // an instance a job, and the plan's power as the last one
        let mut bases: Vec<UBig> = jobs.iter().map(|(_, residue)| residue.clone()).collect();
        let mut exponents: Vec<UBig> = jobs.iter().map(|_| exp.clone()).collect();
        if let Some((base, exponent)) = shared {
            bases.push(base.clone());
            exponents.push(exponent.clone());
        }
        let moduli = vec![n.clone(); bases.len()];
        let powers = self.powers(&moduli, &bases, &exponents).ok()?;
        let shared = if plan.shared().is_some() { Some(ring.reduce(powers.last().expect("the plan's power").clone())) } else { None };
        for ((i, residue), power) in jobs.into_iter().zip(&powers) {
            let (x, r) = (ring.reduce(residue), ring.reduce(power.clone()));
            roots[i] = plan.finish(r, &x, shared.as_ref()).map(smaller);
        }
        Some(roots)
    }
}

impl Engine for GpuEngine {
    fn probable_to_base_2(&self, ns: &[&UBig], threads: usize) -> Vec<bool> {
        if ns.is_empty() {
            return Vec::new();
        }
        let bits = ns.iter().map(|n| n.bit_len()).max().expect("a batch");
        // a wave at a time, and no more once a probable prime is found
        if !self.on_gpu(ns.len().min(POW_WAVE), bits, Self::probable_rounds(ns.len(), threads)) {
            return super::CpuEngine.probable_to_base_2(ns, threads);
        }
        self.gpu_probable_to_base_2(ns).unwrap_or_else(|| super::CpuEngine.probable_to_base_2(ns, threads))
    }

    fn power_batch(&self, count: usize, bits: usize, threads: usize) -> usize {
        if self.on_gpu(count.min(POW_WAVE), bits, Self::probable_rounds(count, threads)) { count.min(POW_WAVE) } else { threads }
    }

    fn square_roots(&self, n: &UBig, values: &[IBig], threads: usize) -> Vec<Option<UBig>> {
        // the plan's power (n = 1 mod 4) is one round more on the host
        let extra = usize::from(!n.bit(1));
        let rounds = values.len().div_ceil(threads.max(1)) + extra;
        if !self.on_gpu_of_one_modulus(values.len() + extra, n.bit_len(), rounds) {
            return super::CpuEngine.square_roots(n, values, threads);
        }
        self.gpu_square_roots(n, values).unwrap_or_else(|| super::CpuEngine.square_roots(n, values, threads))
    }

    fn check_order(&self, job: &PointJob<'_>, rng: &mut Rng) -> Result<PointOutcome, EngineError> {
        self.check_orders(std::slice::from_ref(job), std::slice::from_mut(rng))
            .map(|mut outcomes| outcomes.pop().expect("one job"))
    }

    fn check_orders(&self, jobs: &[PointJob<'_>], rngs: &mut [Rng]) -> Result<Vec<PointOutcome>, EngineError> {
        assert_eq!(jobs.len(), rngs.len(), "one generator for every job");
        self.check(jobs, None)
    }

    fn batches(&self) -> bool {
        true
    }

    fn describe(&self) -> String {
        format!("gpu{}", self.ordinal)
    }

    fn device(&self) -> Option<String> {
        // the name has spaces: the values of the log have none
        self.device.name().ok().map(|name| name.split_whitespace().collect::<Vec<_>>().join("_"))
    }

    fn device_name(&self) -> Option<String> {
        self.name().ok()
    }
}

/// The shape of the ladders for a modulus of `bits` bits: from
/// [`NMUL_MIN_BITS`] on, the transform family's where the build has one that
/// holds the modulus (a batch of a few
/// twists takes the latency of one ladder, 1.5 times shorter there at 16384
/// bits, and more above: monty-cuda's PLAN.md, 13.9); else a schoolbook
/// shape, [`schoolbook_ladder_shape`].
fn ladder_shape(bits: usize) -> Option<Shape> {
    (bits >= NMUL_MIN_BITS).then(|| shape::suggest_nmul(bits)).flatten().filter(|&shape| shape::has_ladders(shape)).or_else(|| schoolbook_ladder_shape(bits))
}

/// The shape of the ladders among the schoolbook kernels: one wave of a
/// small batch takes the latency of one ladder, which is shortest with
/// about five limbs to a thread (PLAN.md in the git history says why), so
/// the fewest threads that leave as many, up to 32; where that has no
/// ladders, the shape of [`shape::suggest_ladder`].
fn schoolbook_ladder_shape(bits: usize) -> Option<Shape> {
    let n = shape::min_limbs(bits);
    let mut tpi = 1u32;
    while tpi < 32 && n.div_ceil(tpi as usize) > 5 {
        tpi *= 2;
    }
    let shape = Shape::new(tpi, n.div_ceil(tpi as usize) as u32);
    (shape::is_compiled(shape) && shape::has_ladders(shape)).then_some(shape).or_else(|| shape::suggest_ladder(bits))
}

/// The error of the GPU library as an engine error.
fn gpu_error(error: dashu_monty_cuda::Error) -> EngineError {
    EngineError(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{engine, CpuEngine, EngineChoice, Twist};
    use crate::realise::{prepare, Curves};
    use dashu_int::IBig;

    /// The GPU the tests run on: only with `DASHU_ECPP_TEST_GPU=1`, and
    /// then the number of `DASHU_ECPP_TEST_DEVICE` (0 by default); `None`,
    /// and a note, without the variable.
    fn gpu() -> Option<GpuEngine> {
        if std::env::var_os("DASHU_ECPP_TEST_GPU").is_none() {
            eprintln!("GPU engine tests skipped: set DASHU_ECPP_TEST_GPU=1 to run them");
            return None;
        }
        let ordinal: usize = std::env::var("DASHU_ECPP_TEST_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        Some(GpuEngine::new(ordinal).expect("open the GPU"))
    }

    /// The levels of the chains of primes of the sizes, as the engine sees
    /// them: (n, m, q, the base curves of the level with their twists).
    fn chains(sizes: &[usize], seed: u64) -> Vec<(UBig, UBig, UBig, Vec<Curves>)> {
        let mut rng = Rng::from_seed(seed);
        let mut out = Vec::new();
        for &bits in sizes {
            let n = crate::point::tests::prime(&mut rng, bits);
            let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::ProveOptions::default().params, None);
            let mut descent = crate::downrun::Descent::new(&n, &pool, tdivexp, 1, crate::params::MAX_TRIES, &crate::engine::CpuEngine);
            descent.continue_from_last().expect("a chain");
            let class = pool.class();
            for level in &descent.levels {
                let candidate = level.candidate.as_ref().expect("a settled level");
                let disc = &pool.data().discs[candidate.disc];
                let curves = prepare(&level.n, disc, candidate, class, &mut rng).expect("curves");
                out.push((level.n.clone(), candidate.m.clone(), candidate.q.clone(), curves));
            }
        }
        out
    }

    /// A job for every base curve of the levels.
    fn jobs_of(levels: &[(UBig, UBig, UBig, Vec<Curves>)]) -> Vec<PointJob<'_>> {
        levels
            .iter()
            .flat_map(|(n, m, q, curves)| {
                curves.iter().map(move |curve| PointJob { modulus: n, twists: curve.twists.clone(), m, q })
            })
            .collect()
    }

    /// What the CPU engine says of every job.
    fn cpu_outcomes(jobs: &[PointJob<'_>]) -> Vec<PointOutcome> {
        jobs.iter().map(|job| CpuEngine.check_order(job, &mut Rng::from_seed(1)).expect("the CPU engine")).collect()
    }

    #[test]
    fn the_shapes_of_the_ladders() {
        // at most five limbs to a thread while 32 threads have ladders
        assert_eq!(ladder_shape(100), Some(Shape::new(1, 4)));
        assert_eq!(ladder_shape(1024), Some(Shape::new(8, 5)));
        assert_eq!(ladder_shape(2048), Some(Shape::new(16, 5)));
        assert_eq!(ladder_shape(4096), Some(Shape::new(32, 5)));
        assert_eq!(ladder_shape(8192), Some(Shape::new(32, 9)));
        // beyond: the shapes of suggest_ladder, which have ladders
        for &bits in &[16384, 24572] {
            assert_eq!(schoolbook_ladder_shape(bits), shape::suggest_ladder(bits));
        }
        assert_eq!(ladder_shape(shape::max_bits() + 1), None);
    }

    /// The ladders of a size the transform family holds are its, and the
    /// powers where its wave is the cheaper one.
    #[test]
    fn the_shapes_of_the_transform_family() {
        assert_eq!(ladder_shape(NMUL_MIN_BITS - 1), schoolbook_ladder_shape(NMUL_MIN_BITS - 1));
        for &bits in &[NMUL_MIN_BITS, 24572, 81884] {
            let shape = ladder_shape(bits).expect("a shape");
            assert_eq!(Some(shape), shape::suggest_nmul(bits), "{bits} bits");
            assert!(shape::has_ladders(shape) && shape.max_bits() >= bits, "{bits} bits: {shape}");
        }
        // The powers: the family's where its wave is the cheaper one.  From
        // 16384 bits a few instances are; a wave of 192 at 16384 (within a
        // few per cent) and from 24572 bits on; between, the transform is
        // 2048 digits long and the schoolbook kernel is the cheaper.
        assert_eq!(pow_shape(NMUL_MIN_BITS, 64), shape::suggest_nmul(NMUL_MIN_BITS));
        assert_eq!(pow_shape(NMUL_MIN_BITS - 1, 64), shape::suggest_pow(NMUL_MIN_BITS - 1));
        assert_eq!(pow_shape(16384, 192), shape::suggest_nmul(16384));
        assert_eq!(pow_shape(20000, 192), shape::suggest_nmul(20000));
        assert_eq!(pow_shape(22488, 192), shape::suggest(22488));
        assert_eq!(pow_shape(22488, 64), shape::suggest_nmul(22488));
        assert_eq!(pow_shape(24572, 192), shape::suggest_nmul(24572));
        assert_eq!(pow_shape(81884, 300), shape::suggest_nmul(81884));
        // everything the family does not hold: as before
        assert_eq!(pow_shape(1000, 192), shape::suggest_pow(1000));
        assert_eq!(pow_shape(90000, 64), shape::suggest(90000));
        // the kernel of the family: the same for one instance and for 64,
        // 1.35 times that for 192 at LG 10 and 1.77 at LG 11, and at LG 12
        // twice the time for 93 as for 64 (two rings of 92)
        let kernel = |count: usize, bits: usize| nmul_ms(count, pow_shape(bits, count).expect("a shape"));
        let close = |a: f64, b: f64| (a - b).abs() < 1e-6 * b.abs().max(1.0);
        assert!(close(kernel(1, 20480), kernel(64, 20480)));
        assert!(close(kernel(192, 20480), 1.35 * kernel(64, 20480)));
        assert!(close(kernel(192, 32768), 1.77 * kernel(64, 32768)));
        assert!(close(kernel(93, 49152), 2.0 * kernel(64, 49152)));
    }

    /// The Miller–Rabin rounds on the GPU are the CPU's: on primes, on
    /// products of two primes and on the Mersenne numbers, which all pass
    /// the round.  `force_powers` puts every batch on the GPU, whatever the
    /// model says of its cost.
    #[test]
    fn the_miller_rabin_rounds_are_the_cpu_s() {
        let Some(mut gpu) = gpu() else { return };
        gpu.force_powers = true;
        let mut rng = Rng::from_seed(71);
        for &bits in &[64usize, 128, 300, 700, 1500] {
            let mut ns: Vec<UBig> = (0..40)
                .map(|i| match i % 3 {
                    // a prime, a product of two, and one of a large prime factor
                    0 => crate::point::tests::prime(&mut rng, bits),
                    1 => crate::point::tests::prime(&mut rng, bits / 2) * crate::point::tests::prime(&mut rng, bits - bits / 2),
                    _ => (crate::point::tests::prime(&mut rng, bits / 2) * rng.next_below(&(UBig::from(1u8) << (bits - bits / 2)))) | UBig::from(1u8),
                })
                .collect();
            ns.push(UBig::from(2u8).pow(127) - UBig::ONE);
            ns.push(UBig::from(2u8).pow(131) - UBig::ONE);
            let refs: Vec<&UBig> = ns.iter().collect();
            let expected = CpuEngine.probable_to_base_2(&refs, 3);
            assert_eq!(gpu.probable_to_base_2(&refs, 3), expected, "{bits} bits");
            assert!(expected.iter().filter(|p| **p).count() >= 5, "some probable primes at {bits} bits");
        }
    }

    /// An odd number of `bits` bits, every 23rd a multiple of one of the
    /// factors of B^D - 1, which the transform family cannot compute with.
    fn odd_composites(rng: &mut Rng, bits: usize, count: usize) -> Vec<UBig> {
        let top = UBig::ONE << (bits - 1);
        (0..count)
            .map(|i| {
                let n = (rng.next_below(&top) << 1usize) | &top | UBig::from(1u8);
                match [3u32, 5, 17, 257].get(i / 23).filter(|_| i % 23 == 0) {
                    Some(&f) => &n * f,
                    None => n,
                }
            })
            .collect()
    }

    /// The Miller–Rabin rounds of the transform family are the CPU's, on
    /// odd composites of 16384 bits (a small batch: the family only below
    /// 20480 bits) and of 20480 bits (one past a wave of 64).  The host
    /// takes the ones with a factor of B^D - 1, with the CPU's answers.
    #[test]
    fn the_transform_family_agrees_with_the_cpu() {
        let Some(mut gpu) = gpu() else { return };
        gpu.force_powers = true;
        let mut rng = Rng::from_seed(77);
        for (bits, count) in [(16384, 60), (20480, 66)] {
            let ns = odd_composites(&mut rng, bits, count);
            assert_eq!(pow_shape(ns[0].bit_len(), count), shape::suggest_nmul(ns[0].bit_len()), "{bits} bits");
            let refs: Vec<&UBig> = ns.iter().collect();
            let expected = CpuEngine.probable_to_base_2(&refs, 24);
            assert!(expected.iter().all(|&p| !p), "odd numbers are not probable primes");
            assert_eq!(gpu.probable_to_base_2(&refs, 24), expected, "{bits} bits");
        }
    }

    /// The powers of the transform family are the host's over its waves:
    /// 130 moduli of 20480 bits in one ring, and 93 of 49152 bits, one more
    /// than a ring of the longest transform holds, with short exponents (a
    /// Miller–Rabin round of that size is half a minute on a core).
    #[test]
    fn the_waves_of_the_transform_family() {
        let Some(mut gpu) = gpu() else { return };
        gpu.force_powers = true;
        let mut rng = Rng::from_seed(79);
        for bits in [20480, 49152] {
            let count = if bits == 20480 { 130 } else { 93 };
            let ns = odd_composites(&mut rng, bits, count);
            assert_eq!(pow_shape(ns[0].bit_len(), count), shape::suggest_nmul(ns[0].bit_len()), "{bits} bits");
            assert!(ns.iter().any(|n| !shape::suggest_nmul(bits).expect("a shape").nmul_coprime(n)), "one the family cannot take");
            let exps: Vec<UBig> = ns.iter().map(|_| (rng.next_below(&(UBig::ONE << 200)) << 1usize) | UBig::ONE).collect();
            let got = gpu.powers(&ns, &vec![UBig::from(2u8); count], &exps).expect("the GPU engine");
            let expected: Vec<UBig> = ns.iter().zip(&exps).map(|(n, e)| host::pow_mod(&UBig::from(2u8), e, n)).collect();
            assert_eq!(got, expected, "{bits} bits");
        }
    }

    /// The square roots on the GPU are the CPU's, for every shape of the
    /// modulus (the closed form, the candidate and the ladder) and for a
    /// composite one; each root squares to its value.
    #[test]
    fn the_square_roots_are_the_cpu_s() {
        let Some(mut gpu) = gpu() else { return };
        gpu.force_powers = true;
        let mut rng = Rng::from_seed(73);
        for &bits in &[70usize, 130, 400, 1024] {
            for shape in 0..4usize {
                let n = if shape == 3 {
                    crate::point::tests::prime(&mut rng, bits / 2) * crate::point::tests::prime(&mut rng, bits - bits / 2)
                } else {
                    let want = [1u64, 3, 5][shape];
                    loop {
                        let p = crate::point::tests::prime(&mut rng, bits);
                        if crate::scan::mod_small(&p, 8) == want {
                            break p;
                        }
                    }
                };
                // signed values of every residue, and the small ones
                let mut values: Vec<IBig> = (0..30)
                    .map(|i| {
                        let a = rng.next_below(&n);
                        if i % 2 == 0 { a.as_ibig().clone() } else { -a.as_ibig() }
                    })
                    .collect();
                values.extend([IBig::ZERO, IBig::ONE, (-IBig::ONE), IBig::from(2u8), IBig::from(4u8)]);
                let expected = CpuEngine.square_roots(&n, &values, 3);
                let got = gpu.square_roots(&n, &values, 3);
                for (i, (mine, expected)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(mine, expected, "{bits} bits, n = {n}, value {} at {i}", values[i]);
                }
                for (value, root) in values.iter().zip(&got) {
                    if let Some(root) = root {
                        // the root squares to the value, the signed one
                        let rest = value % n.as_ibig();
                        let squared = if rest < IBig::ZERO { rest + n.as_ibig() } else { rest }.unsigned_abs();
                        assert_eq!(root * root % &n, squared, "{bits} bits, n = {n}, value {value}");
                    }
                }
                // on a composite modulus only the values that are squares
                // modulo every factor have a root, and they are few
                let least = if shape == 3 { 1 } else { 8 };
                assert!(expected.iter().filter(|root| root.is_some()).count() >= least, "some roots: n = {n}");
            }
        }
    }

    /// A wave of `powers` is what the scan asks for: a thread's worth for
    /// the CPU engine, the wave of the GPU engine where the GPU wins.
    #[test]
    fn the_batches_of_the_two_engines() {
        assert_eq!(CpuEngine.power_batch(100, 5000, 24), 24);
        let Some(gpu) = gpu() else { return };
        // 24 cofactors of 1000 bits: one round on the host is cheaper
        assert_eq!(gpu.power_batch(24, 1000, 24), 24);
        // 300 of 5000 bits: a wave, cut by the wave the kernel takes
        let batch = gpu.power_batch(300, 5000, 24);
        assert_eq!(batch, 300, "{batch}");
        assert_eq!(gpu.power_batch(300, 24000, 24), 300);
        // a level's whole batch of 851 cofactors of 22551 bits, and 2000 of
        // 32768, cut to the wave the transform family's kernel takes; the
        // scan stops at the first probable prime, so a wave is what the GPU
        // is charged for, and the bigger wave amortises its cost over the
        // deeper hits of the big sizes (whole descents: 384 against 192 at
        // 16384 and 18500 bits, PERF.md 9)
        assert_eq!(gpu.power_batch(851, 22551, 24), 384);
        assert_eq!(gpu.power_batch(2000, 32768, 24), 384);
    }

    /// The schoolbook kernel's capacity by size, and the waves it cuts a
    /// long batch into: cert52's square roots (930 roots of 47572 bits) ran
    /// two schoolbook waves there where the transform family takes 11
    /// rings, and the one-modulus batch rides the family now.
    #[test]
    fn the_schoolbook_capacity_by_size() {
        assert_eq!(schoolbook_capacity(5000), 4416);
        assert_eq!(schoolbook_capacity(16384), 1472);
        // the transform family's sizes: 64 threads to 43004 bits, 128 above
        assert_eq!(schoolbook_capacity(43008), 736);
        assert_eq!(schoolbook_capacity(47572), 552);
        assert_eq!(schoolbook_capacity(60000), 460);
        assert_eq!(schoolbook_capacity(98200), 276);
        assert_eq!(schoolbook_waves(931, 47572), 2.0);
        assert_eq!(schoolbook_waves(384, 47572), 1.0);
        let shape = shape_of_one_modulus(47572, 931).expect("a shape");
        assert_eq!(shape.family(), Some(shape::Family::Nmul));
    }

    #[test]
    fn the_outcomes_are_the_cpu_s() {
        let Some(gpu) = gpu() else { return };
        // the steps of real chains, from 200 to 1000 bits: both twists found
        // and not, the first and the second, and levels with several base curves
        let levels = chains(&[200, 330, 512, 1000], 5);
        let jobs = jobs_of(&levels);
        let expected = cpu_outcomes(&jobs);
        let mut rngs: Vec<Rng> = jobs.iter().map(|_| Rng::from_seed(1)).collect();
        let got = gpu.check_orders(&jobs, &mut rngs).expect("the GPU engine");
        assert_eq!(got, expected);
        assert!(got.iter().any(|outcome| matches!(outcome, PointOutcome::Found(0))));
        assert!(got.iter().any(|outcome| matches!(outcome, PointOutcome::Found(1))));
        assert!(got.iter().any(|outcome| matches!(outcome, PointOutcome::WrongOrder)));
        assert!(levels.iter().any(|(_, _, _, curves)| curves.len() > 1), "a level of several base curves");
        // one ring a twist: every modulus its own ring, and the outcomes again
        let got = gpu.check(&jobs, Some(1)).expect("the GPU engine");
        assert_eq!(got, expected);
    }

    #[test]
    fn degenerate_twists() {
        let Some(gpu) = gpu() else { return };
        let mut rng = Rng::from_seed(11);
        let n = crate::point::tests::prime(&mut rng, 300);
        // the abscissa t with a = 0 and b = -t^3: l = 0, so there is no point
        let t = rng.next_below(&n);
        let b = &n - &t * &t % &n * &t % &n;
        let (m, q) = (&n + UBig::from(2u8), &n + UBig::from(2u8));
        let curve = crate::cert::Curve::Ab { a: IBig::ZERO, b: b.as_ibig().clone() };
        let l0 = vec![Twist { a: IBig::ZERO, b: b.as_ibig().clone(), t: t.clone() }];
        // with that twist alone the order is not m
        let levels: Vec<(UBig, UBig, UBig, Vec<Curves>)> = vec![(n.clone(), m.clone(), q.clone(), vec![Curves { a: IBig::ZERO, b: b.as_ibig().clone(), curve, twists: l0 }])];
        let jobs = jobs_of(&levels);
        let expected = cpu_outcomes(&jobs);
        assert_eq!(expected, vec![PointOutcome::WrongOrder]);
        assert_eq!(gpu.check_orders(&jobs, &mut [Rng::from_seed(1)]).expect("the GPU engine"), expected);

        // a composite modulus: a level's step times a prime, so that it holds
        // modulo the level's number only; no engine may find the order
        let (n, m, q, curves) = chains(&[400], 3).into_iter().next().expect("a level");
        let r = crate::point::tests::prime(&mut rng, 150);
        let composite = &n * &r;
        let levels = [(composite, m, q, curves)];
        let jobs = jobs_of(&levels);
        for outcome in cpu_outcomes(&jobs) {
            assert!(matches!(outcome, PointOutcome::Composite(_)), "the CPU engine: {outcome:?}");
        }
        let got = gpu.check_orders(&jobs, &mut vec![Rng::from_seed(1); jobs.len()]).expect("the GPU engine");
        for outcome in got {
            assert!(matches!(outcome, PointOutcome::Composite(_)), "the GPU engine: {outcome:?}");
        }
    }

    #[test]
    fn auto_takes_the_gpu_from_its_size_on() {
        let Some(_) = gpu() else { return };
        assert!(engine(&EngineChoice::Auto, super::super::AUTO_GPU_BITS).expect("an engine").batches());
        assert!(engine(&EngineChoice::Gpu { ordinal: 0 }, 1024).expect("the GPU").batches());
        assert!(!engine(&EngineChoice::Auto, 1024).expect("an engine").batches());
        assert!(!engine(&EngineChoice::Cpu, 65536).expect("the CPU").batches());
        assert_eq!(GpuEngine::new(0).expect("the GPU").name().expect("a name"), GpuEngine::new(0).expect("the GPU").name().expect("a name"));
    }

    /// The verification of a real certificate rides the engine's batches of
    /// order checks, and says what the host's verification says -- a step
    /// the engine cannot give a verdict for included (a tampered abscissa
    /// passes the certificate's arithmetic and fails the order check).
    #[test]
    fn the_verify_rides_the_batches() {
        let Some(gpu) = gpu() else { return };
        let device = std::env::var("DASHU_ECPP_TEST_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut rng = Rng::from_seed(41);
        let n = crate::point::tests::prime(&mut rng, 512);
        let mut options = crate::ProveOptions::default();
        options.engine = EngineChoice::Gpu { ordinal: device };
        options.threads = Some(8);
        let (certificate, _) = crate::prove_with_stats(&n, &options).expect("a proof");
        assert!(certificate.steps.len() >= 16, "{} steps", certificate.steps.len());
        let on_step = |_: &crate::verify::StepTiming, _: usize, _: usize| {};
        assert!(crate::verify::verify_timed(&n, &certificate, 8).0.is_ok());
        assert!(crate::verify::verify_timed_in(&n, &certificate, 8, Some(&gpu), &on_step).0.is_ok());
        // a tampered cofactor: the certificate's arithmetic says no
        let mut bad = certificate.clone();
        match &mut bad.steps[2] {
            crate::cert::Step::Ec { s, .. } => *s *= UBig::from(2u8),
            _ => unreachable!("an elliptic-curve chain"),
        }
        assert!(crate::verify::verify_timed(&n, &bad, 8).0.is_err());
        assert!(crate::verify::verify_timed_in(&n, &bad, 8, Some(&gpu), &on_step).0.is_err());
        // a tampered trace: the order is no longer a multiple of S, and the
        // certificate's arithmetic says no on both engines.  (The abscissa t
        // is free -- tampering it mostly produces still-valid certificates,
        // the twist by the new l being the certified class or its partner
        // -- so it makes no test.)
        let mut bad = certificate.clone();
        match &mut bad.steps[2] {
            crate::cert::Step::Ec { w, .. } => *w += IBig::ONE,
            _ => unreachable!("an elliptic-curve chain"),
        }
        assert!(crate::verify::verify_timed(&n, &bad, 8).0.is_err());
        assert!(crate::verify::verify_timed_in(&n, &bad, 8, Some(&gpu), &on_step).0.is_err());
    }
}
