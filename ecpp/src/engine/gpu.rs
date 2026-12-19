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

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use dashu_base::BitTest as _;
use dashu_int::monty::MontgomeryRepr;
use dashu_int::UBig;
use dashu_monty_cuda::{host, shape, CudaStream, Device, LadderInput, MontgomeryRing, Scalar, Shape};

use super::{Engine, PointJob, PointOutcome};
use crate::engine::EngineError;
use crate::rng::Rng;

/// The GPUs opened so far, by ordinal: opening one starts the CUDA driver,
/// which takes longer than all the checks of a small proof, and the kernels
/// a device has loaded stay loaded while it lives.
static DEVICES: OnceLock<Mutex<HashMap<usize, Arc<Device>>>> = OnceLock::new();

/// The engine of one GPU.
#[derive(Debug)]
pub struct GpuEngine {
    device: Arc<Device>,
    stream: Arc<CudaStream>,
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
        Ok(Self { device, stream })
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
            let shape = ladder_shape(bits).ok_or_else(|| EngineError(format!("no shape with ladders holds a modulus of {bits} bits")))?;
            let probe = self.device.ring(instances[order[at]].modulus.clone(), Some(shape)).map_err(gpu_error)?;
            let wave = match wave {
                Some(wave) => wave,
                None => (probe.ladder_capacity().map_err(gpu_error)? / 4).max(1),
            };
            let end = (at + wave).max(1).min(order.len());
            let members = &order[at..end];
            let ring = if members.len() == 1 {
                probe
            } else {
                let moduli = members.iter().map(|&i| instances[i].modulus.clone()).collect::<Vec<_>>();
                self.device.ring_per_modulus(&moduli, Some(shape)).map_err(gpu_error)?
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

impl Engine for GpuEngine {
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
}

/// The shape of the ladders for a modulus of `bits` bits: one wave of a
/// small batch takes the latency of one ladder, which is shortest with
/// about five limbs to a thread (PLAN.md, the record of the GPU engine), so
/// the fewest threads that leave as many, up to 32; where that has no
/// ladders, the shape of [`shape::suggest_ladder`].
fn ladder_shape(bits: usize) -> Option<Shape> {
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
            let mut descent = crate::downrun::Descent::new(&n, &pool, tdivexp, 1, crate::params::MAX_TRIES);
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
        for &bits in &[16384, 32768, 65532] {
            let shape = ladder_shape(bits).expect("a shape");
            assert_eq!(Some(shape), shape::suggest_ladder(bits));
            assert!(shape::has_ladders(shape) && shape.max_bits() >= bits, "{bits} bits: {shape}");
        }
        assert_eq!(ladder_shape(shape::max_bits() + 1), None);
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
}
