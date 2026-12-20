//! The CPU engine: the verifier's arithmetic, the twists taken in turn.

use dashu_int::monty::MontgomeryRepr;

use super::{Engine, PointJob, PointOutcome};
use crate::error::EngineError;
use crate::point::{Curve, Order};
use crate::rng::Rng;

/// The engine of one thread: Jacobian coordinates, the twists in turn until
/// one has the order m.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuEngine;

impl Engine for CpuEngine {
    fn describe(&self) -> String {
        "cpu".to_string()
    }

    fn check_order(&self, job: &PointJob<'_>, _rng: &mut Rng) -> Result<PointOutcome, EngineError> {
        let n = job.modulus;
        let ring = MontgomeryRepr::new(n.clone());
        let cofactor = job.m / job.q;
        for (index, twist) in job.twists.iter().enumerate() {
            // the point (t l, l^2) on (a l^2, b l^3), l = t^3 + a t + b
            let a = ring.reduce(twist.a.clone());
            let b = ring.reduce(twist.b.clone());
            let t = ring.reduce(twist.t.clone());
            let l = &(t.sqr() * &t) + &(a.clone() * &t) + &b;
            if l.is_zero() {
                continue;
            }
            let l2 = l.sqr();
            let curve = Curve::new(&ring, &a * &l2);
            let point = curve.affine(&t * &l, l2);
            let mut acc = ring.reduce(1u8);
            match curve.has_order(&point, &cofactor, job.q, &mut acc) {
                Order::Right => return Ok(PointOutcome::Found(index)),
                // the order of this twist is not m: the next one
                Order::Cofactor | Order::Multiple => {}
                Order::NotInvertible(factor) => return Ok(PointOutcome::Composite(factor)),
            }
        }
        Ok(PointOutcome::WrongOrder)
    }
}
