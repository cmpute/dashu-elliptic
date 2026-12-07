//! Class polynomials: the data that depends on the discriminant only, and
//! their roots modulo n.

mod genus;
mod hilbert;
pub(crate) mod numeric;
mod tower;
mod weber;

/// The precision for the numerics of H_D, in bits, from the class number
/// `h` and the sum `lgh` of 1/a over the reduced forms: the height of H_D
/// and 64 guard bits.  The exact [`hilbert::precision`] is a few bits per
/// form above, which `precisions_of_the_cost_model` checks.
pub(crate) fn hilbert_precision(d: i64, _h: u32, lgh: f64) -> usize {
    tower::height(d, lgh).ceil() as usize + 64
}

/// The precision for the numerics of the class field tower of the
/// fundamental discriminant `d` of class number `h`, in bits, from the sum
/// `lgh` of 1/a over its reduced forms: the same as [`tower::precision`]
/// takes the forms for.
pub(crate) fn tower_precision(d: i64, h: u32, lgh: f64) -> usize {
    tower::precision(d, h as usize, lgh)
}

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, UBig};

use crate::disc::Disc;
use crate::poly::{self, roots::RootError};
use crate::qfb::reduced_forms;
use crate::rng::Rng;

/// The data of one discriminant, computed by the first thread that asks for it.
type Shared<T> = Arc<OnceLock<Option<Arc<T>>>>;
type Cache<T> = Mutex<HashMap<i64, Shared<T>>>;

/// The class data computed so far, shared by the threads of a proof.
///
/// A discriminant is computed once: the threads asking for it meanwhile wait
/// for that computation instead of starting their own.
#[derive(Default)]
pub(crate) struct ClassData {
    hilbert: Cache<Vec<IBig>>,
    towers: Cache<tower::Tower>,
    genera: Cache<genus::Genus>,
}

/// The entry of `cache` for `key`, created if there is none yet.
fn entry<T>(cache: &Cache<T>, key: i64) -> Shared<T> {
    cache.lock().expect("not poisoned").entry(key).or_insert_with(|| Arc::new(OnceLock::new())).clone()
}

impl ClassData {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// H_D, ascending; `None` when its coefficients could not be identified.
    pub(crate) fn hilbert(&self, d: i64) -> Option<Arc<Vec<IBig>>> {
        entry(&self.hilbert, d)
            .get_or_init(|| hilbert::hilbert(d, &reduced_forms(d)).map(Arc::new))
            .clone()
    }

    /// The class field tower of the fundamental discriminant `d`; `None`
    /// when it could not be built.
    pub(crate) fn tower(&self, d: i64) -> Option<Arc<tower::Tower>> {
        entry(&self.towers, d).get_or_init(|| tower::Tower::new(d).map(Arc::new)).clone()
    }

    /// The genus data of the fundamental discriminant `d` = prod `pstar`;
    /// `None` when there is none (a single genus character) or its
    /// coefficients could not be identified.
    pub(crate) fn genus(&self, d: i64, pstar: &[i64]) -> Option<Arc<genus::Genus>> {
        entry(&self.genera, d).get_or_init(|| genus::Genus::new(d, pstar).map(Arc::new)).clone()
    }

    /// Whether the numerics of the class polynomial data of `d` were
    /// computed already (the tower of 4 d included): the cost model then
    /// leaves them out, and the steps of a long proof prefer such
    /// discriminants.
    pub(crate) fn is_cached(&self, d: i64) -> bool {
        fn done<T>(cache: &Cache<T>, d: i64) -> bool {
            cache.lock().expect("not poisoned").get(&d).is_some_and(|entry| entry.get().is_some())
        }
        done(&self.hilbert, d) || done(&self.genera, d) || done(&self.towers, d) || done(&self.towers, 4 * d)
    }

    /// A root modulo the prime n, the modulus of `ring`, of the class
    /// polynomial of the discriminant `disc` of the pool: n splits completely
    /// in its ring class field, so a root is a j-invariant with CM by the
    /// discriminant.  `tower` is the discriminant of the class field tower to
    /// try first ([`crate::disc::use_tower`]); `pstar` are the genus
    /// characters of the discriminant and `sqrts` their square roots modulo n.
    ///
    /// The tower comes first, then the factor of H_D over the genus field
    /// when there are at least two genus characters, then H_D itself: by
    /// radicals up to degree 4, by random splitting beyond.
    pub(crate) fn root<'a>(
        &self,
        ring: &'a MontgomeryRepr,
        disc: &Disc,
        tower: Option<i64>,
        pstar: &[i64],
        sqrts: &[Montgomery<'a>],
        rng: &mut Rng,
    ) -> Result<UBig, RootError> {
        let d = disc.d;
        // the tower may fail for this n: it divides the discriminant of one of
        // its polynomials, or a coefficient was not identified
        if let Some(tower) = tower.and_then(|tower| self.tower(tower)) {
            if let Ok(j) = tower.root(ring, rng) {
                return Ok(j);
            }
        }
        let poly = match self.genus(d, pstar).and_then(|genus| genus.factor(ring, pstar, sqrts)) {
            Some(factor) => factor,
            None => {
                // H_D is much larger than the factor the step was priced at:
                // this candidate is given up on
                if pstar.len() > 1 && disc.h > 4 * disc.o + 8 {
                    return Err(RootError::TooExpensive);
                }
                let hilbert = self.hilbert(d).ok_or(RootError::NotFound)?;
                poly::monic_mod(ring, &hilbert).map_err(|_| RootError::NotInvertible)?
            }
        };
        poly::roots::poly_root(ring, &poly, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::{BitTest as _, UnsignedAbs as _};
    use hilbert::precision;

    /// The "D h c0 ... ch" lines of a tests/data file.
    fn polynomials(text: &str) -> Vec<(i64, Vec<IBig>)> {
        text.lines()
            .filter(|line| !line.starts_with('#') && !line.starts_with('\\') && !line.is_empty())
            .map(|line| {
                let mut numbers = line.split_whitespace();
                let d: i64 = numbers.next().unwrap().parse().unwrap();
                (d, numbers.skip(1).map(|c| c.parse().unwrap()).collect())
            })
            .collect()
    }

    /// Every polynomial equals PARI's; returns the number of coefficients.
    fn check(text: &str) -> usize {
        let data = ClassData::new();
        let mut coefficients = 0;
        for (d, expected) in polynomials(text) {
            let forms = crate::qfb::reduced_forms(d);
            assert_eq!(forms.len() + 1, expected.len(), "D = {d}");
            let found = data.hilbert(d).unwrap_or_else(|| panic!("D = {d}: coefficients not identified"));
            assert_eq!(*found, expected, "D = {d}");
            assert_eq!(*data.hilbert(d).unwrap(), expected, "D = {d}, from the cache");
            coefficients += expected.len();
        }
        coefficients
    }

    #[test]
    fn against_pari() {
        assert_eq!(check(include_str!("../../tests/data/hilbert-small.txt")), 1673);
    }

    #[test]
    fn against_pari_class_number_100() {
        assert_eq!(check(include_str!("../../tests/data/hilbert-30488.txt")), 101);
    }

    #[test]
    fn against_pari_class_number_230() {
        assert_eq!(check(include_str!("../../tests/data/hilbert-91544.txt")), 231);
    }

    #[test]
    #[ignore = "about a minute in a release build"]
    fn against_pari_class_number_500() {
        use crate::testutil::data;

        // read at run time: the polynomial is too large for git, and the test
        // has nothing to compare with while the file is missing
        let Some(text) = data("hilbert-509096.txt") else {
            return;
        };
        assert_eq!(check(&text), 501);
    }

    #[test]
    fn the_precision_bound() {
        // the bound is close to the height
        for d in [-23i64, -239, -1003, -30488] {
            let forms = crate::qfb::reduced_forms(d);
            let poly = ClassData::new().hilbert(d).unwrap();
            let height = poly.iter().map(|c| c.clone().unsigned_abs().bit_len()).max().unwrap();
            let bound = precision(d, &forms) - 64;
            assert!(bound >= height && bound <= height + 64, "D = {d}: height {height}, bound {bound}");
        }
    }

    #[test]
    fn precisions_of_the_cost_model() {
        // the height and the class number give the exact bound to a few bits
        // per form (the 2114.567 the bound adds to every exponential)
        for d in [-23i64, -239, -1003, -30488, -91448, -383980] {
            let forms = crate::qfb::reduced_forms(d);
            let exact = precision(d, &forms);
            let estimated = hilbert_precision(d, forms.len() as u32, tower::lgh(&forms));
            assert!(exact >= estimated && exact - estimated <= 4 * forms.len() + 1, "D = {d}: {exact} vs {estimated}");
        }
    }

    #[test]
    fn too_little_precision_is_reported() {
        // at a fraction of the needed precision some coefficient is not identified
        for d in [-239i64, -30488] {
            let forms = crate::qfb::reduced_forms(d);
            let low = precision(d, &forms) / 3;
            assert!(super::numeric::round_real(&hilbert::build(d, &forms, low)).is_none(), "D = {d}");
        }
    }

    #[test]
    fn roots_through_tower_genus_and_hilbert() {
        use dashu_int::monty::MontgomeryRepr;
        use crate::poly::roots::RootError;
        use crate::testutil::{evaluate, pstar, splitting_prime};

        // the entry of the pool for d: class number h and odd part o
        // the discriminant as the scan sees it, without the indices of its primes
        let disc = |d: i64, _: &[i64]| -> Disc { Disc::describe(d) };
        let data = ClassData::new();
        let mut rng = Rng::from_seed(7);
        // (D, the discriminant of the curves when the tower is used, the tower is asked for)
        for (d, curves, tower) in [
            (-119, -119, true),
            (-296, -296, true),
            // odd D with an even v: the tower of the order of conductor 2 gives curves with CM by that order
            (-23, -92, true),
            (-15, -15, false),
            (-20, -20, false),
            (-23, -23, false),
            (-239, -239, false),
            (-55, -55, true),
            (-55, -55, false),
        ] {
            let pstar = pstar(d);
            let disc = disc(d, &pstar);
            let ring = MontgomeryRepr::new(splitting_prime(curves, 2, 3));
            let sqrts: Vec<_> = pstar.iter().map(|&p| ring.reduce(IBig::from(p)).sqrt().expect("a square modulo n")).collect();
            let expected = poly::monic_mod(&ring, &data.hilbert(curves).unwrap()).unwrap();
            for _ in 0..3 {
                let j = data.root(&ring, &disc, tower.then_some(curves), &pstar, &sqrts, &mut rng).unwrap();
                assert!(evaluate(&ring, &expected, &ring.reduce(j)).is_zero(), "D = {d}");
            }
        }
        // 71 divides the discriminant of a polynomial of the tower of -55: the genus factor takes over
        let ring = MontgomeryRepr::new(UBig::from(71u8));
        let pstar = [5, -11];
        let sqrts: Vec<_> = pstar.iter().map(|&p| ring.reduce(IBig::from(p)).sqrt().unwrap()).collect();
        assert_eq!(data.tower(-55).unwrap().root(&ring, &mut rng), Err(RootError::NotInvertible));
        let j = data.root(&ring, &disc(-55, &pstar), Some(-55), &pstar, &sqrts, &mut rng).unwrap();
        let expected = poly::monic_mod(&ring, &data.hilbert(-55).unwrap()).unwrap();
        assert!(evaluate(&ring, &expected, &ring.reduce(j)).is_zero());
    }
}

