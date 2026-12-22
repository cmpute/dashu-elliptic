//! Class polynomials: the data that depends on the discriminant only, and
//! their roots modulo n.

mod genus;
mod hilbert;
pub(crate) mod kummer;
pub(crate) mod numeric;
mod store;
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

/// The precision for the numerics of the class field tower when it is built
/// with the Kummer data of its levels: [`tower_precision`], unless the
/// numerators of the data are taller than the class polynomial
/// ([`tower::kummer_precision`]).
pub(crate) fn kummer_precision(d: i64, h: u32, prec: usize, weber: bool) -> usize {
    tower::kummer_precision(d, h as usize, prec, weber)
}

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use dashu_base::BitTest as _;
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, UBig};

use crate::disc::{self, Disc};
use crate::poly::{self, roots::RootError};
use dashu_quadratic::reduced_forms;
use crate::rng::Rng;
use store::{Decoder, Encoder};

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
    /// The levels of the towers that were descended through their Kummer
    /// data, in F_n and in F_(n^2).
    kummer: AtomicUsize,
    /// The directory where the class data are kept between the proofs
    /// ([`store`]), when the proof has one.
    store: Option<store::Store>,
    /// What the cache was found to hold, per discriminant: the bits
    /// ([`file_bits`]) of the files there are, and those of the kinds asked
    /// for and not there, shifted by [`ABSENT_SHIFT`]; the directory is
    /// asked once.
    kept: Mutex<HashMap<i64, u8>>,
}

/// The bit of the kind and the flags of a file of the cache among those
/// of its discriminant: one per kind, two for the towers.
fn file_bits(kind: u8, flags: u8) -> u8 {
    match kind {
        store::HILBERT => 1,
        store::TOWER => if flags & store::WITH_KUMMER != 0 { 4 } else { 2 },
        _ => 8,
    }
}

/// The shift of [`file_bits`] in the bit of a kind that was asked for and
/// is not there.
const ABSENT_SHIFT: u32 = 4;

/// The bits of the files of `kind` there can be: both kinds of tower.
fn present_bits(kind: u8) -> u8 {
    match kind {
        store::HILBERT => 1,
        store::TOWER => 2 | 4,
        _ => 8,
    }
}

/// The bit of a file of `kind` asked for and not there.
fn absent_bit(kind: u8) -> u8 {
    file_bits(kind, store::WITH_KUMMER) << ABSENT_SHIFT
}

/// Makes the cache directory `dir`, and checks that it takes files: what
/// could not be kept later would only be missed.
pub(crate) fn prepare_cache(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let probe = dir.join(format!(".probe-{}", std::process::id()));
    std::fs::write(&probe, b"")?;
    std::fs::remove_file(probe)
}

/// The entry of `cache` for `key`, created if there is none yet.
fn entry<T>(cache: &Cache<T>, key: i64) -> Shared<T> {
    cache.lock().expect("not poisoned").entry(key).or_insert_with(|| Arc::new(OnceLock::new())).clone()
}

impl ClassData {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The class data, kept in the directory `dir` between the proofs and
    /// taken from there when they are ([`store`]).
    pub(crate) fn with_cache(dir: &Path) -> Self {
        Self { store: Some(store::Store::new(dir)), ..Self::default() }
    }

    /// Data of the cache: the `decode` of the data of the file of `kind`
    /// for the discriminant `d`, which must use all of them.
    fn cached<T>(&self, kind: u8, d: i64, decode: impl FnOnce(&mut Decoder<'_>) -> Option<T>) -> Option<T> {
        let (_, data) = self.store.as_ref()?.load(kind, d)?;
        let mut decoder = Decoder::new(&data);
        let value = decode(&mut decoder)?;
        decoder.is_empty().then_some(value)
    }

    /// Keeps the data of `kind` for the discriminant `d` in the cache.
    fn keep(&self, kind: u8, d: i64, flags: u8, encode: impl FnOnce(&mut Encoder)) {
        if let Some(store) = &self.store {
            let mut encoder = Encoder::new();
            encode(&mut encoder);
            store.save(kind, d, flags, &encoder.finish());
            let mut kept = self.kept.lock().expect("not poisoned");
            let known = kept.entry(d).or_insert(0);
            *known = (*known & !absent_bit(kind)) | file_bits(kind, flags);
        }
    }

    /// The flags of the file of `kind` for the discriminant `d` in the
    /// cache, `None` when there is none.  The directory is asked once for
    /// each: the scan asks before every batch.
    fn kept(&self, kind: u8, d: i64) -> Option<u8> {
        let mut kept = self.kept.lock().expect("not poisoned");
        let bits = kept.get(&d).copied().unwrap_or(0);
        if bits & present_bits(kind) != 0 {
            return Some(if kind == store::TOWER && bits & file_bits(store::TOWER, store::WITH_KUMMER) != 0 { store::WITH_KUMMER } else { 0 });
        }
        if bits & absent_bit(kind) != 0 {
            return None;
        }
        let Some(store) = &self.store else {
            return None;
        };
        let Some(flags) = store.flags(kind, d) else {
            *kept.entry(d).or_insert(0) |= absent_bit(kind);
            return None;
        };
        *kept.entry(d).or_insert(0) |= file_bits(kind, flags);
        Some(flags)
    }

    /// H_D, ascending; `None` when its coefficients could not be identified.
    pub(crate) fn hilbert(&self, d: i64) -> Option<Arc<Vec<IBig>>> {
        entry(&self.hilbert, d)
            .get_or_init(|| {
                // H_D is monic of degree h
                let cached = self
                    .cached(store::HILBERT, d, |data| data.take_ints())
                    .filter(|poly| poly.len() == reduced_forms(d).len() + 1 && poly.last().is_some_and(IBig::is_one));
                let poly = match cached {
                    Some(poly) => poly,
                    None => {
                        let poly = hilbert::hilbert(d, &reduced_forms(d))?;
                        self.keep(store::HILBERT, d, 0, |out| out.put_ints(&poly));
                        poly
                    }
                };
                Some(Arc::new(poly))
            })
            .clone()
    }

    /// The class field tower of the fundamental discriminant `d`, built
    /// with the Kummer data of its levels when `kummer`; `None` when it could
    /// not be built.  A tower with the data serves every request; one built
    /// without them, for a smaller n, is built again when a larger n asks.
    pub(crate) fn tower(&self, d: i64, kummer: bool) -> Option<Arc<tower::Tower>> {
        let shared = entry(&self.towers, d);
        let built = shared
            .get_or_init(|| {
                // the tower of the cache serves when it has the Kummer data that are asked for
                let cached = self
                    .store
                    .as_ref()
                    .and_then(|store| store.load(store::TOWER, d))
                    .and_then(|(flags, data)| tower::Tower::decode(d, flags & store::WITH_KUMMER != 0, &mut Decoder::new(&data)))
                    .filter(|tower| !kummer || tower.with_kummer());
                let tower = match cached {
                    Some(tower) => Some(tower),
                    None => {
                        let tower = tower::Tower::new(d, kummer);
                        if let Some(built) = &tower {
                            self.keep_tower(d, built);
                        }
                        tower
                    }
                };
                tower.map(Arc::new)
            })
            .clone();
        match built {
            Some(tower) if !kummer || tower.with_kummer() => Some(tower),
            Some(old) => self.rebuild(d, &shared, old),
            None => None,
        }
    }

    /// Builds the tower of `d` again, with the Kummer data, in place of the
    /// tower `old` that was built without them: the entry `shared` is
    /// replaced, unless another thread replaced it meanwhile.
    fn rebuild(&self, d: i64, shared: &Shared<tower::Tower>, old: Arc<tower::Tower>) -> Option<Arc<tower::Tower>> {
        let fresh = tower::Tower::new(d, true).map(Arc::new);
        let mut cache = self.towers.lock().expect("not poisoned");
        // entries are never removed
        let current = cache.get_mut(&d).expect("the entry is in the cache");
        if !Arc::ptr_eq(current, shared) {
            return current.get().cloned().flatten();
        }
        match fresh {
            Some(fresh) => {
                self.keep_tower(d, &fresh);
                *current = Arc::new(OnceLock::from(Some(fresh.clone())));
                Some(fresh)
            }
            // without the data there is no tower: the old one serves
            None => Some(old),
        }
    }

    /// Keeps the tower of `d` in the cache.
    fn keep_tower(&self, d: i64, tower: &tower::Tower) {
        let flags = if tower.with_kummer() { store::WITH_KUMMER } else { 0 };
        self.keep(store::TOWER, d, flags, |out| tower.encode(out));
    }

    /// How many levels of towers were descended through their Kummer data.
    pub(crate) fn kummer_descents(&self) -> usize {
        self.kummer.load(Ordering::Relaxed)
    }

    /// The genus data of the fundamental discriminant `d` = prod `pstar`;
    /// `None` when there is none (a single genus character) or its
    /// coefficients could not be identified.
    pub(crate) fn genus(&self, d: i64, pstar: &[i64]) -> Option<Arc<genus::Genus>> {
        entry(&self.genera, d)
            .get_or_init(|| {
                let cached = self.cached(store::GENUS, d, |data| genus::Genus::decode(d, data)).filter(|genus| genus.fits(pstar));
                let genus = match cached {
                    Some(genus) => genus,
                    None => {
                        let genus = genus::Genus::new(d, pstar)?;
                        self.keep(store::GENUS, d, 0, |out| genus.encode(out));
                        genus
                    }
                };
                Some(Arc::new(genus))
            })
            .clone()
    }

    /// What the cache holds of the tower of the discriminant `d`: `None`
    /// nothing, `Some(false)` its polynomials, `Some(true)` those with the
    /// Kummer data; in the memory or in the cache directory.
    pub(crate) fn tower_cached(&self, d: i64) -> Option<bool> {
        self.tower_in_memory(d).or_else(|| self.kept(store::TOWER, d).map(|flags| flags & store::WITH_KUMMER != 0))
    }

    /// [`Self::tower_cached`] for what the proof computed already: the scan
    /// asks it, so that what a proof chooses does not depend on the contents
    /// of the cache directory.
    pub(crate) fn tower_in_memory(&self, d: i64) -> Option<bool> {
        self.towers.lock().expect("not poisoned").get(&d).and_then(|entry| {
            entry.get().and_then(|tower| tower.as_ref()).map(|tower| tower.with_kummer())
        })
    }

    /// Whether the numerics of H_D are in the cache, or those of its factor
    /// over the genus field, which are the same values: the price of the
    /// steps without a tower is then the twists and the root findings.
    #[cfg(test)]
    pub(crate) fn hilbert_cached(&self, d: i64) -> bool {
        self.hilbert_in_memory(d) || self.kept(store::HILBERT, d).is_some() || self.kept(store::GENUS, d).is_some()
    }

    /// [`Self::hilbert_cached`] for what the proof computed already.
    pub(crate) fn hilbert_in_memory(&self, d: i64) -> bool {
        fn done<T>(cache: &Cache<T>, d: i64) -> bool {
            cache.lock().expect("not poisoned").get(&d).is_some_and(|entry| entry.get().is_some())
        }
        done(&self.hilbert, d) || done(&self.genera, d)
    }

    /// A root modulo the prime n, the modulus of `ring`, of the class
    /// polynomial of the discriminant `disc` of the pool: n splits completely
    /// in its ring class field, so a root is a j-invariant with CM by the
    /// discriminant.  `tower` is the discriminant of the class field tower to
    /// try first ([`crate::disc::step_tower`]); `pstar` are the genus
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
        // the certified ring: one primality test per step, every root finding
        // of it infallible
        let fp = poly::roots::fp_ring(ring).ok_or(RootError::NotInvertible)?;
        let d = disc.d;
        let n = ring.reduce(1u8).modulus();
        let nmodp2 = crate::classpoly::kummer::residues(&n);
        // the Kummer data pay from KUMMER_BITS on, only for a step whose n
        // is +-1 (mod p) at a level of degree p; those in the cache serve
        // whatever they cost
        let cached = tower.and_then(|tower| self.tower_cached(tower));
        let kummer = disc::kummer_used(disc, tower == Some(4 * d), n.bit_len(), Some(&nmodp2), cached);
        // the tower may fail for this n: it divides the discriminant of one of
        // its polynomials, or a coefficient was not identified
        if let Some(tower) = tower.and_then(|tower| self.tower(tower, kummer)) {
            let mut descents = tower::Descents::default();
            if let Ok(j) = tower.descend(&fp, rng, &mut descents) {
                self.kummer.fetch_add(descents.kummer + descents.kummer_f2, Ordering::Relaxed);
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
        poly::roots::root_of(&fp, &poly)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::UnsignedAbs as _;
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
            let forms = reduced_forms(d);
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
            let forms = reduced_forms(d);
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
            let forms = reduced_forms(d);
            let exact = precision(d, &forms);
            let estimated = hilbert_precision(d, forms.len() as u32, tower::lgh(&forms));
            assert!(exact >= estimated && exact - estimated <= 4 * forms.len() + 1, "D = {d}: {exact} vs {estimated}");
        }
    }

    #[test]
    fn a_tower_gets_the_kummer_data_on_demand() {
        // built without the data for a small n, again with them for a larger
        // one: the new tower replaces the old one
        let data = ClassData::new();
        let tower = data.tower(-119, false).unwrap();
        assert!(!tower.with_kummer());
        assert_eq!(data.tower_cached(-119), Some(false));
        let with = data.tower(-119, true).unwrap();
        assert!(with.with_kummer());
        assert_eq!(data.tower_cached(-119), Some(true));
        assert!(Arc::ptr_eq(&with, &data.tower(-119, false).unwrap()));
        // a tower built with the data serves every request
        let data = ClassData::new();
        let with = data.tower(-215, true).unwrap();
        assert!(Arc::ptr_eq(&with, &data.tower(-215, false).unwrap()));
        assert_eq!(data.tower_cached(-215), Some(true));
        assert_eq!(data.kummer_descents(), 0);
    }

    #[test]
    fn roots_through_kummer_data() {
        use dashu_int::monty::MontgomeryRepr;
        use crate::testutil::{evaluate, pstar, splitting_prime_of_size};

        // the class data build the tower with the Kummer data from KUMMER_BITS
        // on, and only for an n the data serve: a smaller n never does, nor
        // an n that is 2 (mod 5) at the level of degree 5 of -296
        let big = if cfg!(debug_assertions) { 400 } else { crate::params::KUMMER_BITS + 100 };
        for (d, bits, class, kummer) in [
            (-119i64, 150usize, (5u64, 1u64), false),
            (-119, big, (5, 1), big >= crate::params::KUMMER_BITS),
            (-296, big, (5, 2), false),
            (-1256, big, (13, 12), big >= crate::params::KUMMER_BITS),
            // p^2 dividing n + 1: in F_(n^2) all the same
            (-1256, big, (169, 168), big >= crate::params::KUMMER_BITS),
        ] {
            let disc = Disc::describe(d);
            let data = ClassData::new();
            let n = splitting_prime_of_size(d, bits, class.0, class.1);
            let ring = MontgomeryRepr::new(n);
            let pstar = pstar(d);
            let sqrts: Vec<_> = pstar.iter().map(|&p| ring.reduce(IBig::from(p)).sqrt().expect("a square modulo n")).collect();
            let expected = poly::monic_mod(&ring, &data.hilbert(d).unwrap()).unwrap();
            let mut rng = Rng::from_seed(9);
            for _ in 0..2 {
                let j = data.root(&ring, &disc, Some(d), &pstar, &sqrts, &mut rng).unwrap();
                assert!(evaluate(&ring, &expected, &ring.reduce(j)).is_zero(), "D = {d}");
            }
            assert_eq!(data.tower(d, false).unwrap().with_kummer(), kummer, "D = {d}, {bits} bits");
            // one Kummer descent per root when the data serve n
            assert_eq!(data.kummer_descents(), if kummer { 2 } else { 0 }, "D = {d}, {bits} bits");
        }

        // Odd D with D = 1 (mod 8), so v even: asked for, the Kummer data of
        // the tower of 4D are not algebraic integers; the step takes the
        // tower of D itself ([`disc::step_tower`]), which descends by them
        let d = -143;
        let disc = Disc::describe(d);
        let data = ClassData::new();
        let n = splitting_prime_of_size(d, big, 5, 1);
        let nmodp2 = crate::classpoly::kummer::residues(&n);
        let ring = MontgomeryRepr::new(n);
        let pstar = pstar(d);
        let sqrts: Vec<_> = pstar.iter().map(|&p| ring.reduce(IBig::from(p)).sqrt().expect("a square modulo n")).collect();
        let expected = poly::monic_mod(&ring, &data.hilbert(d).unwrap()).unwrap();
        let tower = disc::step_tower(&disc, true, big, Some(&nmodp2));
        assert_eq!(tower, Some(d));
        let mut rng = Rng::from_seed(9);
        let j = data.root(&ring, &disc, tower, &pstar, &sqrts, &mut rng).unwrap();
        assert!(evaluate(&ring, &expected, &ring.reduce(j)).is_zero());
        assert_eq!(data.kummer_descents(), 1);
        assert!(!data.tower(4 * d, true).unwrap().kummer_at(5));
        assert!(data.tower(d, true).unwrap().kummer_at(5));
    }

    #[test]
    fn too_little_precision_is_reported() {
        // at a fraction of the needed precision some coefficient is not identified
        for d in [-239i64, -30488] {
            let forms = reduced_forms(d);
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
        assert_eq!(data.tower(-55, false).unwrap().root(&ring, &mut rng), Err(RootError::NotInvertible));
        let j = data.root(&ring, &disc(-55, &pstar), Some(-55), &pstar, &sqrts, &mut rng).unwrap();
        let expected = poly::monic_mod(&ring, &data.hilbert(-55).unwrap()).unwrap();
        assert!(evaluate(&ring, &expected, &ring.reduce(j)).is_zero());
    }
    /// An empty directory for the cache of the test `name`.
    fn cache_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-cache-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// The tower as the cache keeps it.
    fn kept(tower: &tower::Tower) -> Vec<u8> {
        let mut encoder = Encoder::new();
        tower.encode(&mut encoder);
        encoder.finish()
    }

    #[test]
    fn the_cache_keeps_the_class_data() {
        use std::fs;

        let dir = cache_dir("kept");
        let fresh = ClassData::new();
        let expected = fresh.tower(-119, false).unwrap();
        // the tower is computed, kept, and taken from the cache by the next
        // proof, which counts on it before it asks
        assert_eq!(ClassData::with_cache(&dir).tower_cached(-119), None);
        let data = ClassData::with_cache(&dir);
        assert_eq!(kept(&data.tower(-119, false).unwrap()), kept(&expected));
        let data = ClassData::with_cache(&dir);
        assert_eq!(data.tower_cached(-119), Some(false));
        assert_eq!(kept(&data.tower(-119, false).unwrap()), kept(&expected));
        // built again with the Kummer data: the file is replaced, and serves
        // every request from then on
        let with = data.tower(-119, true).unwrap();
        assert!(with.with_kummer());
        let data = ClassData::with_cache(&dir);
        assert_eq!(data.tower_cached(-119), Some(true));
        assert_eq!(kept(&data.tower(-119, true).unwrap()), kept(&with));
        assert!(Arc::ptr_eq(&data.tower(-119, false).unwrap(), &data.tower(-119, true).unwrap()));
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        // a tower of the polynomials again (a damaged file): with the data
        // they replace it
        let data = ClassData::with_cache(&dir);
        assert_eq!(kept(&data.tower(-119, false).unwrap()), kept(&expected));
        assert_eq!(data.tower_cached(-119), Some(false));
        assert_eq!(kept(&data.tower(-119, true).unwrap()), kept(&with));
        // the tower of 4 D, which the odd D -23 goes through with an even v
        let of_4d = fresh.tower(-92, false).unwrap();
        let data = ClassData::with_cache(&dir);
        assert_eq!(kept(&data.tower(-92, false).unwrap()), kept(&of_4d));
        assert_eq!(ClassData::with_cache(&dir).tower_cached(-92), Some(false));
        // H_D and the genus data
        let data = ClassData::with_cache(&dir);
        assert!(!data.hilbert_cached(-239) && !data.hilbert_cached(-55));
        let expected = fresh.hilbert(-239).unwrap();
        assert_eq!(data.hilbert(-239).unwrap(), expected);
        let pstar = crate::testutil::pstar(-55);
        let mut encoded = Encoder::new();
        fresh.genus(-55, &pstar).unwrap().encode(&mut encoded);
        let mut decoded = Encoder::new();
        data.genus(-55, &pstar).unwrap().encode(&mut decoded);
        let encoded = encoded.finish();
        assert_eq!(decoded.finish(), encoded);
        let data = ClassData::with_cache(&dir);
        assert!(data.hilbert_cached(-239) && data.hilbert_cached(-55));
        assert_eq!(data.hilbert(-239).unwrap(), expected);
        let mut again = Encoder::new();
        data.genus(-55, &pstar).unwrap().encode(&mut again);
        assert_eq!(again.finish(), encoded);
        let mut files: Vec<_> = fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().file_name()).collect();
        files.sort();
        assert_eq!(files, ["genus-m55.ecpp", "hilbert-m239.ecpp", "tower-m119.ecpp", "tower-m92.ecpp"].map(std::path::PathBuf::from));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn damaged_files_are_computed_again() {
        use std::fs;

        let dir = cache_dir("damaged");
        let expected = kept(&ClassData::new().tower(-119, false).unwrap());
        let path = dir.join("tower-m119.ecpp");
        ClassData::with_cache(&dir).tower(-119, false).unwrap();
        let whole = fs::read(&path).unwrap();
        let checks = |damaged: &[u8]| {
            fs::write(&path, damaged).unwrap();
            let data = ClassData::with_cache(&dir);
            assert_eq!(kept(&data.tower(-119, false).unwrap()), expected);
            // and kept again, whole
            assert_eq!(fs::read(&path).unwrap(), whole);
        };
        // truncated, with a byte changed in the data, and of other versions
        checks(&whole[..whole.len() - 5]);
        let mut changed = whole.clone();
        let at = changed.len() - 9;
        changed[at] ^= 1;
        checks(&changed);
        for at in [4, 5, 7] {
            let mut other = whole.clone();
            other[at] ^= 0x80;
            checks(&other);
        }
        // the data of another file with a right checksum: not those of the
        // tower of -119, or not a tower
        fs::copy(&path, dir.join("tower-m215.ecpp")).unwrap();
        let mut other = whole.clone();
        other[4] = store::HILBERT;
        store::Store::new(&dir).save(store::TOWER, -119, 0, &other);
        checks(&whole);
        store::Store::new(&dir).save(store::TOWER, -119, store::WITH_KUMMER, b"not a tower");
        let data = ClassData::with_cache(&dir);
        // the header is whole: the scan counts on the data
        assert_eq!(data.tower_cached(-119), Some(true));
        let tower = data.tower(-119, true).unwrap();
        assert_eq!(kept(&data.tower(-119, false).unwrap()), kept(&tower));
        assert!(tower.with_kummer());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_cache_directory_is_made_and_checked() {
        use std::fs;

        let root = cache_dir("directory");
        let dir = root.join("deep");
        prepare_cache(&dir).unwrap();
        assert!(dir.is_dir());
        // the probe file is gone, and a directory that exists serves again
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        prepare_cache(&dir).unwrap();
        // a file where the directory should be, or under one
        let file = root.join("file");
        fs::write(&file, b"").unwrap();
        assert!(prepare_cache(&file).is_err());
        assert!(prepare_cache(&file.join("deep")).is_err());
        fs::remove_dir_all(&root).unwrap();
    }
}
