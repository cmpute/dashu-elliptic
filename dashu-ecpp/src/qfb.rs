//! Binary quadratic forms of negative discriminant: reduced forms,
//! reduction and composition (Cox, *Primes of the form x^2 + ny^2*), and the
//! composition series of the class group that the class field tower is built
//! on.
//!
//! The coefficients of a reduced form of discriminant D are below
//! sqrt(|D|/3), so `i64` is enough for every discriminant of the pool.

/// A form (a, b, c) = a x^2 + b x y + c y^2 of a negative discriminant
/// D = b^2 - 4ac, with a > 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Form {
    pub a: i64,
    pub b: i64,
    pub c: i64,
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// (g, x, y) with a x + b y = g = gcd(a, b), for a, b >= 0 not both zero.
fn xgcd(a: i64, b: i64) -> (i64, i64, i64) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1, 0);
    let (mut old_t, mut t) = (0, 1);
    while r != 0 {
        let q = old_r / r;
        (old_r, r) = (r, old_r - q * r);
        (old_s, s) = (s, old_s - q * s);
        (old_t, t) = (t, old_t - q * t);
    }
    (old_r, old_s, old_t)
}

/// The reduced form equivalent to (a, b, (b^2 - d) / (4a)).
pub fn reduce(a: i64, b: i64, d: i64) -> Form {
    let (mut a, mut b) = (a, b);
    loop {
        // b in (-a, a]
        b = (b + a - 1).rem_euclid(2 * a) - a + 1;
        let c = (b * b - d) / (4 * a);
        debug_assert_eq!((b * b - d) % (4 * a), 0, "({a}, {b}) is not a form of discriminant {d}");
        if a > c || (a == c && b < 0) {
            (a, b) = (c, -b);
        } else {
            return Form { a, b, c };
        }
    }
}

/// The reduced forms of the discriminant `d < 0`, sorted by (a, b); the
/// primitive ones only.  For a fundamental discriminant this is the class
/// group.
pub fn reduced_forms(d: i64) -> Vec<Form> {
    debug_assert!(d < 0 && (d % 4 == 0 || d % 4 == -3), "{d} is not a discriminant");
    let mut forms = Vec::new();
    let mut a = 1;
    while 3 * a * a <= -d {
        // b in (1 - a ..= a) with b^2 = d (mod 4)
        for b in 1 - a..=a {
            if (b - d) % 2 != 0 || (b * b - d) % (4 * a) != 0 {
                continue;
            }
            let c = (b * b - d) / (4 * a);
            // of the equivalent forms (a, a, c) and (a, -a, c), likewise (a, b, a) and (a, -b, a), one
            if c >= a && (b >= 0 || (b.abs() != a && c != a)) && gcd(gcd(a, b), c) == 1 {
                forms.push(Form { a, b, c });
            }
        }
        a += 1;
    }
    forms
}

impl Form {
    /// The principal form of the discriminant `d`.
    pub fn principal(d: i64) -> Form {
        reduce(1, d & 1, d)
    }

    /// The inverse class.
    pub fn inverse(self) -> Form {
        Form { a: self.a, b: -self.b, c: self.c }
    }

    /// The form of the class of self raised to the power `e` (the class is
    /// assumed to be finite: d is a fundamental discriminant).
    pub fn pow(self, e: u64, d: i64) -> Form {
        let mut result = Form::principal(d);
        let mut base = self;
        let mut e = e;
        while e > 0 {
            if e & 1 == 1 {
                result = compose(result, base, d);
            }
            e >>= 1;
            if e > 0 {
                base = compose(base, base, d);
            }
        }
        result
    }
}

/// The composition of two forms of the discriminant `d`, reduced.
pub fn compose(f: Form, g: Form, d: i64) -> Form {
    let Form { a: a1, b: b1, .. } = f;
    let Form { a: a2, b: b2, c: c2 } = g;
    // b1 = b2 (mod 2), by translating g if needed: (a, b, c) -> (a, b + 2a, a + b + c)
    let (a2, b2) = if (b1 - b2) % 2 != 0 { (a2, b2 + 2 * a2) } else { (a2, b2) };
    let _ = c2;
    // n = gcd(a1, a2, s) with s = (b1 + b2) / 2, and a1 u + a2 v + s w = n
    let s = (b1 + b2) / 2;
    let (g2, v, w) = xgcd(a2, s.abs());
    let w = if s < 0 { -w } else { w };
    let (n, u, x) = xgcd(a1, g2);
    let (v, w) = (v * x, w * x);
    debug_assert_eq!(a1 * u + a2 * v + s * w, n);
    let a = (a1 / n) * (a2 / n);
    let numer = a1 * b2 * u + a2 * b1 * v + (b1 * b2 + d) / 2 * w;
    debug_assert_eq!(numer % n, 0);
    reduce(a, numer / n, d)
}

/// The composition series of the class group of the fundamental discriminant
/// `d`, in the order the class field tower needs.
///
/// `forms` are the reduced forms.  Returns the classes in the order
/// `perm` (consecutive blocks of size |S_i| are cosets of the subgroups
/// 1 = S_0 < S_1 < ... < S_L = Cl of prime index) and the relative degrees
/// `degs` from the bottom of the tower up (so the product is h).
pub fn composition_series(forms: &[Form], d: i64) -> Option<(Vec<usize>, Vec<usize>)> {
    let h = forms.len();
    // the principal form
    let identity = (0..h).find(|&i| forms[i].a == 1)?;
    let mut perm = Vec::with_capacity(h);
    perm.push(identity);
    let mut in_subgroup = vec![false; h];
    in_subgroup[identity] = true;
    // degs from the top (S_1 first)
    let mut degs = Vec::new();
    let index_of = |form: Form| -> Option<usize> {
        forms.binary_search_by(|f| (f.a, f.b).cmp(&(form.a, form.b))).ok()
    };
    while perm.len() < h {
        // An element x outside the current subgroup S, of prime order p
        // modulo S, among the first few candidates: p the largest prime
        // factor of the order of x modulo S, so that the large primes are
        // the top levels of the tower and 2 and 3 the bottom.
        let mut best: Option<(usize, usize, usize)> = None; // (p, index, order)
        let mut candidates = 0;
        for cand in 0..h {
            if in_subgroup[cand] {
                continue;
            }
            candidates += 1;
            if candidates > 16 {
                break;
            }
            let x = forms[cand];
            let mut t = x;
            let mut order = 1;
            // t = x^order; order >= 2 since x is outside the subgroup
            loop {
                t = compose(t, x, d);
                order += 1;
                let i = index_of(t)?;
                if in_subgroup[i] {
                    break;
                }
                if order > h {
                    return None;
                }
            }
            let mut rest = order;
            let mut p = 1;
            for q in 2..=order {
                if rest % q == 0 {
                    p = q;
                    while rest % q == 0 {
                        rest /= q;
                    }
                }
            }
            if best.is_none_or(|(bp, _, _)| p > bp) {
                best = Some((p, cand, order));
            }
        }
        let (p, idx, order) = best?;
        // x^(order / p) has the order p modulo the subgroup
        let x = if order != p { forms[idx].pow((order / p) as u64, d) } else { forms[idx] };
        let size = perm.len();
        for k in 1..p {
            for i in 0..size {
                let t = compose(x, forms[perm[(k - 1) * size + i]], d);
                let pos = index_of(t)?;
                if in_subgroup[pos] {
                    return None;
                }
                perm.push(pos);
                in_subgroup[pos] = true;
            }
        }
        degs.push(p);
    }
    degs.reverse();
    debug_assert_eq!(degs.iter().product::<usize>(), h);
    Some((perm, degs))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn class_numbers() -> Vec<(i64, u32)> {
        include_str!("../tests/data/class-numbers.txt")
            .lines()
            .take_while(|line| !line.starts_with('#'))
            .map(|line| line.split_once(' ').unwrap())
            .map(|(d, h)| (d.parse().unwrap(), h.parse().unwrap()))
            .collect()
    }

    #[test]
    fn against_the_class_numbers() {
        for (d, h) in class_numbers() {
            assert_eq!(reduced_forms(d).len(), h as usize, "D = {d}");
        }
        assert_eq!(reduced_forms(-23).len(), 3);
        // not fundamental: the primitive forms only
        assert_eq!(reduced_forms(-20), vec![Form { a: 1, b: 0, c: 5 }, Form { a: 2, b: 2, c: 3 }]);
    }

    /// The composition table made with PARI: (D, forms, table[i][j] = index of forms[i] . forms[j]).
    fn composition_table() -> Vec<(i64, Vec<Form>, Vec<Vec<usize>>)> {
        let lines: Vec<&str> = include_str!("../tests/data/qfb-composition.txt").lines().collect();
        let mut table = Vec::new();
        let mut i = 0;
        while i < lines.len() && lines[i] != "# end" {
            let (d, h) = lines[i].split_once(' ').unwrap();
            let h: usize = h.parse().unwrap();
            let rows = lines[i + 1..i + 1 + h]
                .iter()
                .map(|row| row.split(',').map(|k| k.parse().unwrap()).collect())
                .collect();
            let forms = lines[i + 1 + h..i + 1 + 2 * h]
                .iter()
                .map(|line| {
                    let mut it = line.split(',').map(|x| x.parse().unwrap());
                    Form { a: it.next().unwrap(), b: it.next().unwrap(), c: it.next().unwrap() }
                })
                .collect();
            table.push((d.parse().unwrap(), forms, rows));
            i += 1 + 2 * h;
        }
        table
    }

    #[test]
    fn composition() {
        let mut checked = 0;
        for (d, forms, rows) in composition_table() {
            assert_eq!(reduced_forms(d), forms, "D = {d}");
            let principal = Form::principal(d);
            for (i, f) in forms.iter().enumerate() {
                assert_eq!(compose(*f, principal, d), *f);
                assert_eq!(compose(*f, f.inverse(), d), principal);
                for (j, g) in forms.iter().enumerate() {
                    assert_eq!(compose(*f, *g, d), forms[rows[i][j]], "D = {d}: form {i} . form {j}");
                    checked += 1;
                }
                // the power agrees with repeated composition
                let mut power = principal;
                for e in 1..=8u64 {
                    power = compose(power, *f, d);
                    assert_eq!(f.pow(e, d), power, "D = {d}: form {i} ^ {e}");
                }
            }
        }
        assert!(checked > 1500);
    }

    #[test]
    fn reduction_of_unreduced_forms() {
        // (4, 3, 2) is (2, 1, 3) for D = -23; a negative first coefficient is not allowed
        assert_eq!(reduce(4, 3, -23), Form { a: 2, b: 1, c: 3 });
        assert_eq!(reduce(2, -11, -23), Form { a: 2, b: 1, c: 3 });
        assert_eq!(reduce(1, 101, -23), Form { a: 1, b: 1, c: 6 });
        assert_eq!(reduce(7, 5, -3), Form { a: 1, b: 1, c: 1 });
    }

    #[test]
    fn series() {
        // D = -56: cyclic of order 4, two levels of degree 2
        let d = -56;
        let forms = reduced_forms(d);
        assert_eq!(forms.len(), 4);
        let (perm, degs) = composition_series(&forms, d).unwrap();
        assert_eq!(degs, vec![2, 2]);
        assert_eq!(forms[perm[0]], Form::principal(d));
        // D = -47: cyclic of order 5
        let forms = reduced_forms(-47);
        assert_eq!(composition_series(&forms, -47).unwrap().1, vec![5]);
        // every fundamental discriminant below 10^4 in the test data
        for (d, h) in class_numbers() {
            if h == 1 {
                continue;
            }
            let forms = reduced_forms(d);
            let (perm, degs) = composition_series(&forms, d).unwrap_or_else(|| panic!("D = {d}"));
            assert_eq!(degs.iter().product::<usize>(), h as usize, "D = {d}");
            let mut sorted = perm.clone();
            sorted.sort_unstable();
            assert!(sorted.into_iter().eq(0..h as usize), "D = {d}");
        }
    }
}
