//! A segmented sieve of Eratosthenes, and primality of 64-bit numbers.

/// Length of a segment, in numbers.  Only the odd ones are stored.
const SEGMENT: u64 = 1 << 19;

/// The odd primes up to `root`.
fn base_primes(root: u64) -> Vec<u64> {
    if root < 3 {
        return Vec::new();
    }
    // index k stands for the odd number 2k + 1
    // index k <= (root - 1) / 2
    let half = ((root - 1) / 2) as usize;
    let mut composite = vec![false; half + 1];
    let mut i = 3u64;
    while i * i <= root {
        if !composite[(i / 2) as usize] {
            let mut j = i * i;
            while j <= root {
                composite[(j / 2) as usize] = true;
                j += 2 * i;
            }
        }
        i += 2;
    }
    (1..=half as u64)
        .filter(|&k| !composite[k as usize])
        .map(|k| 2 * k + 1)
        .collect()
}

/// All the primes up to `limit`, ascending.
pub fn primes_up_to(limit: u64) -> Vec<u32> {
    let mut primes = Vec::new();
    if limit >= 2 {
        primes.push(2);
    }
    for segment in prime_segments(limit) {
        primes.extend(segment);
    }
    primes
}

/// The odd primes up to `limit`, segment by segment; each vector is ascending.
///
/// The sieve is segmented so that the limit can be large (the primorial of
/// 2^30 needs 54 million primes) without keeping them all in memory at once.
pub fn prime_segments(limit: u64) -> impl Iterator<Item = Vec<u32>> {
    let root = integer_sqrt(limit);
    let base = base_primes(root);
    let mut low = 3u64;
    std::iter::from_fn(move || {
        if low > limit {
            return None;
        }
        // the odd numbers in [low, high]; the next segment starts at high + 2, odd too
        let high = (low + SEGMENT).min(limit);
        let len = ((high - low) / 2 + 1) as usize;
        let mut composite = vec![false; len];
        for &p in &base {
            if p * p > high {
                break;
            }
            let mut start = p * p;
            if start < low {
                start = low + (p - low % p) % p;
                if start % 2 == 0 {
                    start += p;
                }
            }
            let mut j = start;
            while j <= high {
                composite[((j - low) / 2) as usize] = true;
                j += 2 * p;
            }
        }
        let out: Vec<u32> = (0..len)
            .filter(|&k| !composite[k])
            .map(|k| (low + 2 * k as u64) as u32)
            .collect();
        low = high + 2;
        Some(out)
    })
}

/// floor(sqrt(n)).
fn integer_sqrt(n: u64) -> u64 {
    let mut r = (n as f64).sqrt() as u64;
    while r.saturating_mul(r) > n {
        r -= 1;
    }
    while (r + 1).saturating_mul(r + 1) <= n {
        r += 1;
    }
    r
}

fn mul_mod(a: u64, b: u64, n: u64) -> u64 {
    ((a as u128 * b as u128) % n as u128) as u64
}

fn pow_mod(mut a: u64, mut e: u64, n: u64) -> u64 {
    let mut r = 1u64;
    a %= n;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, a, n);
        }
        a = mul_mod(a, a, n);
        e >>= 1;
    }
    r
}

/// Whether the 64-bit number `n` is prime.
///
/// Strong Miller-Rabin on the seven bases 2, 325, 9375, 28178, 450775,
/// 9780504 and 1795265022, which decide every n < 2^64 (Sinclair).  A base
/// divisible by `n` is skipped: the only composite that needs one is
/// 14089 = 73 . 193, which the other bases catch.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in SMALL {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    'bases: for a in [2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        let a = a % n;
        if a == 0 {
            continue;
        }
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'bases;
            }
        }
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_prime_trial(n: u64) -> bool {
        if n < 2 {
            return false;
        }
        (2..).take_while(|&p| p * p <= n).all(|p| n % p != 0)
    }

    #[test]
    fn small_limits() {
        assert!(primes_up_to(0).is_empty());
        assert!(primes_up_to(1).is_empty());
        assert_eq!(primes_up_to(2), vec![2]);
        assert_eq!(primes_up_to(3), vec![2, 3]);
        assert_eq!(primes_up_to(30), vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
        assert_eq!(primes_up_to(31), vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]);
        assert_eq!(primes_up_to(32).last(), Some(&31));
    }

    #[test]
    fn against_trial_division() {
        // both directions up to 10^5, and every prime reported up to 10^6
        let primes = primes_up_to(1_000_000);
        assert_eq!(primes.len(), 78_498);
        assert_eq!(*primes.last().unwrap(), 999_983);
        let mut k = 0;
        for n in 0..100_000u64 {
            let p = is_prime_trial(n);
            while k < primes.len() && (primes[k] as u64) < n {
                k += 1;
            }
            assert_eq!(k < primes.len() && primes[k] as u64 == n, p, "n = {n}");
        }
        for &p in &primes[primes.iter().position(|&p| p >= 100_000).unwrap()..] {
            assert!(is_prime_trial(p as u64), "{p}");
        }
        // around a segment boundary
        let boundary = 3 + SEGMENT;
        let around: Vec<u32> = prime_segments(boundary + 10)
            .flatten()
            .filter(|&p| p as u64 + 10 > boundary)
            .collect();
        let expected: Vec<u32> = (boundary - 10..=boundary + 10)
            .filter(|&n| is_prime_trial(n) && n > 2)
            .map(|n| n as u32)
            .collect();
        assert_eq!(around, expected);
    }

    #[test]
    fn miller_rabin_64() {
        assert!(!is_prime_u64(0));
        assert!(!is_prime_u64(1));
        assert!(is_prime_u64(2));
        assert!(is_prime_u64(3));
        for n in 0..20_000u64 {
            assert_eq!(is_prime_u64(n), is_prime_trial(n), "{n}");
        }
        // Carmichael numbers, and composites that pass Miller-Rabin on the first prime bases
        // (3215031751: 2, 3, 5, 7; 3825123056546413051: the first thirteen)
        for n in [
            561u64, 1105, 1729, 2465, 2821, 6601, 8911, 41041, 825265, 3215031751, 3825123056546413051,
        ] {
            assert!(!is_prime_u64(n), "{n}");
        }
        assert!(!is_prime_u64(u64::MAX)); // 2^64 - 1
        // the six largest primes below 2^64, and some random 64-bit primes
        for p in [
            18_446_744_073_709_551_557u64, 18_446_744_073_709_551_533, 18_446_744_073_709_551_521,
            18_446_744_073_709_551_437, 18_446_744_073_709_551_427, 18_446_744_073_709_551_359,
            10_430_779_633_273_967_791, 11_418_711_589_407_294_901, 6_670_017_245_504_332_849,
            17_528_538_041_507_331_863,
        ] {
            assert!(is_prime_u64(p), "{p}");
        }
        // products of two 32-bit primes
        for n in [4_611_686_490_873_792_763u64, 4_611_687_556_025_805_011, 4_611_688_780_091_769_317] {
            assert!(!is_prime_u64(n), "{n}");
        }
        // the divisors of the seven bases without a prime factor below 40:
        // primes, and 14089 = 73 . 193, which divides the base 28178
        for p in [73u64, 193, 407521, 299210837] {
            assert!(is_prime_u64(p), "{p}");
        }
        assert!(!is_prime_u64(14089));
        assert!(!is_prime_u64(73 * 299210837u64));
    }
}
