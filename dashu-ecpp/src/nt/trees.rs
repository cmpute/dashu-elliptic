//! Product trees and remainder trees: batch reductions with one big division
//! instead of many small ones.

use dashu_int::UBig;

use super::sieve::prime_segments;

/// A balanced product tree of the `leaves`: level 0 is the list itself, every
/// other level the products of the pairs below, and the last level a single node.
///
/// # Panics
///
/// Panics if `leaves` is empty.
pub fn product_tree(leaves: Vec<UBig>) -> Vec<Vec<UBig>> {
    assert!(!leaves.is_empty(), "product_tree of nothing");
    let mut tree = vec![leaves];
    while tree.last().unwrap().len() > 1 {
        let current = tree.last().unwrap();
        let mut next = Vec::with_capacity(current.len().div_ceil(2));
        let mut pairs = current.chunks_exact(2);
        for pair in &mut pairs {
            next.push(&pair[0] * &pair[1]);
        }
        if let [last] = pairs.remainder() {
            next.push(last.clone());
        }
        tree.push(next);
    }
    tree
}

/// The product of the values, multiplied in a balanced way; one if there are none.
pub fn product(values: impl IntoIterator<Item = UBig>) -> UBig {
    let mut leaves: Vec<UBig> = values.into_iter().collect();
    match leaves.len() {
        0 => UBig::ONE,
        1 => leaves.pop().unwrap(),
        _ => {
            // small factors first: the bottom levels of the tree stay cheap
            leaves.sort_unstable();
            product_tree(leaves).pop().unwrap().pop().unwrap()
        }
    }
}

/// `x` modulo every leaf of the `tree` built by [`product_tree`], in the order
/// of the leaves.
pub fn remainder_tree(x: &UBig, tree: &[Vec<UBig>]) -> Vec<UBig> {
    let root = &tree.last().expect("empty tree")[0];
    let mut level: Vec<UBig> = vec![x % root];
    for k in (1..tree.len()).rev() {
        let below = &tree[k - 1];
        let mut next = Vec::with_capacity(below.len());
        for (j, r) in level.iter().enumerate() {
            next.push(reduced(r, &below[2 * j]));
            if 2 * j + 1 < below.len() {
                next.push(reduced(r, &below[2 * j + 1]));
            }
        }
        level = next;
    }
    level
}

/// `x` modulo `m` when x is at least m, x itself otherwise (already reduced).
fn reduced(x: &UBig, m: &UBig) -> UBig {
    if x < m {
        x.clone()
    } else {
        x % m
    }
}

/// [`remainder_tree`] with the nodes of every level shared by `threads`
/// threads.
pub fn remainder_tree_with(x: &UBig, tree: &[Vec<UBig>], threads: usize) -> Vec<UBig> {
    if threads <= 1 {
        return remainder_tree(x, tree);
    }
    let root = &tree.last().expect("empty tree")[0];
    let mut level: Vec<UBig> = vec![reduced(x, root)];
    for k in (1..tree.len()).rev() {
        let below = &tree[k - 1];
        // the leaf j has the parent j / 2
        level = crate::par::map(below.len(), threads, |j| reduced(&level[j / 2], &below[j]));
    }
    level
}

/// [`product_tree`] with the products of every level made on `threads`
/// threads.
pub fn product_tree_with(mut leaves: Vec<UBig>, threads: usize) -> Vec<Vec<UBig>> {
    if threads <= 1 {
        return product_tree(leaves);
    }
    assert!(!leaves.is_empty(), "product_tree of nothing");
    let mut tree = Vec::new();
    loop {
        let count = leaves.len();
        tree.push(leaves);
        if count == 1 {
            break;
        }
        leaves = crate::par::map(count.div_ceil(2), threads, |i| {
            let a = &tree.last().expect("pushed")[2 * i];
            if 2 * i + 1 < count {
                a * &tree.last().expect("pushed")[2 * i + 1]
            } else {
                a.clone()
            }
        });
    }
    tree
}

/// `x mod m` for every `m` in `moduli`, in that order.
///
/// The product of the moduli is formed first and `x` is reduced modulo it
/// once, so that a huge `x` (a primorial) costs one big division.
pub fn batch_remainders(x: &UBig, moduli: &[UBig]) -> Vec<UBig> {
    match moduli.len() {
        0 => Vec::new(),
        1 => vec![x % &moduli[0]],
        _ => remainder_tree(x, &product_tree(moduli.to_vec())),
    }
}

/// The product of the primes up to `limit` (2 included).
pub fn primorial(limit: u64) -> UBig {
    if limit < 2 {
        return UBig::ONE;
    }
    // each segment of primes is multiplied up first, then those products in a tree
    let parts = prime_segments(limit).map(|segment| {
        product(segment.iter().map(|&p| UBig::from(p)))
    });
    product(std::iter::once(UBig::from(2u8)).chain(parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use dashu_base::BitTest as _;

    #[test]
    fn product_of_nothing_and_small_lists() {
        assert_eq!(product([]), UBig::ONE);
        assert_eq!(product([UBig::from(7u8)]), UBig::from(7u8));
        assert_eq!(product([UBig::from(2u8), UBig::from(3u8), UBig::from(5u8)]), UBig::from(30u8));
        let tree = product_tree((1..=7u32).map(UBig::from).collect());
        assert_eq!(tree.iter().map(|level| level.len()).collect::<Vec<_>>(), [7, 4, 2, 1]);
        assert_eq!(tree[3][0], UBig::from(5040u32));
    }

    #[test]
    fn remainders_against_the_operator() {
        let mut rng = Rng::from_seed(1);
        for &count in &[1usize, 2, 3, 5, 8, 17, 64, 65] {
            for &words in &[1usize, 2, 5] {
                let moduli: Vec<UBig> = (0..count)
                    .map(|_| {
                        // odd, hence never 0
                        rng.next_below(&(UBig::ONE << (64 * words))) | UBig::from(1u8)
                    })
                    .collect();
                for &xwords in &[1usize, 3, 40] {
                    let x = rng.next_below(&(UBig::ONE << (64 * xwords)));
                    let got = batch_remainders(&x, &moduli);
                    for (m, r) in moduli.iter().zip(&got) {
                        assert_eq!(r, &(x.clone() % m));
                    }
                }
            }
        }
    }

    #[test]
    fn primorial_structure() {
        assert_eq!(primorial(0), UBig::ONE);
        assert_eq!(primorial(1), UBig::ONE);
        assert_eq!(primorial(2), UBig::from(2u8));
        assert_eq!(primorial(100), product([2u32, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97].iter().map(|&p| UBig::from(p))));
        // primes in one range = primes of the larger range with those of the smaller divided out
        let (a, b) = (1 << 12, 1 << 13);
        let ratio = &primorial(b) / &primorial(a);
        let expected = product(crate::nt::sieve::prime_segments(b).flatten().filter(|&p| p as u64 > a).map(UBig::from));
        assert_eq!(ratio, expected);
        // the size is the sum of the logs of the primes
        let bits = primorial(1 << 16).bit_len() as f64;
        let expected: f64 = crate::nt::sieve::prime_segments(1 << 16)
            .flatten()
            .map(|p| (p as f64).log2())
            .sum::<f64>()
            + 1.0;
        // bit_len is floor(log2) + 1
        assert!(bits - 1.0 <= expected && expected <= bits, "{bits} vs {expected}");
    }
}
