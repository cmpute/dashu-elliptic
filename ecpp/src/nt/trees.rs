//! The two parallel drivers of the batch reductions, on top of
//! dashu-ntheory's product and remainder trees: the product tree built on
//! the worker threads, and a remainder tree of a product of pieces (the
//! primorial in chunks), the divisions of every level on the threads —
//! `remainder_tree_pieces` upstream is single-threaded by design, here the
//! granularity is per piece.

use dashu_int::UBig;
use dashu_ntheory::node_residue;

/// [`dashu_ntheory::product_tree`] with the products of every level made on
/// `threads` threads.
pub fn product_tree_with(mut leaves: Vec<UBig>, threads: usize) -> Vec<Vec<UBig>> {
    if threads <= 1 {
        return dashu_ntheory::product_tree(leaves);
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

/// A remainder tree of the product of the `pieces`, without the product
/// ever being formed at the root: the pieces go down
/// [`dashu_ntheory::product_tree`]'s tree every one on its own, and are
/// combined at the leaves, with the divisions of every level shared by
/// `threads` threads.  Reducing their product modulo the root first, as
/// [`dashu_ntheory::remainder_tree`] does, takes multiplications and
/// divisions between the largest numbers of all, a few at a time; here the
/// divisions are of a piece by a node, twice as many and twice as small,
/// and all of a level at once.
pub fn remainder_tree_of_pieces(pieces: &[UBig], tree: &[Vec<UBig>], threads: usize) -> Vec<UBig> {
    let leaves = &tree[0];
    // the product of no pieces is one, modulo everything
    if pieces.is_empty() {
        return vec![UBig::ONE; leaves.len()];
    }
    let threads = threads.max(1);
    let count = pieces.len();
    let root = &tree.last().expect("a tree of one level at least")[0];
    // one value per piece at the root, a piece too large for it reduced
    let mut level: Vec<Vec<UBig>> = vec![crate::par::map(count, threads, |i| node_residue(&pieces[i], root))];
    // a tree of one leaf is descended to the leaf as well
    for k in (1..tree.len().max(2)).rev() {
        let below = &tree[k - 1];
        // the node j has the parent j / 2: every value goes to the two
        // children of its node, one division each
        let divisions: Vec<(&UBig, &UBig)> = (0..below.len())
            .flat_map(|j| level[j / 2].iter().map(move |value| (value, &below[j])))
            .collect();
        if k > 1 {
            let residues = crate::par::map(divisions.len(), threads, |i| node_residue(divisions[i].0, divisions[i].1));
            level = residues.chunks(count).map(<[UBig]>::to_vec).collect();
        } else {
            // the leaves: the pieces of each into one residue
            level = crate::par::map(below.len(), threads, |j| {
                let residues = divisions[count * j..count * (j + 1)].iter().map(|&(value, leaf)| node_residue(value, leaf));
                vec![combined(residues, &below[j])]
            });
        }
    }
    level.into_iter().map(|mut values| values.pop().expect("one value per leaf")).collect()
}

/// The product of the `values` modulo `m`, every one reduced already.
fn combined(values: impl Iterator<Item = UBig>, m: &UBig) -> UBig {
    let mut one = UBig::ONE;
    for value in values {
        one = node_residue(&(one * value), m);
    }
    one
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use dashu_ntheory::{product, product_tree, remainder_tree};

    #[test]
    fn pieces_down_the_tree() {
        // the product of the pieces modulo every leaf, as with the product itself
        let mut rng = Rng::from_seed(3);
        let random = |rng: &mut Rng, bits: usize| {
            let below = UBig::ONE << bits;
            (rng.next_below(&below) << 1usize) | UBig::from(1u8)
        };
        for (leaves, bits, pieces) in [(1usize, 64, 1usize), (5, 300, 8), (24, 200, 8), (60, 400, 8), (100, 700, 3), (7, 1000, 24)] {
            let moduli: Vec<UBig> = (0..leaves).map(|_| random(&mut rng, bits)).collect();
            let parts: Vec<UBig> = (0..pieces).map(|_| random(&mut rng, bits / 2 + 3)).collect();
            let whole = product(parts.iter().cloned());
            let tree = product_tree(moduli.clone());
            let expected = remainder_tree(&whole, &tree);
            for threads in [1usize, 3, 24, 64] {
                let found = remainder_tree_of_pieces(&parts, &tree, threads);
                assert_eq!(found, expected, "{leaves} leaves of {bits} bits, {pieces} pieces on {threads} threads");
            }
            // a piece larger than the root
            let big = parts.iter().cloned().chain([whole.clone()]).collect::<Vec<_>>();
            let tree = product_tree(moduli);
            assert_eq!(remainder_tree_of_pieces(&big, &tree, 24), remainder_tree(&(&whole * &whole), &tree));
        }
    }

    #[test]
    fn the_parallel_product_tree_matches() {
        let mut rng = Rng::from_seed(4);
        for count in [1usize, 2, 7, 64, 65] {
            let leaves: Vec<UBig> = (0..count)
                .map(|_| rng.next_below(&(UBig::ONE << 300)) | UBig::from(1u8))
                .collect();
            let tree = product_tree_with(leaves.clone(), 24);
            assert_eq!(tree, product_tree(leaves));
        }
    }
}
