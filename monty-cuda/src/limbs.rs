//! Conversion between [`UBig`] and the little-endian `u32` limbs of the
//! device layout.
//!
//! The words of a `UBig` are machine words (`Word`): the conversion goes
//! through the word width instead of assuming 64-bit words, and the two
//! directions are unit-tested for other widths than the host's.

use dashu_int::{UBig, Word};

/// Writes `x` into the little-endian `u32` limbs of `out`, padding with
/// zeros.  Returns false if `x` does not fit.
pub(crate) fn to_limbs(x: &UBig, out: &mut [u32]) -> bool {
    // Word is usize: a widening cast on 32-bit targets, nothing on 64-bit ones
    #[allow(clippy::unnecessary_cast)]
    words_to_limbs(x.as_words().iter().map(|&w| w as u64), word_bits(), out)
}

/// The number of the little-endian `u32` limbs of `limbs`.
pub(crate) fn from_limbs(limbs: &[u32]) -> UBig {
    let words: Vec<Word> = limbs_to_words(limbs, word_bits())
        .into_iter()
        .map(|w| w as Word)
        .collect();
    UBig::from_words(&words)
}

fn word_bits() -> u32 {
    let bits = Word::BITS;
    assert!(bits % 32 == 0, "unsupported width of Word: {bits} bits");
    bits
}

/// Splits words of `word_bits` bits into `u32` limbs.  Returns false if a
/// non-zero limb falls outside `out`.
fn words_to_limbs(words: impl Iterator<Item = u64>, word_bits: u32, out: &mut [u32]) -> bool {
    let per_word = (word_bits / 32) as usize;
    assert!(
        word_bits % 32 == 0 && per_word >= 1,
        "word width {word_bits}"
    );
    let mut fits = true;
    for (i, w) in words.enumerate() {
        let base = i * per_word;
        for j in 0..per_word {
            let limb = (w >> (32 * j)) as u32;
            if base + j < out.len() {
                out[base + j] = limb;
            } else if limb != 0 {
                fits = false;
            }
        }
    }
    fits
}

/// Joins `u32` limbs into words of `word_bits` bits, without leading zeros.
fn limbs_to_words(limbs: &[u32], word_bits: u32) -> Vec<u64> {
    let per_word = (word_bits / 32) as usize;
    assert!(
        word_bits % 32 == 0 && per_word >= 1,
        "word width {word_bits}"
    );
    let mut words = vec![0u64; limbs.len().div_ceil(per_word)];
    for (i, &limb) in limbs.iter().enumerate() {
        words[i / per_word] |= u64::from(limb) << (32 * (i % per_word));
    }
    while words.last() == Some(&0) {
        words.pop();
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::ops::BitTest;

    #[test]
    fn words_to_limbs_at_several_widths() {
        let mut out = [0u32; 7];
        // three 64-bit words: six limbs, the seventh stays zero
        assert!(words_to_limbs(
            [0x0000_0002_0000_0001, 4, 5].into_iter(),
            64,
            &mut out
        ));
        assert_eq!(out, [1, 2, 4, 0, 5, 0, 0]);

        let mut out = [0u32; 4];
        assert!(words_to_limbs([7, 8, 0].into_iter(), 32, &mut out));
        assert_eq!(out, [7, 8, 0, 0]);

        // words cut by the end of the output
        let mut out = [0u32; 5];
        assert!(words_to_limbs(
            [0x0000_0004_0000_0003, 1].into_iter(),
            64,
            &mut out
        ));
        assert_eq!(out, [3, 4, 1, 0, 0]);
    }

    #[test]
    fn words_to_limbs_report_overflow() {
        let mut out = [0u32; 3];
        // the fourth limb of (1, 1) is zero: it may fall outside
        assert!(words_to_limbs([1, 1].into_iter(), 64, &mut out));
        assert_eq!(out, [1, 0, 1]);
        assert!(!words_to_limbs([1, 1 << 32].into_iter(), 64, &mut out));
        assert!(!words_to_limbs([1, 0, 1].into_iter(), 64, &mut out));
        assert!(!words_to_limbs(
            [0, 0, 0, 1 << 31].into_iter(),
            32,
            &mut out
        ));
    }

    #[test]
    fn limbs_to_words_round_trips() {
        for bits in [32, 64] {
            for limbs in [&[1u32][..], &[0, 0, 0], &[u32::MAX; 9], &[5, 0, 0, 1]] {
                let words = limbs_to_words(limbs, bits);
                // without leading zero words
                assert!(words.len() <= limbs.len().div_ceil((bits / 32) as usize));
                if limbs.last() != Some(&0) {
                    assert_eq!(words.len(), limbs.len().div_ceil((bits / 32) as usize));
                }
                let mut back = vec![0u32; limbs.len() + 2];
                assert!(words_to_limbs(words.iter().copied(), bits, &mut back));
                assert_eq!(&back[..limbs.len()], limbs);
                assert!(back[limbs.len()..].iter().all(|&l| l == 0));
            }
        }
        assert_eq!(
            limbs_to_words(&[1, 2, 3], 64),
            vec![0x0000_0002_0000_0001, 3]
        );
        assert_eq!(limbs_to_words(&[1, 2, 3], 32), vec![1, 2, 3]);
    }

    #[test]
    fn ubig_round_trip() {
        let xs = [
            UBig::from(0u8),
            UBig::from(1u8),
            UBig::from(u64::MAX),
            (UBig::from(1u8) << 1000) + UBig::from(0x1234_5678_9abc_def0u64),
            UBig::from_words(&[u64::MAX; 37].map(Word::from)),
        ];
        for x in &xs {
            let n = x.bit_len().div_ceil(32);
            let mut limbs = vec![0xffff_ffffu32; n];
            assert!(to_limbs(x, &mut limbs));
            assert_eq!(from_limbs(&limbs), *x);

            let mut short = vec![0u32; n.saturating_sub(1)];
            assert_eq!(to_limbs(x, &mut short), x.bit_len() <= 32 * short.len());
        }
        // padding
        let mut limbs = [0u32; 9];
        assert!(to_limbs(&UBig::from(7u8), &mut limbs));
        assert_eq!(limbs, [7, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(from_limbs(&limbs), UBig::from(7u8));
    }
}
