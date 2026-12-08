//! The class data kept on disk between the proofs: a file per discriminant
//! and kind of data in a directory, the cache.
//!
//! A file is a header of 12 bytes (a magic number, the kind of data, the
//! format version, flags), the data, and a 64-bit checksum.  It is written
//! under a temporary name and renamed, so that a reader finds it whole or
//! not at all, whoever writes it.  A file that is missing, damaged or of
//! another version is ignored, and the data are computed again: the cache
//! only saves time.  (The data lead to roots of class polynomials modulo n,
//! and the certificate is verified before it is returned, so a wrong file
//! costs time, never correctness.)

use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use dashu_int::IBig;

/// The kind of a file: the Hilbert class polynomial of D.
pub(crate) const HILBERT: u8 = 1;
/// The kind of a file: the class field tower of D.
pub(crate) const TOWER: u8 = 2;
/// The kind of a file: the genus data of D.
pub(crate) const GENUS: u8 = 3;

/// The flag of a tower built with the Kummer data of its levels.
pub(crate) const WITH_KUMMER: u8 = 1;

const MAGIC: [u8; 4] = *b"DECC";
const VERSION: u8 = 1;
const HEADER: usize = 12;
/// The magic number, the kind, the version and the flags of a file.
const PREFIX: usize = 7;

/// What tells the temporary files of the writes apart.
static TEMPORARIES: AtomicU64 = AtomicU64::new(0);

/// A cache directory.
pub(crate) struct Store {
    dir: PathBuf,
}

impl Store {
    /// The cache in `dir`, which exists ([`super::prepare_cache`]).
    pub(crate) fn new(dir: &Path) -> Self {
        Self { dir: dir.to_path_buf() }
    }

    fn path(&self, kind: u8, d: i64) -> PathBuf {
        let name = match kind {
            HILBERT => "hilbert",
            TOWER => "tower",
            _ => "genus",
        };
        self.dir.join(format!("{name}-{}{}.ecpp", if d < 0 { "m" } else { "p" }, d.unsigned_abs()))
    }

    /// The flags of the file of `kind` for the discriminant `d`, when it is
    /// there with a well formed header (the data are checked when they are
    /// read).
    pub(crate) fn flags(&self, kind: u8, d: i64) -> Option<u8> {
        let mut file = fs::File::open(self.path(kind, d)).ok()?;
        let mut header = [0u8; HEADER];
        file.read_exact(&mut header).ok()?;
        let length = usize::try_from(u32::from_le_bytes([header[8], header[9], header[10], header[11]])).ok()?;
        // the header, the data and the checksum
        (file.metadata().ok()?.len() as usize == HEADER + length + 8).then_some(header[6])
    }

    /// The flags and the data of the file of `kind` for the discriminant `d`;
    /// `None` when it is not there, or damaged.
    pub(crate) fn load(&self, kind: u8, d: i64) -> Option<(u8, Vec<u8>)> {
        let bytes = fs::read(self.path(kind, d)).ok()?;
        if bytes.len() < HEADER + 8 || bytes[..PREFIX] != [MAGIC[0], MAGIC[1], MAGIC[2], MAGIC[3], kind, VERSION, bytes[6]] {
            return None;
        }
        let length = usize::try_from(u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]])).ok()?;
        if bytes.len() != HEADER + length + 8 {
            return None;
        }
        if u64::from_le_bytes(bytes[HEADER + length..].try_into().ok()?) != checksum(kind, d, &bytes[..HEADER + length]) {
            return None;
        }
        Some((bytes[6], bytes[HEADER..HEADER + length].to_vec()))
    }

    /// Keeps the data of `kind` for the discriminant `d` with the `flags`.
    /// A failure only means that they are not in the cache.
    pub(crate) fn save(&self, kind: u8, d: i64, flags: u8, data: &[u8]) {
        let mut bytes = Vec::with_capacity(HEADER + data.len() + 8);
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&[kind, VERSION, flags, 0]);
        bytes.extend_from_slice(&u32::try_from(data.len()).ok().unwrap_or(u32::MAX).to_le_bytes());
        bytes.extend_from_slice(data);
        bytes.extend_from_slice(&checksum(kind, d, &bytes).to_le_bytes());
        let path = self.path(kind, d);
        let temporary = path.with_extension(format!("{}.{}.tmp", std::process::id(), TEMPORARIES.fetch_add(1, Ordering::Relaxed)));
        let write = || -> std::io::Result<()> {
            let mut file = fs::File::create(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            fs::rename(&temporary, &path)
        };
        // a directory removed since the proof began is made again
        if write().is_err() && fs::create_dir_all(&self.dir).is_ok() {
            let _ = write();
        }
    }
}

/// The checksum of the file of `kind` for the discriminant `d`: FNV-1a, as
/// for the identifiers of the certificates, of the bytes after the kind and
/// the discriminant, so that a file under another name is ignored.
fn checksum(kind: u8, d: i64, bytes: &[u8]) -> u64 {
    let hash = fnv1a(0xcbf2_9ce4_8422_2325, &[kind]);
    fnv1a(fnv1a(hash, &d.to_le_bytes()), bytes)
}

/// FNV-1a of the bytes after the `hash` of what came before.
fn fnv1a(hash: u64, bytes: &[u8]) -> u64 {
    let mut hash = hash;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The data of a file, being written: lengths as LEB128, the integers as
/// the length of their two's complement bytes and them.
#[derive(Default)]
pub(crate) struct Encoder {
    bytes: Vec<u8>,
}

impl Encoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The data.
    pub(crate) fn finish(self) -> Vec<u8> {
        self.bytes
    }

    /// A length, or a small integer.
    pub(crate) fn put_usize(&mut self, value: usize) {
        let mut rest = value as u64;
        loop {
            let byte = (rest & 0x7f) as u8;
            rest >>= 7;
            if rest == 0 {
                self.bytes.push(byte);
                return;
            }
            self.bytes.push(byte | 0x80);
        }
    }

    /// An integer.
    pub(crate) fn put_int(&mut self, value: &IBig) {
        let bytes = value.to_be_bytes();
        self.put_usize(bytes.len());
        self.bytes.extend_from_slice(&bytes);
    }

    /// A list of integers: its length, then them.
    pub(crate) fn put_ints(&mut self, values: &[IBig]) {
        self.put_usize(values.len());
        for value in values {
            self.put_int(value);
        }
    }

    /// A list: its length, then its items.
    pub(crate) fn put_list<T>(&mut self, items: &[T], mut put: impl FnMut(&mut Self, &T)) {
        self.put_usize(items.len());
        for item in items {
            put(self, item);
        }
    }
}

/// The data of a file, being read; a method returns `None` at the end of
/// the data, or on a length that does not fit.
pub(crate) struct Decoder<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// A length, or a small integer.
    pub(crate) fn take_usize(&mut self) -> Option<usize> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self.bytes.get(self.position)?;
            self.position += 1;
            let bits = u64::from(byte & 0x7f);
            // the tenth byte has one bit left
            if shift + 7 > 64 && bits >> (64 - shift) != 0 {
                return None;
            }
            value |= bits << shift;
            if byte & 0x80 == 0 {
                return Some(value as usize);
            }
        }
        None
    }

    /// An integer.
    pub(crate) fn take_int(&mut self) -> Option<IBig> {
        let length = self.take_usize()?;
        let end = self.position.checked_add(length)?;
        let bytes = self.bytes.get(self.position..end)?;
        self.position = end;
        Some(IBig::from_be_bytes(bytes))
    }

    /// A list of integers.
    pub(crate) fn take_ints(&mut self) -> Option<Vec<IBig>> {
        self.take_list(|decoder| decoder.take_int())
    }

    /// A list; every item takes at least a byte, so a length beyond the data is a damage.
    pub(crate) fn take_list<T>(&mut self, mut take: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        let count = self.take_usize()?;
        if count > self.bytes.len() - self.position {
            return None;
        }
        (0..count).map(|_| take(self)).collect()
    }

    /// Whether every byte was read.
    pub(crate) fn is_empty(&self) -> bool {
        self.position == self.bytes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_round_trip() {
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-store-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = Store::new(&dir);
        assert_eq!(store.flags(HILBERT, -23), None);
        assert_eq!(store.load(TOWER, -23), None);
        // written, with the directory created on the way
        let data = b"the data".to_vec();
        store.save(TOWER, -23, WITH_KUMMER, &data);
        assert_eq!(store.load(TOWER, -23), Some((WITH_KUMMER, data)));
        assert_eq!(store.flags(TOWER, -23), Some(WITH_KUMMER));
        assert_eq!(store.load(HILBERT, -23), None);
        assert_eq!(store.flags(TOWER, -24), None);
        // replaced
        store.save(TOWER, -23, 0, &[]);
        assert_eq!(store.load(TOWER, -23), Some((0, Vec::new())));
        assert_eq!(store.flags(TOWER, -23), Some(0));
        // no temporary file is left
        let left: Vec<_> = fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().file_name()).collect();
        assert_eq!(left, [PathBuf::from("tower-m23.ecpp")]);
        // damaged: truncated, a byte changed, another kind asked for
        let path = store.path(TOWER, -23);
        let whole = fs::read(&path).unwrap();
        fs::write(&path, &whole[..whole.len() - 1]).unwrap();
        assert_eq!(store.flags(TOWER, -23), None);
        assert_eq!(store.load(TOWER, -23), None);
        let mut changed = whole.clone();
        changed[15] ^= 1;
        fs::write(&path, &changed).unwrap();
        assert_eq!(store.load(TOWER, -23), None);
        fs::write(&path, &whole).unwrap();
        assert_eq!(store.load(HILBERT, -23), None);
        // whole, but under the name of another discriminant
        fs::write(dir.join("tower-m24.ecpp"), &whole).unwrap();
        assert_eq!(store.load(TOWER, -24), None);
        assert_eq!(store.load(TOWER, -23), Some((0, Vec::new())));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn integers_round_trip() {
        let values = [
            IBig::ZERO,
            IBig::ONE,
            -IBig::ONE,
            IBig::from(127u8),
            IBig::from(128u8),
            -IBig::from(128u8),
            IBig::from(2u8).pow(1000),
            -IBig::from(3u8).pow(333),
            IBig::from(u128::MAX),
        ];
        let mut encoder = Encoder::new();
        encoder.put_ints(&values);
        for value in &values {
            encoder.put_usize(0);
            encoder.put_int(value);
        }
        let bytes = encoder.finish();
        let mut decoder = Decoder::new(&bytes);
        assert_eq!(decoder.take_ints(), Some(values.to_vec()));
        for value in &values {
            assert_eq!(decoder.take_usize(), Some(0));
            assert_eq!(decoder.take_int(), Some(value.clone()));
        }
        assert!(decoder.is_empty());
        assert_eq!(decoder.take_usize(), None);
        assert_eq!(decoder.take_int(), None);
        // lengths: up to the word, and no further
        let mut encoder = Encoder::new();
        for value in [0usize, 1, 127, 128, 1 << 20, usize::MAX >> 1, usize::MAX] {
            encoder.put_usize(value);
        }
        let bytes = encoder.finish();
        let mut decoder = Decoder::new(&bytes);
        for value in [0usize, 1, 127, 128, 1 << 20, usize::MAX >> 1, usize::MAX] {
            assert_eq!(decoder.take_usize(), Some(value));
        }
        assert_eq!(decoder.take_usize(), None);
        // too long, or using more bits than a word has
        assert_eq!(Decoder::new(&[0x80; 10]).take_usize(), None);
        assert_eq!(Decoder::new(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02]).take_usize(), None);
        // a list whose length does not fit the data
        let mut encoder = Encoder::new();
        encoder.put_usize(1000);
        assert_eq!(Decoder::new(&encoder.finish()).take_list(|decoder| decoder.take_int()), None);
        let mut encoder = Encoder::new();
        encoder.put_usize(2);
        encoder.put_int(&IBig::ONE);
        assert_eq!(Decoder::new(&encoder.finish()).take_ints(), None);
    }
}
