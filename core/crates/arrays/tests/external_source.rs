//! A Source written outside this crate, with only its public API, as microgate wraps
//! micro-reader's images: it produces its own elements and puts them into the read's
//! destination with `Out::write` or `Out::contiguous_mut`. Read alone and through the
//! views, which hand it transposed, sliced, inserted-axis and offset destinations.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use dyna_zarr_arrays::{
    read, region, Cast, Concat, DType, ExpandDims, Out, ReadError, Slice, Source, SourceRef,
    Squeeze, Transpose,
};

/// Element (z, y, x) of the test array: z * 10000 + y * 100 + x.
fn value(z: u64, y: u64, x: u64) -> u16 {
    (z * 10000 + y * 100 + x) as u16
}

/// A 3-D uint16 array computed on the fly. With `direct`, it decodes straight into the
/// destination when the destination allows it; it counts how often it could.
struct Ramp {
    shape: Vec<u64>,
    direct: bool,
    straight: AtomicUsize,
    copied: AtomicUsize,
}

impl Ramp {
    fn new(shape: [u64; 3], direct: bool) -> Arc<Self> {
        Arc::new(Self {
            shape: shape.to_vec(),
            direct,
            straight: AtomicUsize::new(0),
            copied: AtomicUsize::new(0),
        })
    }

    /// The C-ordered elements of `start .. stop` into `buf` (native byte order).
    fn fill(start: &[u64], stop: &[u64], buf: &mut [u8]) {
        let mut k = 0;
        for z in start[0]..stop[0] {
            for y in start[1]..stop[1] {
                for x in start[2]..stop[2] {
                    buf[k..k + 2].copy_from_slice(&value(z, y, x).to_ne_bytes());
                    k += 2;
                }
            }
        }
    }
}

impl Source for Ramp {
    fn shape(&self) -> &[u64] {
        &self.shape
    }

    fn dtype(&self) -> DType {
        DType::UInt16
    }

    fn read_into(
        &self,
        start: &[u64],
        stop: &[u64],
        out: &Out,
        _threads: usize,
    ) -> Result<(), ReadError> {
        let r = region(&self.shape, start, stop)?;
        if self.direct {
            // SAFETY: this read owns its region of the destination
            if let Some(block) = unsafe { out.contiguous_mut(&r)? } {
                Self::fill(start, stop, block);
                self.straight.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }
        let mut buf = vec![0u8; r.iter().product::<u64>() as usize * 2];
        Self::fill(start, stop, &mut buf);
        // SAFETY: this read owns its region of the destination
        unsafe { out.write(&r, &buf)? };
        self.copied.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn cost(&self, start: &[u64], stop: &[u64], _threads: usize) -> Result<u64, ReadError> {
        Ok(region(&self.shape, start, stop)?.iter().product::<u64>() * 2)
    }
}

fn as_u16(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes(*c))
        .collect()
}

/// The elements of `start .. stop` of the ramp with its axes in the order `perm`.
fn expected(start: [u64; 3], stop: [u64; 3], perm: [usize; 3]) -> Vec<u16> {
    let (s, e) = (perm.map(|p| start[p]), perm.map(|p| stop[p]));
    let mut want = Vec::new();
    for a in s[0]..e[0] {
        for b in s[1]..e[1] {
            for c in s[2]..e[2] {
                let mut idx = [0u64; 3];
                idx[perm[0]] = a;
                idx[perm[1]] = b;
                idx[perm[2]] = c;
                want.push(value(idx[0], idx[1], idx[2]));
            }
        }
    }
    want
}

#[test]
fn reads_alone_through_write_and_straight() {
    for direct in [false, true] {
        let ramp = Ramp::new([3, 10, 20], direct);
        let got = read(ramp.as_ref(), &[1, 2, 3], &[3, 7, 19], 1).unwrap();
        assert_eq!(as_u16(&got), expected([1, 2, 3], [3, 7, 19], [0, 1, 2]));
        if direct {
            assert_eq!(
                ramp.straight.load(Ordering::Relaxed),
                1,
                "a whole read decodes in place"
            );
        } else {
            assert_eq!(ramp.copied.load(Ordering::Relaxed), 1);
        }
    }
}

#[test]
fn reads_through_the_views() {
    for direct in [false, true] {
        let ramp = Ramp::new([3, 10, 20], direct);
        let src: SourceRef = ramp.clone();

        // transposed: the destination's rows run along another axis of the source
        let t = Transpose::new(src.clone(), &[2, 0, 1]).unwrap();
        let got = read(&t, &[4, 0, 1], &[9, 3, 8], 1).unwrap();
        assert_eq!(as_u16(&got), expected([0, 1, 4], [3, 8, 9], [2, 0, 1]));

        // sliced with steps: the source reads its covering region, the view keeps every n-th
        let s = Slice::new(src.clone(), &[0, 1, 2], &[3, 10, 20], &[2, 3, 5]).unwrap();
        let got = read(&s, &[0, 0, 0], s.shape(), 1).unwrap();
        let mut want = Vec::new();
        for z in (0..3).step_by(2) {
            for y in (1..10).step_by(3) {
                for x in (2..20).step_by(5) {
                    want.push(value(z, y, x));
                }
            }
        }
        assert_eq!(as_u16(&got), want);

        // an inserted axis, then squeezed again
        let e: SourceRef = Arc::new(ExpandDims::new(src.clone(), 1).unwrap());
        let got = read(e.as_ref(), &[0, 0, 2, 5], &[2, 1, 4, 11], 1).unwrap();
        assert_eq!(as_u16(&got), expected([0, 2, 5], [2, 4, 11], [0, 1, 2]));
        let q = Squeeze::new(e, 1).unwrap();
        let got = read(&q, &[1, 0, 0], &[2, 10, 20], 1).unwrap();
        assert_eq!(as_u16(&got), expected([1, 0, 0], [2, 10, 20], [0, 1, 2]));

        // two parts side by side: each lands at its own corner of one destination
        let c = Concat::new(vec![src.clone(), src.clone()], 2).unwrap();
        let got = as_u16(&read(&c, &[0, 4, 15], &[1, 6, 25], 1).unwrap());
        let mut want = Vec::new();
        for y in 4..6 {
            for x in 15..25 {
                want.push(value(0, y, if x < 20 { x } else { x - 20 }));
            }
        }
        assert_eq!(got, want);

        // cast: the source writes uint16, the view converts
        let f = Cast::new(src, DType::Float32).unwrap();
        let got = read(&f, &[2, 9, 0], &[3, 10, 4], 1).unwrap();
        let got: Vec<f32> = got
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        let want: Vec<f32> = (0..4).map(|x| value(2, 9, x) as f32).collect();
        assert_eq!(got, want);
    }
}

#[test]
fn a_fully_transposed_read() {
    for direct in [false, true] {
        let ramp = Ramp::new([3, 10, 20], direct);
        let t = Transpose::new(ramp.clone(), &[2, 1, 0]).unwrap();
        let got = read(&t, &[0, 0, 0], &[20, 10, 3], 1).unwrap();
        assert_eq!(as_u16(&got), expected([0, 0, 0], [3, 10, 20], [2, 1, 0]));
    }
}

#[test]
fn contiguous_only_where_the_region_is_one_block() {
    let mut buf = vec![0u8; 2 * 3 * 4 * 2];
    let out = Out::new(&mut buf, &[2, 3, 4], &[0, 1, 0], DType::UInt16).unwrap();
    // whole rows from row 1 on: one block of 2 rows x 4
    let block = unsafe { out.contiguous_mut(&[1, 2, 4]) }.unwrap();
    assert_eq!(block.map(|b| b.len()), Some(2 * 4 * 2));
    // narrower than a row: not one block
    assert!(unsafe { out.contiguous_mut(&[1, 2, 3]) }.unwrap().is_none());
    // two planes of 2 of the 3 rows: not one block
    let out = out.moved(vec![0, 0, 0]);
    assert!(unsafe { out.contiguous_mut(&[2, 2, 4]) }.unwrap().is_none());
}

#[test]
fn write_refuses_what_does_not_fit() {
    let mut buf = vec![0u8; 2 * 3 * 4 * 2];
    let out = Out::new(&mut buf, &[2, 3, 4], &[0, 1, 0], DType::UInt16).unwrap();
    assert_eq!(out.shape(), &[2, 3, 4]);
    assert_eq!(out.at(), &[0, 1, 0]);
    // wrong length
    assert!(unsafe { out.write(&[1, 2, 4], &[0u8; 10]) }.is_err());
    // past the destination's end (row 1 + 3 rows > 3)
    assert!(unsafe { out.write(&[1, 3, 4], &[0u8; 24]) }.is_err());
    assert!(unsafe { out.contiguous_mut(&[1, 3, 4]) }.is_err());
    // a region that fits
    let block: Vec<u8> = (0..8u16).flat_map(|v| v.to_ne_bytes()).collect();
    unsafe { out.write(&[1, 2, 4], &block) }.unwrap();
    drop(out);
    let all = as_u16(&buf);
    assert_eq!(&all[4..12], &(0..8).collect::<Vec<u16>>()[..]);
    assert_eq!(&all[..4], &[0; 4]);
}

#[test]
fn a_zero_d_destination() {
    let mut buf = vec![0u8; 2];
    let out = Out::new(&mut buf, &[], &[], DType::UInt16).unwrap();
    unsafe { out.write(&[], &7u16.to_ne_bytes()) }.unwrap();
    assert_eq!(
        unsafe { out.contiguous_mut(&[]) }.unwrap().unwrap().len(),
        2
    );
    drop(out);
    assert_eq!(u16::from_ne_bytes([buf[0], buf[1]]), 7);
}
