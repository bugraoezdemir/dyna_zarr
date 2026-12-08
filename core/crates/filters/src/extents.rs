//! Each label's size and bounding box in one pass over a labeled block (Workplan WP17,
//! task CC3): what `numpy.bincount` and `scipy.ndimage.find_objects` give together.
//! The pass walks the block row by row along the last axis and handles a run of one
//! label at a time, so a bounding box is updated once per run, not once per element.

use crate::FilterError;

/// The sizes and bounding boxes of labels `0..=n` in a labeled block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extents {
    /// elements per label (label 0, the background, included)
    pub areas: Vec<u64>,
    /// per label, `ndim` values: the first index along each axis (0 for a label that
    /// does not occur, and for the background)
    pub lo: Vec<u64>,
    /// per label, `ndim` values: one past the last index along each axis (half-open, as
    /// find_objects' slices; 0 for a label that does not occur, and for the background)
    pub hi: Vec<u64>,
}

/// The sizes and bounding boxes of labels `0..=n` in `lab`, a block of `shape` (C
/// order). A value above `n` is an error.
pub fn label_extents(lab: &[u32], shape: &[usize], n: u32) -> Result<Extents, FilterError> {
    let ndim = shape.len();
    if ndim == 0 {
        return Err(FilterError::new("extents of a 0-d array"));
    }
    let total: usize = shape.iter().product();
    if lab.len() != total {
        return Err(FilterError::new(format!(
            "{} labels for a block of shape {shape:?}",
            lab.len()
        )));
    }
    let k = n as usize + 1;
    let mut areas = vec![0u64; k];
    let mut lo = vec![u64::MAX; k * ndim];
    let mut hi = vec![0u64; k * ndim];
    let last = shape[ndim - 1];
    if total > 0 {
        let lead = ndim - 1;
        let mut at = vec![0u64; lead];
        for row in lab.chunks_exact(last) {
            let mut x = 0usize;
            while x < last {
                let l = row[x];
                let start = x;
                x += 1;
                while x < last && row[x] == l {
                    x += 1;
                }
                if l == 0 {
                    areas[0] += (x - start) as u64;
                    continue;
                }
                let li = l as usize;
                if li >= k {
                    return Err(FilterError::new(format!(
                        "a label {l} above the {n} labels given"
                    )));
                }
                areas[li] += (x - start) as u64;
                let b = li * ndim;
                for (a, &c) in at.iter().enumerate() {
                    lo[b + a] = lo[b + a].min(c);
                    hi[b + a] = hi[b + a].max(c + 1);
                }
                lo[b + lead] = lo[b + lead].min(start as u64);
                hi[b + lead] = hi[b + lead].max(x as u64);
            }
            // the next row's index along the leading axes
            for a in (0..lead).rev() {
                at[a] += 1;
                if at[a] < shape[a] as u64 {
                    break;
                }
                at[a] = 0;
            }
        }
    }
    // the background and labels that do not occur: no box (find_objects gives None)
    for l in 0..k {
        if l == 0 || areas[l] == 0 {
            lo[l * ndim..(l + 1) * ndim].fill(0);
            hi[l * ndim..(l + 1) * ndim].fill(0);
        }
    }
    Ok(Extents { areas, lo, hi })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same by brute force: every element on its own.
    fn naive(lab: &[u32], shape: &[usize], n: u32) -> Extents {
        let ndim = shape.len();
        let k = n as usize + 1;
        let mut e = Extents {
            areas: vec![0; k],
            lo: vec![u64::MAX; k * ndim],
            hi: vec![0; k * ndim],
        };
        for (i, &l) in lab.iter().enumerate() {
            let l = l as usize;
            e.areas[l] += 1;
            let mut rest = i;
            for a in (0..ndim).rev() {
                let c = (rest % shape[a]) as u64;
                rest /= shape[a];
                e.lo[l * ndim + a] = e.lo[l * ndim + a].min(c);
                e.hi[l * ndim + a] = e.hi[l * ndim + a].max(c + 1);
            }
        }
        for l in 0..k {
            if l == 0 || e.areas[l] == 0 {
                e.lo[l * ndim..(l + 1) * ndim].fill(0);
                e.hi[l * ndim..(l + 1) * ndim].fill(0);
            }
        }
        e
    }

    #[test]
    fn runs_give_what_every_element_gives() {
        let mut seed = 12345u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for shape in [
            vec![1],
            vec![17],
            vec![5, 9],
            vec![3, 4, 11],
            vec![2, 3, 4, 5],
        ] {
            let total: usize = shape.iter().product();
            for n in [1u32, 3, 40] {
                // runs of random labels, some labels never used
                let mut lab = Vec::with_capacity(total);
                while lab.len() < total {
                    let l = (next() % (n as u64 + 1)) as u32;
                    let run = 1 + (next() % 4) as usize;
                    for _ in 0..run.min(total - lab.len()) {
                        lab.push(l);
                    }
                }
                let n_given = n + 2; // two labels that never occur
                assert_eq!(
                    label_extents(&lab, &shape, n_given).unwrap(),
                    naive(&lab, &shape, n_given),
                    "{shape:?} {n}"
                );
            }
        }
    }

    #[test]
    fn a_label_above_n_is_refused() {
        assert!(label_extents(&[0, 3, 1], &[3], 2).is_err());
        assert!(label_extents(&[0, 1], &[3], 2).is_err());
    }
}
