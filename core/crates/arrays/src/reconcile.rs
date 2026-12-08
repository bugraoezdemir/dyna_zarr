//! tilewise-ccl's reconciliation (Workplan WP17, task CC4): from every tile's Phase A
//! metadata ([`crate::tile_metadata`]) to the per-tile tables [`crate::TileLabels`]
//! reads. Pieces (a tile's local labels on a face toward a neighbouring tile) that touch
//! across a tile boundary are joined; every group of joined pieces is one object.
//!
//! The numbering is tilewise-ccl's: tiles in the order given, each tile's touching
//! labels ascending; a group takes the next id (from 1) where one of its pieces first
//! appears; after all groups, each tile's other labels (they touch no neighbouring tile's
//! foreground) take the next ids, tile by tile, ascending.

use crate::pool;
use crate::ReadError;
use rayon::prelude::*;

/// Integer labels in memory: `item` bytes each (1, 2, 4 or 8), native byte order,
/// `signed` or not. Labels are never negative.
#[derive(Clone, Copy)]
pub struct Ints<'a> {
    pub bytes: &'a [u8],
    pub item: usize,
    pub signed: bool,
}

impl Ints<'_> {
    pub fn len(&self) -> usize {
        self.bytes.len() / self.item.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The labels as u32 into `out` (resized); an error for a negative one or one above
    /// u32's range.
    fn to_u32(self, out: &mut Vec<u32>) -> Result<(), ReadError> {
        out.clear();
        out.reserve(self.len());
        macro_rules! conv {
            ($t:ty, $n:expr) => {{
                for c in self.bytes.chunks_exact($n) {
                    let v = <$t>::from_ne_bytes(c.try_into().unwrap());
                    out.push(u32::try_from(v).map_err(|_| {
                        ReadError::new(format!("a label of {v}: labels are 0 to {}", u32::MAX))
                    })?);
                }
            }};
        }
        match (self.item, self.signed) {
            (1, false) => out.extend(self.bytes.iter().map(|&v| u32::from(v))),
            (2, false) => out.extend(
                self.bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u32::from(u16::from_ne_bytes(*c))),
            ),
            (4, false) => out.extend(
                self.bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_ne_bytes(*c)),
            ),
            (8, false) => conv!(u64, 8),
            (1, true) => conv!(i8, 1),
            (2, true) => conv!(i16, 2),
            (4, true) => conv!(i32, 4),
            (8, true) => conv!(i64, 8),
            (item, _) => {
                return Err(ReadError::new(format!(
                    "labels of {item} bytes: 1, 2, 4 or 8"
                )))
            }
        }
        if !self.bytes.len().is_multiple_of(self.item) {
            return Err(ReadError::new(format!(
                "{} bytes are not a whole number of {}-byte labels",
                self.bytes.len(),
                self.item
            )));
        }
        Ok(())
    }
}

/// One tile's face toward a neighbouring tile: the neighbour's direction (-1, 0 or 1 per
/// axis), the face's shape (the tile's extent along every axis the direction is 0 on, in
/// order) and the tile's labels on it, in C order.
pub struct FaceIn<'a> {
    pub offset: Vec<i8>,
    pub shape: Vec<usize>,
    pub labels: Ints<'a>,
}

/// One tile's Phase A metadata: its grid index, its components (local labels 1..=n), its
/// touching labels (ascending) and its faces.
pub struct TileIn<'a> {
    pub index: Vec<u64>,
    pub n: u64,
    pub touching: Ints<'a>,
    pub faces: Vec<FaceIn<'a>>,
}

/// The reconciliation's result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tables {
    /// every tile's table, one after another in the order given: tile k's starts at
    /// `offsets[k]` and holds n_k + 1 ids (the background's 0 first)
    pub values: Vec<i64>,
    pub offsets: Vec<usize>,
    /// groups of joined pieces (objects that touch a neighbouring tile's face)
    pub n_groups: u64,
    /// distinct (piece, piece) pairs that touch across a tile boundary
    pub n_edges: u64,
    /// labels that touch no neighbouring tile's foreground
    pub n_interior: u64,
    /// pieces: labels on a face toward a neighbouring tile
    pub n_pieces: u64,
    /// groups whose pieces lie in one tile, in 2 or more, in more than 3; the most tiles
    /// one group spans
    pub groups_single: u64,
    pub groups_crossing: u64,
    pub groups_crossing_gt3: u64,
    pub max_span: u64,
}

impl Tables {
    /// every object: groups and interior labels
    pub fn n_final(&self) -> u64 {
        self.n_groups + self.n_interior
    }
}

/// The transverse shifts at which two facing faces touch: o in {-1, 0, 1}^n with at most
/// `budget` nonzero values, in C order (tilewise-ccl's `_transverse_offsets`).
fn shifts(n: usize, budget: usize) -> Vec<Vec<i8>> {
    let total = 3usize.pow(n as u32);
    (0..total)
        .map(|mut k| {
            let mut o = vec![0i8; n];
            for a in (0..n).rev() {
                o[a] = (k % 3) as i8 - 1;
                k /= 3;
            }
            o
        })
        .filter(|o| o.iter().filter(|v| **v != 0).count() <= budget)
        .collect()
}

/// The (a, b) label pairs, both nonzero, of faces `fa` and `fb` (one `shape`) where
/// element p of A meets element p + shift of B, for every shift: sorted, each once.
fn face_pairs(fa: &[u32], fb: &[u32], shape: &[usize], shifts: &[Vec<i8>], out: &mut Vec<u64>) {
    out.clear();
    let n = shape.len();
    let mut strides = vec![1usize; n];
    for a in (0..n.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * shape[a + 1];
    }
    for o in shifts {
        // the box of A's positions whose partner lies inside B
        let lo: Vec<usize> = (0..n).map(|a| usize::from(o[a] < 0)).collect();
        let hi: Vec<usize> = (0..n)
            .map(|a| {
                if o[a] > 0 {
                    shape[a].saturating_sub(1)
                } else {
                    shape[a]
                }
            })
            .collect();
        if (0..n).any(|a| lo[a] >= hi[a]) {
            continue;
        }
        let delta: isize = (0..n).map(|a| o[a] as isize * strides[a] as isize).sum();
        let mut last = u64::MAX;
        let mut push = |pa: usize| {
            let (x, y) = (fa[pa], fb[(pa as isize + delta) as usize]);
            if x != 0 && y != 0 {
                let key = (u64::from(x) << 32) | u64::from(y);
                // a component is a run of one label along the face: skip repeats
                if key != last {
                    out.push(key);
                    last = key;
                }
            }
        };
        if n == 0 {
            push(0);
            continue;
        }
        // odometer over every axis but the last; the last runs contiguous
        let mut pos = lo.clone();
        'rows: loop {
            let base: usize = (0..n - 1).map(|a| pos[a] * strides[a]).sum();
            for p in base + lo[n - 1]..base + hi[n - 1] {
                push(p);
            }
            let mut a = n - 1;
            loop {
                if a == 0 {
                    break 'rows;
                }
                a -= 1;
                pos[a] += 1;
                if pos[a] < hi[a] {
                    break;
                }
                pos[a] = lo[a];
            }
        }
    }
    out.sort_unstable();
    out.dedup();
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let up = parent[parent[x as usize] as usize];
        parent[x as usize] = up; // path halving
        x = up;
    }
    x
}

/// Every tile's table from the tiles' Phase A metadata (`tiles` in any order; their
/// numbering follows it), for a grid of `grid` tiles and `connectivity` 1 to ndim.
/// `threads`: tiles compared at once.
pub fn reconcile(
    tiles: &[TileIn<'_>],
    grid: &[u64],
    connectivity: usize,
    threads: usize,
) -> Result<Tables, ReadError> {
    let ndim = grid.len();
    if ndim == 0 || !(1..=ndim).contains(&connectivity) {
        return Err(ReadError::new(format!(
            "connectivity {connectivity} for {ndim} dimensions: 1 to {ndim}"
        )));
    }
    let n_grid: u64 = grid.iter().product();
    // tile k's place in the grid (C order) -> k
    let mut at = vec![usize::MAX; n_grid as usize];
    let ordinal = |idx: &[u64]| -> Option<usize> {
        if idx.len() != ndim || idx.iter().zip(grid).any(|(i, g)| i >= g) {
            return None;
        }
        Some(idx.iter().zip(grid).fold(0u64, |acc, (i, g)| acc * g + i) as usize)
    };
    let mut touching: Vec<Vec<u32>> = Vec::with_capacity(tiles.len());
    let mut piece_at = Vec::with_capacity(tiles.len() + 1);
    piece_at.push(0usize);
    for (k, t) in tiles.iter().enumerate() {
        let o = ordinal(&t.index).ok_or_else(|| {
            ReadError::new(format!("tile {:?} outside a grid of {grid:?}", t.index))
        })?;
        if at[o] != usize::MAX {
            return Err(ReadError::new(format!("tile {:?} given twice", t.index)));
        }
        at[o] = k;
        if t.n > u64::from(u32::MAX - 1) {
            return Err(ReadError::new(format!(
                "tile {:?}: {} labels, at most {}",
                t.index,
                t.n,
                u32::MAX - 1
            )));
        }
        let mut ids = Vec::new();
        t.touching.to_u32(&mut ids)?;
        if ids.windows(2).any(|w| w[0] >= w[1])
            || ids.first().is_some_and(|&v| v == 0)
            || ids.last().is_some_and(|&v| u64::from(v) > t.n)
        {
            return Err(ReadError::new(format!(
                "tile {:?}: touching labels must ascend within 1..={}",
                t.index, t.n
            )));
        }
        piece_at.push(piece_at[k] + ids.len());
        touching.push(ids);
    }
    let n_pieces = piece_at[tiles.len()];
    if n_pieces >= u32::MAX as usize {
        return Err(ReadError::new(format!("{n_pieces} pieces: too many")));
    }

    // the directions each tile pair is compared along once: first nonzero value > 0
    let directions: Vec<Vec<i8>> = crate::labels::neighbour_offsets(ndim, connectivity)
        .into_iter()
        .filter(|d| d.iter().find(|v| **v != 0).is_some_and(|v| *v > 0))
        .collect();
    let shift_sets: Vec<Vec<Vec<i8>>> = directions
        .iter()
        .map(|d| {
            let n_delta = d.iter().filter(|v| **v != 0).count();
            shifts(ndim - n_delta, connectivity - n_delta)
        })
        .collect();

    // per tile: its distinct edges to later neighbours, as (piece, piece)
    let per_tile = |k: usize| -> Result<(Vec<(u32, u32)>, u64), ReadError> {
        let t = &tiles[k];
        let (mut fa, mut fb, mut keys) = (Vec::new(), Vec::new(), Vec::new());
        let mut edges = Vec::new();
        let mut n_edges = 0u64;
        for (d, sh) in directions.iter().zip(&shift_sets) {
            let nb: Option<Vec<u64>> = t
                .index
                .iter()
                .zip(d)
                .map(|(&i, &o)| i.checked_add_signed(i64::from(o)))
                .collect();
            let Some(k2) = nb.and_then(|nb| ordinal(&nb)).map(|o| at[o]) else {
                continue;
            };
            if k2 == usize::MAX {
                continue;
            }
            let back: Vec<i8> = d.iter().map(|v| -v).collect();
            let (Some(a), Some(b)) = (
                t.faces.iter().find(|f| f.offset == *d),
                tiles[k2].faces.iter().find(|f| f.offset == back),
            ) else {
                continue;
            };
            let count: usize = a.shape.iter().product();
            let rank = sh.first().map_or(0, Vec::len);
            if a.shape.len() != rank
                || a.shape != b.shape
                || a.labels.len() != count
                || b.labels.len() != count
            {
                return Err(ReadError::new(format!(
                    "tiles {:?} and {:?}: facing faces of {:?} and {:?} with {} and {} labels",
                    t.index,
                    tiles[k2].index,
                    a.shape,
                    b.shape,
                    a.labels.len(),
                    b.labels.len()
                )));
            }
            a.labels.to_u32(&mut fa)?;
            b.labels.to_u32(&mut fb)?;
            face_pairs(&fa, &fb, &a.shape, sh, &mut keys);
            n_edges += keys.len() as u64;
            let (ta, tb) = (&touching[k], &touching[k2]);
            for key in &keys {
                let (x, y) = ((key >> 32) as u32, *key as u32);
                let piece = |ids: &[u32], base: usize, v: u32, tile: &[u64]| {
                    ids.binary_search(&v)
                        .map(|j| (base + j) as u32)
                        .map_err(|_| {
                            ReadError::new(format!(
                                "tile {tile:?}: label {v} on a face but not among its touching labels"
                            ))
                        })
                };
                edges.push((
                    piece(ta, piece_at[k], x, &t.index)?,
                    piece(tb, piece_at[k2], y, &tiles[k2].index)?,
                ));
            }
        }
        Ok((edges, n_edges))
    };
    let found: Vec<(Vec<(u32, u32)>, u64)> = if threads > 1 && tiles.len() > 1 {
        pool::install(threads, || {
            (0..tiles.len())
                .into_par_iter()
                .map(per_tile)
                .collect::<Result<Vec<_>, _>>()
        })??
    } else {
        (0..tiles.len())
            .map(per_tile)
            .collect::<Result<Vec<_>, _>>()?
    };

    let mut parent: Vec<u32> = (0..n_pieces as u32).collect();
    let mut size = vec![1u32; n_pieces];
    let mut n_edges = 0u64;
    for (edges, n) in &found {
        n_edges += n;
        for &(a, b) in edges {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                let (big, small) = if size[ra as usize] >= size[rb as usize] {
                    (ra, rb)
                } else {
                    (rb, ra)
                };
                parent[small as usize] = big;
                size[big as usize] += size[small as usize];
            }
        }
    }
    drop(found);

    // groups numbered where a piece of theirs first appears; spans counted on the way
    // (a tile's pieces come together, so a group's tiles are counted once each)
    let mut dense = vec![0u32; n_pieces]; // root -> group id
    let mut last_tile = vec![usize::MAX; n_pieces]; // by group id - 1
    let mut span = vec![0u32; n_pieces];
    let mut group_of = vec![0u32; n_pieces];
    let mut n_groups = 0u32;
    for k in 0..tiles.len() {
        for (i, slot) in group_of
            .iter_mut()
            .enumerate()
            .take(piece_at[k + 1])
            .skip(piece_at[k])
        {
            let r = find(&mut parent, i as u32) as usize;
            if dense[r] == 0 {
                n_groups += 1;
                dense[r] = n_groups;
            }
            let g = dense[r];
            *slot = g;
            let gi = g as usize - 1;
            if last_tile[gi] != k {
                last_tile[gi] = k;
                span[gi] += 1;
            }
        }
    }
    let spans = &span[..n_groups as usize];

    let mut offsets = Vec::with_capacity(tiles.len());
    let total: usize = tiles.iter().map(|t| t.n as usize + 1).sum();
    let mut values = vec![0i64; total];
    let mut next_interior = i64::from(n_groups) + 1;
    let mut at_value = 0usize;
    let mut n_interior = 0u64;
    for (k, t) in tiles.iter().enumerate() {
        offsets.push(at_value);
        let table = &mut values[at_value..at_value + t.n as usize + 1];
        let ids = &touching[k];
        let mut j = 0usize;
        for (lid, value) in table.iter_mut().enumerate().skip(1) {
            if j < ids.len() && ids[j] as usize == lid {
                *value = i64::from(group_of[piece_at[k] + j]);
                j += 1;
            } else {
                *value = next_interior;
                next_interior += 1;
                n_interior += 1;
            }
        }
        at_value += t.n as usize + 1;
    }

    Ok(Tables {
        values,
        offsets,
        n_groups: u64::from(n_groups),
        n_edges,
        n_interior,
        n_pieces: n_pieces as u64,
        groups_single: spans.iter().filter(|&&s| s == 1).count() as u64,
        groups_crossing: spans.iter().filter(|&&s| s >= 2).count() as u64,
        groups_crossing_gt3: spans.iter().filter(|&&s| s > 3).count() as u64,
        max_span: spans.iter().copied().max().map_or(0, u64::from),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ints(v: &[u32]) -> Ints<'_> {
        // SAFETY: u32s viewed as bytes
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        Ints {
            bytes,
            item: 4,
            signed: false,
        }
    }

    #[test]
    fn shifts_follow_the_budget() {
        assert_eq!(shifts(2, 0), vec![vec![0, 0]]);
        assert_eq!(shifts(2, 1).len(), 5);
        assert_eq!(shifts(2, 2).len(), 9);
        assert_eq!(shifts(0, 0), vec![Vec::<i8>::new()]);
    }

    #[test]
    fn pairs_at_every_shift() {
        // faces of 2 x 3; B shifted by one along the last axis meets A's next label
        let fa = [1, 1, 0, 0, 2, 2];
        let fb = [3, 0, 4, 0, 0, 5];
        let mut out = Vec::new();
        face_pairs(&fa, &fb, &[2, 3], &[vec![0, 0]], &mut out);
        assert_eq!(out, vec![(1u64 << 32) | 3, (2u64 << 32) | 5]);
        face_pairs(&fa, &fb, &[2, 3], &shifts(2, 1), &mut out);
        // (-1,0): A[1,2]=2 meets B[0,2]=4; (0,-1): A[0,1]=1 meets B[0,0]=3; (0,1):
        // A[0,1]=1 meets B[0,2]=4 and A[1,1]=2 meets B[1,2]=5; (1,0): nothing
        assert_eq!(
            out,
            vec![
                (1u64 << 32) | 3,
                (1u64 << 32) | 4,
                (2u64 << 32) | 4,
                (2u64 << 32) | 5
            ]
        );
    }

    #[test]
    fn two_tiles_one_object() {
        // a 1-D grid of two tiles: tile 0 with labels 1, 2 and tile 1 with labels 1..3;
        // tile 0's label 2 meets tile 1's label 1 at their shared face
        let t0 = [2u32];
        let t1 = [1u32];
        let f0 = [2u32];
        let f1 = [1u32];
        let tiles = vec![
            TileIn {
                index: vec![0],
                n: 2,
                touching: ints(&t0),
                faces: vec![FaceIn {
                    offset: vec![1],
                    shape: vec![],
                    labels: ints(&f0),
                }],
            },
            TileIn {
                index: vec![1],
                n: 3,
                touching: ints(&t1),
                faces: vec![FaceIn {
                    offset: vec![-1],
                    shape: vec![],
                    labels: ints(&f1),
                }],
            },
        ];
        let t = reconcile(&tiles, &[2], 1, 1).unwrap();
        assert_eq!(t.n_groups, 1);
        assert_eq!(t.n_edges, 1);
        assert_eq!(t.n_interior, 3);
        assert_eq!(t.offsets, vec![0, 3]);
        // group 1; interior: tile 0 label 1 -> 2; tile 1 labels 2, 3 -> 3, 4
        assert_eq!(t.values, vec![0, 2, 1, 0, 1, 3, 4]);
        assert_eq!((t.groups_single, t.groups_crossing, t.max_span), (0, 1, 2));
    }
}
