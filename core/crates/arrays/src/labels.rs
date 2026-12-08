//! Labels of a tiled mask as a lazy view (Workplan WP15, task DR7 step 8): what
//! tilewise-ccl's Phase B computes. The mask is cut into tiles of `tile` elements (the
//! last ones clipped at the array's end); each tile's foreground (`v > 0`) is labeled on
//! its own as scipy.ndimage.label labels it ([`dyna_zarr_filters::label`]), and its
//! local labels are mapped through that tile's table (from tilewise-ccl's Phase A) to
//! the final labels. A region is read as the tiles it overlaps, every tile whole (the
//! local labels depend on the whole tile), in parallel.

use dyna_zarr_filters as fl;

use crate::dtype::DType;
use crate::out::Out;
use crate::pool::pieces;
use crate::source::{c_strides, read_vec, region, Source, SourceRef, SMALL};
use crate::ReadError;

/// A tiled mask's final labels.
pub struct TileLabels {
    src: SourceRef,
    tile: Vec<u64>,
    grid: Vec<u64>,
    connectivity: usize,
    /// every tile's table, one after another (tiles in C order of the tile grid)
    tables: Vec<i64>,
    /// where tile k's table starts in `tables` (and, at k + 1, ends)
    offsets: Vec<usize>,
    out_t: DType,
}

impl TileLabels {
    /// Labels of `src` (any numeric or bool type; foreground where `v > 0`) in tiles of
    /// `tile`, with scipy's structure of `connectivity`; tile k's local label l becomes
    /// `tables[offsets[k] + l]`, written as `out_t` (int32 or int64).
    pub fn new(
        src: SourceRef,
        tile: &[u64],
        connectivity: usize,
        tables: Vec<i64>,
        offsets: Vec<usize>,
        out_t: DType,
    ) -> Result<Self, ReadError> {
        let shape = src.shape();
        let n = shape.len();
        if n == 0 || tile.len() != n || tile.contains(&0) {
            return Err(ReadError::new(format!(
                "tiles of {tile:?} for an array of shape {shape:?}"
            )));
        }
        if !matches!(out_t, DType::Int32 | DType::Int64) {
            return Err(ReadError::new(format!(
                "labels as {}: use int32 or int64",
                out_t.name()
            )));
        }
        if src.dtype().is_complex() {
            return Err(ReadError::new(format!(
                "a mask of {} (complex numbers have no foreground)",
                src.dtype().name()
            )));
        }
        let grid: Vec<u64> = shape
            .iter()
            .zip(tile)
            .map(|(s, t)| s.div_ceil(*t))
            .collect();
        let count = grid.iter().product::<u64>() as usize;
        if offsets.len() != count + 1
            || offsets[0] != 0
            || offsets.windows(2).any(|w| w[1] < w[0] + 1)
            || offsets[count] != tables.len()
        {
            return Err(ReadError::new(format!(
                "tables for {count} tiles: {} offsets, ending at {} of {} entries (each \
                 table holds at least the background's entry)",
                offsets.len(),
                offsets.last().copied().unwrap_or(0),
                tables.len()
            )));
        }
        if out_t == DType::Int32
            && tables
                .iter()
                .any(|&v| v < i32::MIN as i64 || v > i32::MAX as i64)
        {
            return Err(ReadError::new(
                "a label above int32's range for int32 labels".to_string(),
            ));
        }
        Ok(Self {
            src,
            tile: tile.to_vec(),
            grid,
            connectivity,
            tables,
            offsets,
            out_t,
        })
    }

    /// The tiles (grid indices) a region overlaps.
    fn tiles_of(&self, start: &[u64], r: &[u64]) -> Vec<Vec<u64>> {
        let n = r.len();
        if r.contains(&0) {
            return Vec::new();
        }
        let lo: Vec<u64> = (0..n).map(|a| start[a] / self.tile[a]).collect();
        let hi: Vec<u64> = (0..n)
            .map(|a| (start[a] + r[a] - 1) / self.tile[a])
            .collect();
        let mut out = Vec::new();
        let mut t = lo.clone();
        loop {
            out.push(t.clone());
            let mut a = n;
            loop {
                if a == 0 {
                    return out;
                }
                a -= 1;
                t[a] += 1;
                if t[a] <= hi[a] {
                    break;
                }
                t[a] = lo[a];
            }
        }
    }

    /// Tile `t`'s core (start, stop).
    fn core(&self, t: &[u64]) -> (Vec<u64>, Vec<u64>) {
        let shape = self.src.shape();
        let s: Vec<u64> = t.iter().zip(&self.tile).map(|(i, w)| i * w).collect();
        let e: Vec<u64> = (0..t.len())
            .map(|a| (s[a] + self.tile[a]).min(shape[a]))
            .collect();
        (s, e)
    }

    /// Tile `t`'s position in C order of the grid.
    fn flat(&self, t: &[u64]) -> usize {
        t.iter()
            .zip(&self.grid)
            .fold(0u64, |acc, (i, g)| acc * g + i) as usize
    }

    /// Tile `t` labeled and mapped, the part of it inside the region at `start` written
    /// into `out`.
    fn one(
        &self,
        t: &[u64],
        start: &[u64],
        r: &[u64],
        out: &Out,
        threads: usize,
    ) -> Result<(), ReadError> {
        let n = t.len();
        let (cs, ce) = self.core(t);
        let fg = foreground(self.src.as_ref(), &cs, &ce, threads)?;
        let cshape: Vec<usize> = (0..n).map(|a| (ce[a] - cs[a]) as usize).collect();
        let (lab, count) = fl::label(&fg, &cshape, self.connectivity).map_err(ReadError::filter)?;
        drop(fg);
        let k = self.flat(t);
        let table = &self.tables[self.offsets[k]..self.offsets[k + 1]];
        if count as usize >= table.len() {
            return Err(ReadError::new(format!(
                "tile {t:?} has {count} components but a table of {} labels: the tables \
                 do not come from this mask (tilewise-ccl's Phase A)",
                table.len() - 1
            )));
        }
        // the part of the core inside the region
        let is: Vec<u64> = (0..n).map(|a| cs[a].max(start[a])).collect();
        let ie: Vec<u64> = (0..n).map(|a| ce[a].min(start[a] + r[a])).collect();
        let ir: Vec<u64> = (0..n).map(|a| ie[a] - is[a]).collect();
        let cstr = c_strides(&cshape.iter().map(|&v| v as u64).collect::<Vec<_>>(), 1);
        // the intersection's first element in the core, and the core's strides in bytes
        let first: usize = (0..n).map(|a| (is[a] - cs[a]) as usize * cstr[a]).sum();
        let at: Vec<u64> = (0..n).map(|a| out.at[a] + is[a] - start[a]).collect();
        let dst = out.moved(at);
        let item = self.out_t.size();
        let strides: Vec<usize> = cstr.iter().map(|s| s * item).collect();
        let mut lab = lab;
        match self.out_t {
            DType::Int32 => {
                // mapped in place: an int32 label has the size of a local one
                for l in lab.iter_mut() {
                    *l = table[*l as usize] as i32 as u32;
                }
                // SAFETY: u32 elements viewed as their bytes
                let bytes =
                    unsafe { std::slice::from_raw_parts(lab.as_ptr() as *const u8, lab.len() * 4) };
                dst.copy_from(&ir, &bytes[first * 4..], &strides, 4, None);
            }
            _ => {
                let v: Vec<i64> = lab.iter().map(|&l| table[l as usize]).collect();
                drop(lab);
                // SAFETY: i64 elements viewed as their bytes
                let bytes =
                    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) };
                dst.copy_from(&ir, &bytes[first * 8..], &strides, 8, None);
            }
        }
        Ok(())
    }

    /// The most one tile holds while it is read and labeled.
    fn tile_cost(&self, t: &[u64], threads: usize) -> Result<u64, ReadError> {
        let n = t.len();
        let (cs, ce) = self.core(t);
        let voxels: u64 = (0..n).map(|a| ce[a] - cs[a]).product();
        let raw = voxels * self.src.dtype().size() as u64;
        let reading = raw + voxels + self.src.cost(&cs, &ce, threads)?;
        let labeling = voxels + fl::label_bytes(voxels as usize);
        // int64 labels are mapped into a buffer of the core beside the local ones
        let mapped = if self.out_t == DType::Int64 {
            voxels * 8
        } else {
            0
        };
        let writing = fl::label_bytes(voxels as usize) + mapped;
        Ok(reading.max(labeling).max(writing) + SMALL)
    }
}

/// The foreground of the region `s .. e` of `src`: `v > 0` in the mask's type.
fn foreground(
    src: &dyn Source,
    s: &[u64],
    e: &[u64],
    threads: usize,
) -> Result<Vec<u8>, ReadError> {
    macro_rules! fg {
        ($t:ty, $zero:expr) => {
            read_vec::<$t>(src, s, e, threads)?
                .into_iter()
                .map(|v| u8::from(v > $zero))
                .collect()
        };
    }
    Ok(match src.dtype() {
        DType::Bool | DType::UInt8 => fg!(u8, 0),
        DType::Int8 => fg!(i8, 0),
        DType::Int16 => fg!(i16, 0),
        DType::Int32 => fg!(i32, 0),
        DType::Int64 => fg!(i64, 0),
        DType::UInt16 => fg!(u16, 0),
        DType::UInt32 => fg!(u32, 0),
        DType::UInt64 => fg!(u64, 0),
        DType::Float16 => read_vec::<u16>(src, s, e, threads)?
            .into_iter()
            .map(|b| u8::from(half::f16::from_bits(b).to_f32() > 0.0))
            .collect(),
        DType::Float32 => fg!(f32, 0.0),
        DType::Float64 => fg!(f64, 0.0),
        other => {
            return Err(ReadError::new(format!("a mask of {}", other.name())));
        }
    })
}

/// A tile's mask and labels in [`tile_metadata`], handed on from one tile to the next.
/// Fresh buffers per tile cost page faults and the kernel's zeroing of new pages, which
/// the threads contend for: on 8 hyperthreads of 4 cores, 8 workers were slower than 4.
#[derive(Default)]
struct Scratch {
    fg: Vec<u8>,
    lab: Vec<u32>,
}

/// [`foreground`] into `fg`, in its memory for masks of one byte per element (a read
/// writes every element of its region, so nothing of the tile before stays).
fn foreground_into(
    src: &dyn Source,
    s: &[u64],
    e: &[u64],
    threads: usize,
    fg: &mut Vec<u8>,
) -> Result<(), ReadError> {
    match src.dtype() {
        DType::Bool | DType::UInt8 => {
            let r = region(src.shape(), s, e)?;
            fg.resize(r.iter().product::<u64>() as usize, 0);
            {
                let out = Out::new(&mut fg[..], &r, &vec![0; r.len()], src.dtype())?;
                src.read_into(s, e, &out, threads)?;
            }
            for v in fg.iter_mut() {
                *v = u8::from(*v > 0);
            }
        }
        _ => *fg = foreground(src, s, e, threads)?,
    }
    Ok(())
}

/// One tile of tilewise-ccl's Phase A ([`tile_metadata`]).
#[derive(Debug)]
pub struct TileMeta {
    /// the tile's components (local labels 1..=n)
    pub n: u32,
    /// the local labels on a face toward a neighbouring tile, ascending
    pub touching: Vec<u32>,
    /// the tile's labels on each face toward a neighbouring tile that holds foreground
    pub slabs: Vec<Slab>,
    /// each local label's size and bounding box, in the array's coordinates (with
    /// `properties`)
    pub extents: Option<fl::Extents>,
}

/// A tile's labels on its face toward one neighbouring tile.
#[derive(Debug)]
pub struct Slab {
    /// the neighbour's direction: -1, 0 or 1 per axis
    pub offset: Vec<i8>,
    /// the face's shape: the tile's extent along every axis the offset is 0 on
    pub shape: Vec<usize>,
    /// bytes per label: 1, 2 or 4, the narrowest unsigned type that holds n
    pub item: usize,
    /// the labels in C order, little-endian
    pub data: Vec<u8>,
}

/// The directions of the neighbouring tiles that `connectivity` joins across: every
/// offset in {-1, 0, 1}^ndim with 1 to `connectivity` nonzero values, in C order
/// (tilewise-ccl's `neighbor_offsets`).
pub(crate) fn neighbour_offsets(ndim: usize, connectivity: usize) -> Vec<Vec<i8>> {
    let mut out = Vec::new();
    let mut d = vec![-1i8; ndim];
    loop {
        let nonzero = d.iter().filter(|v| **v != 0).count();
        if (1..=connectivity).contains(&nonzero) {
            out.push(d.clone());
        }
        let mut a = ndim;
        loop {
            if a == 0 {
                return out;
            }
            a -= 1;
            if d[a] < 1 {
                d[a] += 1;
                break;
            }
            d[a] = -1;
        }
    }
}

/// The labels of `lab` (a tile of `shape`) on its face toward `offset`: the first index
/// along an axis the offset is -1 on, the last along one it is 1 on, all along the
/// others (tilewise-ccl's `_boundary_slab`), as u32 in C order.
fn face(lab: &[u32], shape: &[usize], offset: &[i8]) -> (Vec<usize>, Vec<u32>) {
    let n = shape.len();
    let start: Vec<usize> = (0..n)
        .map(|a| if offset[a] > 0 { shape[a] - 1 } else { 0 })
        .collect();
    let ext: Vec<usize> = (0..n)
        .map(|a| if offset[a] == 0 { shape[a] } else { 1 })
        .collect();
    let mut strides = vec![1usize; n];
    for a in (0..n - 1).rev() {
        strides[a] = strides[a + 1] * shape[a + 1];
    }
    let inner = ext[n - 1];
    let total: usize = ext.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut at = vec![0usize; n - 1];
    if total > 0 {
        loop {
            let base: usize = (0..n)
                .map(|a| (start[a] + if a < n - 1 { at[a] } else { 0 }) * strides[a])
                .sum();
            out.extend_from_slice(&lab[base..base + inner]);
            let mut a = n - 1;
            loop {
                if a == 0 {
                    let shape = (0..n)
                        .filter(|&a| offset[a] == 0)
                        .map(|a| shape[a])
                        .collect();
                    return (shape, out);
                }
                a -= 1;
                at[a] += 1;
                if at[a] < ext[a] {
                    break;
                }
                at[a] = 0;
            }
        }
    }
    (
        (0..n)
            .filter(|&a| offset[a] == 0)
            .map(|a| shape[a])
            .collect(),
        out,
    )
}

/// tilewise-ccl's Phase A (Workplan WP17, task CC3): `src` (foreground where `v > 0`) cut
/// into tiles of `tile` (the last ones clipped at the array's end), every tile labeled on
/// its own as scipy.ndimage.label labels it with `connectivity` (the labels
/// [`TileLabels`] reads again in Phase B), its faces toward the neighbouring tiles cut
/// out, and with `properties` each local label's size and bounding box. Tiles run in
/// parallel on `threads`, as many at once as there are threads (each holds its mask,
/// its labels and the read's buffers, as [`TileLabels`] does per tile). The tiles in C
/// order of the tile grid.
pub fn tile_metadata(
    src: &dyn Source,
    tile: &[u64],
    connectivity: usize,
    properties: bool,
    threads: usize,
) -> Result<Vec<TileMeta>, ReadError> {
    let shape = src.shape().to_vec();
    let n = shape.len();
    if n == 0 || tile.len() != n || tile.contains(&0) {
        return Err(ReadError::new(format!(
            "tiles of {tile:?} for an array of shape {shape:?}"
        )));
    }
    if src.dtype().is_complex() {
        return Err(ReadError::new(format!(
            "a mask of {} (complex numbers have no foreground)",
            src.dtype().name()
        )));
    }
    // generate_binary_structure raises a connectivity below 1 to 1
    let connectivity = connectivity.max(1);
    let grid: Vec<u64> = shape
        .iter()
        .zip(tile)
        .map(|(s, t)| s.div_ceil(*t))
        .collect();
    let count = grid.iter().product::<u64>() as usize;
    let offsets = neighbour_offsets(n, connectivity);
    let results: Vec<std::sync::Mutex<Option<TileMeta>>> =
        (0..count).map(|_| std::sync::Mutex::new(None)).collect();
    // the buffers of the tiles open at once, each handed on to the next tile (at most
    // as many as tiles run at once; dropped when the call returns)
    let spare: std::sync::Mutex<Vec<Scratch>> = std::sync::Mutex::new(Vec::new());
    pieces(count, threads, |k, each| {
        // tile k's grid index, start and stop
        let mut t = vec![0u64; n];
        let mut rest = k as u64;
        for a in (0..n).rev() {
            t[a] = rest % grid[a];
            rest /= grid[a];
        }
        let s: Vec<u64> = (0..n).map(|a| t[a] * tile[a]).collect();
        let e: Vec<u64> = (0..n).map(|a| (s[a] + tile[a]).min(shape[a])).collect();
        let cshape: Vec<usize> = (0..n).map(|a| (e[a] - s[a]) as usize).collect();
        let mut sc = spare.lock().unwrap().pop().unwrap_or_default();
        foreground_into(src, &s, &e, each, &mut sc.fg)?;
        sc.lab.resize(sc.fg.len(), 0);
        let count = fl::label_into(&sc.fg, &cshape, connectivity, &mut sc.lab)
            .map_err(ReadError::filter)?;
        let lab = &sc.lab[..];
        let item = if count <= u8::MAX as u32 {
            1
        } else if count <= u16::MAX as u32 {
            2
        } else {
            4
        };
        let mut touch = vec![false; count as usize + 1];
        let mut slabs = Vec::new();
        if count > 0 {
            for off in &offsets {
                let inside = (0..n).all(|a| {
                    let v = t[a] as i64 + off[a] as i64;
                    v >= 0 && v < grid[a] as i64
                });
                if !inside {
                    continue;
                }
                let (fshape, vals) = face(lab, &cshape, off);
                if !vals.iter().any(|&v| v != 0) {
                    continue;
                }
                let mut data = Vec::with_capacity(vals.len() * item);
                for &v in &vals {
                    touch[v as usize] = true;
                    data.extend_from_slice(&v.to_le_bytes()[..item]);
                }
                slabs.push(Slab {
                    offset: off.clone(),
                    shape: fshape,
                    item,
                    data,
                });
            }
            touch[0] = false;
        }
        let touching = (1..=count).filter(|&l| touch[l as usize]).collect();
        let extents = if properties {
            let mut x = fl::label_extents(lab, &cshape, count).map_err(ReadError::filter)?;
            for l in 1..=count as usize {
                if x.areas[l] > 0 {
                    for (a, &origin) in s.iter().enumerate() {
                        x.lo[l * n + a] += origin;
                        x.hi[l * n + a] += origin;
                    }
                }
            }
            Some(x)
        } else {
            None
        };
        spare.lock().unwrap().push(sc);
        *results[k].lock().unwrap() = Some(TileMeta {
            n: count,
            touching,
            slabs,
            extents,
        });
        Ok(())
    })?;
    Ok(results
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("every tile ran"))
        .collect())
}

impl Source for TileLabels {
    fn stores(&self, out: &mut Vec<std::sync::Arc<crate::ReadStore>>) {
        self.src.stores(out)
    }
    fn shape(&self) -> &[u64] {
        self.src.shape()
    }
    fn dtype(&self) -> DType {
        self.out_t
    }
    fn grid(&self) -> Option<Vec<u64>> {
        Some(self.tile.clone())
    }

    fn read_into(
        &self,
        start: &[u64],
        stop: &[u64],
        out: &Out,
        threads: usize,
    ) -> Result<(), ReadError> {
        let r = region(self.src.shape(), start, stop)?;
        out.check(&r, self.out_t)?;
        let tiles = self.tiles_of(start, &r);
        pieces(tiles.len(), threads, |k, each| {
            self.one(&tiles[k], start, &r, out, each)
        })
    }

    fn cost(&self, start: &[u64], stop: &[u64], threads: usize) -> Result<u64, ReadError> {
        let r = region(self.src.shape(), start, stop)?;
        let tiles = self.tiles_of(start, &r);
        let (open, each) = crate::pool::piece_plan(tiles.len(), threads);
        let mut worst = 0u64;
        for t in &tiles {
            worst = worst.max(self.tile_cost(t, each)?);
        }
        Ok(worst * open as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::read;
    use std::sync::Arc;

    struct Mem {
        shape: Vec<u64>,
        data: Vec<u8>,
    }

    impl Source for Mem {
        fn shape(&self) -> &[u64] {
            &self.shape
        }
        fn dtype(&self) -> DType {
            DType::UInt8
        }
        fn read_into(
            &self,
            start: &[u64],
            stop: &[u64],
            out: &Out,
            _: usize,
        ) -> Result<(), ReadError> {
            let r = region(&self.shape, start, stop)?;
            let strides = c_strides(&self.shape, 1);
            let off: usize = start
                .iter()
                .zip(&strides)
                .map(|(s, t)| *s as usize * t)
                .sum();
            out.copy_from(&r, &self.data[off..], &strides, 1, None);
            Ok(())
        }
        fn cost(&self, _: &[u64], _: &[u64], _: usize) -> Result<u64, ReadError> {
            Ok(0)
        }
    }

    #[test]
    fn tiles_label_on_their_own_and_map_through_their_tables() {
        // 1 x 6: [1 1 0 | 1 1 1] in tiles of 3: tile 0 has one component, tile 1 one
        let src: SourceRef = Arc::new(Mem {
            shape: vec![6],
            data: vec![1, 1, 0, 1, 1, 1],
        });
        let v =
            TileLabels::new(src, &[3], 1, vec![0, 7, 0, 7], vec![0, 2, 4], DType::Int32).unwrap();
        for (s, e) in [(0u64, 6u64), (1, 5), (4, 6)] {
            let got: Vec<i32> = read(&v, &[s], &[e], 2)
                .unwrap()
                .chunks(4)
                .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
                .collect();
            let want = [7, 7, 0, 7, 7, 7];
            assert_eq!(got, want[s as usize..e as usize]);
        }
    }

    #[test]
    fn phase_a_labels_tiles_and_cuts_their_faces() {
        // 3 x 4 in tiles of 3 x 2:   1 1 | 0 1
        //                            0 0 | 0 1
        //                            1 0 | 1 1
        let src: SourceRef = Arc::new(Mem {
            shape: vec![3, 4],
            data: vec![1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1],
        });
        let m = tile_metadata(src.as_ref(), &[3, 2], 1, true, 2).unwrap();
        assert_eq!(m.len(), 2);
        // tile 0: two components, the first on the face toward tile 1
        assert_eq!((m[0].n, m[0].touching.clone()), (2, vec![1]));
        assert_eq!(m[0].slabs.len(), 1);
        assert_eq!(m[0].slabs[0].offset, vec![0, 1]);
        assert_eq!(
            (m[0].slabs[0].shape.clone(), m[0].slabs[0].item),
            (vec![3], 1)
        );
        assert_eq!(m[0].slabs[0].data, vec![1, 0, 0]);
        let x = m[0].extents.as_ref().unwrap();
        assert_eq!(x.areas, vec![3, 2, 1]);
        assert_eq!(
            (x.lo.clone(), x.hi.clone()),
            (vec![0, 0, 0, 0, 2, 0], vec![0, 0, 1, 2, 3, 1])
        );
        // tile 1: one component, its first column toward tile 0; boxes in the array's
        // coordinates
        assert_eq!((m[1].n, m[1].touching.clone()), (1, vec![1]));
        assert_eq!(m[1].slabs[0].offset, vec![0, -1]);
        assert_eq!(m[1].slabs[0].data, vec![0, 0, 1]);
        let x = m[1].extents.as_ref().unwrap();
        assert_eq!(
            (x.areas.clone(), x.lo.clone(), x.hi.clone()),
            (vec![2, 4], vec![0, 0, 0, 2], vec![0, 0, 3, 4])
        );
        // connectivity 2 also joins across the corners: still one neighbour here
        let m = tile_metadata(src.as_ref(), &[3, 2], 2, false, 1).unwrap();
        assert_eq!((m[0].n, m[1].n), (2, 1));
        assert!(m[0].extents.is_none());
        assert!(tile_metadata(src.as_ref(), &[3], 1, false, 1).is_err());
        assert!(tile_metadata(src.as_ref(), &[3, 0], 1, false, 1).is_err());
    }

    #[test]
    fn tables_that_do_not_fit_are_errors() {
        let src: SourceRef = Arc::new(Mem {
            shape: vec![6],
            data: vec![1, 0, 1, 0, 0, 0],
        });
        // tile 0 has two components, its table only one label
        let v = TileLabels::new(
            src.clone(),
            &[3],
            1,
            vec![0, 5, 0],
            vec![0, 2, 3],
            DType::Int32,
        )
        .unwrap();
        assert!(read(&v, &[0], &[6], 1).is_err());
        assert!(
            TileLabels::new(src.clone(), &[3], 1, vec![0, 5], vec![0, 2], DType::Int32).is_err()
        );
        assert!(TileLabels::new(src, &[3], 1, vec![0, 0], vec![0, 1, 2], DType::Float32).is_err());
    }
}
