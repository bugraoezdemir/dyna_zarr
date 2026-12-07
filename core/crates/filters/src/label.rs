//! Connected components as scipy.ndimage.label numbers them (Workplan WP15, task DR7
//! step 8): the structure `generate_binary_structure(ndim, connectivity)` (neighbours
//! whose offset has an L1 norm of at most `connectivity`, which scipy raises to 1 when
//! below), and the components numbered
//! 1, 2, ... in the order their first element appears in a C-order scan, which is the
//! numbering scipy's merge table produces.
//!
//! One scan in C order gives each foreground element the provisional label of a
//! neighbour already scanned (the offsets that come earlier in C order), or a new one,
//! and joins the labels it meets (union-find, the smaller label the root). A second scan
//! numbers the roots by first appearance.
//!
//! Neighbour pruning (Workplan WP17, task CC2). The scan keeps one invariant: any two
//! adjacent foreground elements already scanned are in the same set. So once the element
//! joins a neighbour `i`, a later neighbour `j` needs no check when it is adjacent to `i`
//! (then it is in `i`'s set already), or when some scanned foreground element `w` of the
//! window is adjacent to both (a witness). This is what decision-tree labelers (Wu, Otoo
//! and Suzuki; cc3d) encode by hand for 2-D and 3-D; here the adjacency and the witnesses
//! are tables built per call from the structure, for any rank whose backward window (the
//! scanned half of the 3^n block, 40 elements in 4-D) fits a 64-bit mask. On a connected
//! foreground at full connectivity one check is left per element (the element one step
//! back along the first axis touches all the others). Larger ranks take the plain scan.
//! The provisional labels are copied from the first neighbour without a find, and the
//! numbering is one pass over the union-find table (a root is the smallest label of its
//! set, which is its first element's) and a lookup per element, skipped when nothing
//! merged. Ideas only from cc3d (LGPL); this code is our own.

use crate::FilterError;

/// Union-find over provisional labels: `parent[l]`, roots point to themselves.
struct Sets {
    parent: Vec<u32>,
}

impl Sets {
    #[inline]
    fn find(&mut self, mut l: u32) -> u32 {
        while self.parent[l as usize] != l {
            let p = self.parent[l as usize];
            self.parent[l as usize] = self.parent[p as usize]; // path halving
            l = p;
        }
        l
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) -> u32 {
        let (ra, rb) = (self.find(a), self.find(b));
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[hi as usize] = lo;
        lo
    }
}

/// The offsets of the structure that come before an element in C order: per offset, its
/// change along the leading axes and along the last axis.
fn backward_offsets(ndim: usize, connectivity: usize) -> Vec<(Vec<i64>, i64)> {
    let mut out = Vec::new();
    let total = 3usize.pow(ndim as u32);
    for code in 0..total {
        let mut d = vec![0i64; ndim];
        let mut c = code;
        for a in (0..ndim).rev() {
            d[a] = (c % 3) as i64 - 1;
            c /= 3;
        }
        let l1: i64 = d.iter().map(|v| v.abs()).sum();
        if l1 == 0 || l1 as usize > connectivity {
            continue;
        }
        // before in C order: the first nonzero change is negative
        if d.iter().find(|&&v| v != 0) == Some(&-1) {
            out.push((d[..ndim - 1].to_vec(), d[ndim - 1]));
        }
    }
    out
}

/// Label the foreground (`fg[i] != 0`) of an array of `shape` (C order) as
/// scipy.ndimage.label does with `generate_binary_structure(ndim, connectivity)`; the
/// labels (0 for background) and their number.
pub fn label(
    fg: &[u8],
    shape: &[usize],
    connectivity: usize,
) -> Result<(Vec<u32>, u32), FilterError> {
    let total = check(fg, shape)?;
    let mut lab = vec![0u32; total];
    let n = label_into(fg, shape, connectivity, &mut lab)?;
    Ok((lab, n))
}

fn check(fg: &[u8], shape: &[usize]) -> Result<usize, FilterError> {
    if shape.is_empty() {
        return Err(FilterError::new("labeling a 0-d array"));
    }
    let total: usize = shape.iter().product();
    if fg.len() != total {
        return Err(FilterError::new(format!(
            "{} elements for a block of shape {shape:?}",
            fg.len()
        )));
    }
    if total >= u32::MAX as usize {
        return Err(FilterError::new(format!(
            "a block of {total} elements: at most {} can be labeled at once",
            u32::MAX - 1
        )));
    }
    Ok(total)
}

/// [`label`] into `lab` (one element per element of `fg`, any content before): the
/// number of components.
pub fn label_into(
    fg: &[u8],
    shape: &[usize],
    connectivity: usize,
    lab: &mut [u32],
) -> Result<u32, FilterError> {
    let total = check(fg, shape)?;
    if lab.len() != total {
        return Err(FilterError::new(format!(
            "an output of {} elements for a block of shape {shape:?}",
            lab.len()
        )));
    }
    if total == 0 {
        return Ok(0);
    }
    // generate_binary_structure raises a connectivity below 1 to 1
    let connectivity = connectivity.max(1);
    let window = backward_offsets(shape.len(), shape.len());
    if window.len() <= 64 {
        Ok(label_pruned(fg, shape, connectivity, &window, TUNE, lab))
    } else {
        lab.fill(0);
        Ok(label_plain(fg, shape, connectivity, lab))
    }
}

/// Whether two elements at offsets `a` and `b` of one block are neighbours under the
/// structure: they differ, by at most one along every axis, in at most `connectivity`
/// axes.
fn touching(a: &(Vec<i64>, i64), b: &(Vec<i64>, i64), connectivity: usize) -> bool {
    let mut l1 = (a.1 - b.1).abs();
    if l1 > 1 {
        return false;
    }
    for (x, y) in a.0.iter().zip(&b.0) {
        let d = (x - y).abs();
        if d > 1 {
            return false;
        }
        l1 += d;
    }
    l1 != 0 && l1 as usize <= connectivity
}

/// When the scan looks ahead along the neighbouring rows (the span fill in
/// [`label_pruned`]): only in a run whose elements `look`..`look` + 8 after its first are
/// foreground; first after `warm` elements of it, and again `warm` elements after a
/// look-ahead that filled less than `min_span`; never with less than `min_span` of the run
/// left. Short runs (most of them in noise and in dense blobs) never pay for it.
#[derive(Clone, Copy, Debug)]
struct Tune {
    look: usize,
    warm: usize,
    min_span: usize,
}

const TUNE: Tune = Tune {
    look: 16,
    warm: 8,
    min_span: 16,
};

const ONES: u64 = 0x0101_0101_0101_0101;
const HIGHS: u64 = 0x8080_8080_8080_8080;

#[inline]
fn word(row: &[u8], q: usize) -> u64 {
    u64::from_le_bytes(row[q..q + 8].try_into().unwrap())
}

/// The first `q` in `from..limit` with `row[q] == 0`, else `limit`. Eight bytes at a time:
/// the lowest byte flagged by `(v - 0x01..) & !v & 0x80..` is the first zero byte (a borrow
/// can flag a byte above a zero one, never below).
#[inline]
fn next_zero(row: &[u8], mut q: usize, limit: usize) -> usize {
    while q + 8 <= limit {
        let v = word(row, q);
        let z = v.wrapping_sub(ONES) & !v & HIGHS;
        if z != 0 {
            return q + (z.trailing_zeros() / 8) as usize;
        }
        q += 8;
    }
    while q < limit && row[q] != 0 {
        q += 1;
    }
    q
}

/// The first `q` in `from..limit` with `row[q] != 0`, else `limit`.
#[inline]
fn next_nonzero(row: &[u8], mut q: usize, limit: usize) -> usize {
    while q + 8 <= limit {
        let v = word(row, q);
        if v != 0 {
            return q + (v.trailing_zeros() / 8) as usize;
        }
        q += 8;
    }
    while q < limit && row[q] == 0 {
        q += 1;
    }
    q
}

/// The first `p` in `from..limit` where a run of foreground starts (`row[p - 1] == 0`,
/// `row[p] != 0`), else `limit`; `from` >= 1.
#[inline]
fn next_start(row: &[u8], from: usize, limit: usize) -> usize {
    if from >= limit {
        return limit;
    }
    let z = next_zero(row, from - 1, limit);
    if z >= limit {
        return limit;
    }
    next_nonzero(row, z + 1, limit)
}

/// What the span fill of [`label_pruned`] reads for one row.
struct Span<'a> {
    fg: &'a [u8],
    /// the window elements to follow: `after_back` within the array
    rows: u64,
    at: &'a [isize],
    dxs: &'a [isize; 64],
    last: usize,
}

impl Span<'_> {
    /// Up to where (before `run_end`, the end of the run) the elements from `x` on take
    /// x - 1's label without a check (x - 1 foreground, of the same run): `x` itself when
    /// the scan must check it.
    #[inline(never)]
    fn end(&self, x: usize, run_end: usize) -> usize {
        let mut end = run_end;
        let mut m = self.rows;
        while m != 0 && end > x {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let dx = self.dxs[i];
            let start = (self.at[i] - dx) as usize;
            let row = &self.fg[start..start + self.last];
            let from = (x as isize + dx) as usize;
            let limit = (end + dx as usize).min(self.last);
            end = end.min(next_start(row, from, limit) - dx as usize);
        }
        end
    }
}

/// Whether the run of foreground starting at `x` may be long: the 8 elements `look` after
/// it are foreground (`look` = `usize::MAX`: never).
#[inline]
fn may_be_long(row: &[u8], x: usize, look: usize) -> bool {
    let q = x.saturating_add(look);
    if q.saturating_add(8) > row.len() {
        return false;
    }
    let v = word(row, q);
    v.wrapping_sub(ONES) & !v & HIGHS == 0
}

/// The pruned scan (see the module notes). `window`: every offset of the 3^n block that
/// comes before the element in C order; the neighbours are those within the structure.
///
/// Span fill: inside a run, element x is in x - 1's set, and a neighbour `i` that x - 1
/// does not touch (one of `after_back`, all a row before along the leading axes, a change
/// of 0 or +1 along the last) is settled when the element just before it in its row is
/// foreground: that element is x - 1's neighbour at the same offset (so in x - 1's set)
/// and touches `i`. So until a run of foreground starts in one of those rows, the run takes
/// x - 1's label with no check: the scan finds the next such start eight bytes at a time
/// and fills the span; `tune` says when (see [`Tune`]).
fn label_pruned(
    fg: &[u8],
    shape: &[usize],
    connectivity: usize,
    window: &[(Vec<i64>, i64)],
    tune: Tune,
    lab: &mut [u32],
) -> u32 {
    let n = shape.len();
    let origin = (vec![0i64; n - 1], 0i64);
    // the window reordered: neighbours first, those touching the most other neighbours
    // first (on ties the one scanned last, nearest in memory), then the other elements
    let mut pos: Vec<&(Vec<i64>, i64)> = window.iter().collect();
    let is_nbr = |p: &(Vec<i64>, i64)| touching(p, &origin, connectivity);
    let touches = |p: &(Vec<i64>, i64)| {
        window
            .iter()
            .filter(|q| is_nbr(q) && touching(p, q, connectivity))
            .count()
    };
    let rank: Vec<(bool, usize, usize)> = window
        .iter()
        .enumerate()
        .map(|(k, p)| (is_nbr(p), touches(p), k))
        .collect();
    let mut order: Vec<usize> = (0..window.len()).collect();
    order.sort_by(|&a, &b| {
        let (na, ta, ka) = rank[a];
        let (nb, tb, kb) = rank[b];
        nb.cmp(&na).then(tb.cmp(&ta)).then(kb.cmp(&ka))
    });
    pos = order.iter().map(|&k| pos[k]).collect();
    let w = pos.len();
    let nbrs: u64 = (0..w)
        .filter(|&k| is_nbr(pos[k]))
        .fold(0, |m, k| m | 1 << k);
    // per neighbour: the neighbours it touches, and its witnesses (a window element
    // touching it, with the neighbours that element touches beyond these)
    let touch_mask = |p: &(Vec<i64>, i64)| -> u64 {
        (0..w)
            .filter(|&k| nbrs >> k & 1 == 1 && touching(p, pos[k], connectivity))
            .fold(0, |m, k| m | 1 << k)
    };
    let adj: Vec<u64> = (0..w).map(|k| touch_mask(pos[k])).collect();
    // witnesses, flat: those of neighbour i at wk / wx[ws[i]..ws[i + 1]], the ones that
    // settle the most neighbours first
    let (mut ws, mut wk, mut wx) = (vec![0usize], Vec::new(), Vec::new());
    for i in 0..w {
        if nbrs >> i & 1 == 1 {
            let mut list: Vec<(usize, u64)> = (0..w)
                .filter(|&k| k != i && touching(pos[i], pos[k], connectivity))
                .filter_map(|k| {
                    let extra = adj[k] & !adj[i] & !(1 << i);
                    (extra != 0).then_some((k, extra))
                })
                .collect();
            list.sort_by_key(|&(k, extra)| (std::cmp::Reverse(extra.count_ones()), k));
            for (k, extra) in list {
                wk.push(k);
                wx.push(extra);
            }
        }
        ws.push(wk.len());
    }
    // the element one step back along the last axis: inside a run of foreground its label
    // is the previous element's, so the scan takes it without a read (run continuation)
    let back = (0..w)
        .find(|&k| pos[k].1 == -1 && pos[k].0.iter().all(|&v| v == 0))
        .expect("the element one step back is in every window");
    let after_back = nbrs & !adj[back] & !(1u64 << back);
    // the change along the last axis per window element (0 or +1 in `after_back`, since
    // the element one step back touches every neighbour at -1)
    let mut dxs = [0isize; 64];
    for k in 0..w {
        dxs[k] = pos[k].1 as isize;
    }
    debug_assert!((0..w).all(|k| after_back >> k & 1 == 0 || dxs[k] >= 0));
    let (left, right) = (0..w).fold((0u64, 0u64), |(l, r), k| match pos[k].1 {
        -1 => (l | 1 << k, r),
        1 => (l, r | 1 << k),
        _ => (l, r),
    });

    let last = shape[n - 1];
    let rows = fg.len() / last;
    let lead = &shape[..n - 1];
    let mut sets = Sets { parent: vec![0] };
    let mut merges = 0usize;
    let mut idx = vec![0usize; n - 1];
    // per window element: its row's start plus its change along the last axis (valid
    // where its bit is set in `row_ok`)
    let mut at = vec![0isize; w];
    // the witnesses of the element one step back, per row as plain arrays (their offset
    // in the row's terms, what they settle, their window bit): the run continuation reads
    // them for every element of a run
    let run_n = ws[back + 1] - ws[back];
    let (mut run_at, mut run_extra, mut run_bit) = ([0isize; 64], [0u64; 64], [0u64; 64]);
    for j in 0..run_n {
        run_extra[j] = wx[ws[back] + j];
        run_bit[j] = 1u64 << wk[ws[back] + j];
    }
    for r in 0..rows {
        let mut row_ok = 0u64;
        for k in 0..w {
            let (dl, dx) = pos[k];
            let mut row = 0usize;
            let mut inside = true;
            for a in 0..n - 1 {
                let p = idx[a] as i64 + dl[a];
                if p < 0 || p >= lead[a] as i64 {
                    inside = false;
                    break;
                }
                row = row * lead[a] + p as usize;
            }
            if inside {
                row_ok |= 1 << k;
                at[k] = (row * last) as isize + *dx as isize;
            }
        }
        for j in 0..run_n {
            run_at[j] = at[wk[ws[back] + j]];
        }
        let base = r * last;
        let row_fg = &fg[base..base + last];
        // one element of the scan (x foreground, `prev` the label of x - 1 when it is
        // foreground, else 0): its provisional label, the unions done
        macro_rules! element {
            ($x:expr, $prev:expr) => {{
                let x: usize = $x;
                let prev: u32 = $prev;
                let mut ok = row_ok;
                if x == 0 {
                    ok &= !left;
                }
                if x + 1 == last {
                    ok &= !right;
                }
                // SAFETY (the unchecked reads below): a window element is read only where its
                // bit is set in `ok`, which `row_ok` and the edges of the row limit to elements
                // inside the array, so `at[k] + x` is an index of `fg` and `lab`; `k`, `i` < w,
                // the length of `at` and `adj`; `ws` has w + 1 entries and indexes `wk`, `wx`.
                let mut got;
                let mut todo;
                if prev != 0 {
                    // run continuation: element x - 1 is joined already, and what it touches
                    got = prev;
                    todo = ok & after_back;
                    for j in 0..run_n {
                        let (q, extra, bit) = (run_at[j], run_extra[j], run_bit[j]);
                        if todo & extra != 0
                            && ok & bit != 0
                            && unsafe { *fg.get_unchecked((q + x as isize) as usize) } != 0
                        {
                            todo &= !extra;
                            if todo == 0 {
                                break;
                            }
                        }
                    }
                } else {
                    got = 0;
                    todo = ok & nbrs & !(1u64 << back);
                }
                while todo != 0 {
                    let i = todo.trailing_zeros() as usize;
                    todo &= todo - 1;
                    let q = unsafe { (*at.get_unchecked(i) + x as isize) as usize };
                    if unsafe { *fg.get_unchecked(q) } == 0 {
                        continue;
                    }
                    let l = unsafe { *lab.get_unchecked(q) };
                    if got == 0 {
                        got = l;
                    } else if l != got {
                        let (ra, rb) = (sets.find(got), sets.find(l));
                        if ra != rb {
                            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                            sets.parent[hi as usize] = lo;
                            merges += 1;
                        }
                        got = ra.min(rb);
                    }
                    todo &= unsafe { !*adj.get_unchecked(i) };
                    let (s, e) = (ws[i], ws[i + 1]);
                    for j in s..e {
                        if todo == 0 {
                            break;
                        }
                        let (k, extra) = unsafe { (*wk.get_unchecked(j), *wx.get_unchecked(j)) };
                        if todo & extra != 0
                            && ok >> k & 1 == 1
                            && unsafe {
                                *fg.get_unchecked((*at.get_unchecked(k) + x as isize) as usize)
                            } != 0
                        {
                            todo &= !extra;
                        }
                    }
                }
                if got == 0 {
                    got = sets.parent.len() as u32;
                    sets.parent.push(got);
                }
                got
            }};
        }
        // `prev`: the label of element x - 1 when it is foreground, else 0
        let mut prev = 0u32;
        let mut x = 0usize;
        while x < last {
            if row_fg[x] == 0 {
                // background: this element, then eight at a time
                lab[base + x] = 0;
                x += 1;
                while x + 8 <= last && u64::from_ne_bytes(row_fg[x..x + 8].try_into().unwrap()) == 0
                {
                    lab[base + x..base + x + 8].fill(0);
                    x += 8;
                }
                prev = 0;
                continue;
            }
            if prev == 0 && may_be_long(row_fg, x, tune.look) {
                // a run that may be long: element by element with span fills (see the
                // notes above); other runs never pay for them
                let run_end = next_zero(row_fg, x + 1, last);
                let mut try_at = x + tune.warm.max(1);
                while x < run_end {
                    if x >= try_at {
                        if run_end - x < tune.min_span {
                            try_at = usize::MAX;
                        } else {
                            let span = Span {
                                fg,
                                rows: after_back & row_ok,
                                at: &at,
                                dxs: &dxs,
                                last,
                            };
                            let end = span.end(x, run_end);
                            lab[base + x..base + end].fill(prev);
                            // after a short span the neighbouring rows change often: element
                            // by element for a while
                            try_at = if end - x >= tune.min_span {
                                end + 1
                            } else {
                                end + tune.warm.max(1)
                            };
                            x = end;
                            if x == run_end {
                                break;
                            }
                        }
                    }
                    let got = element!(x, prev);
                    lab[base + x] = got;
                    prev = got;
                    x += 1;
                }
                continue;
            }
            let got = element!(x, prev);
            lab[base + x] = got;
            prev = got;
            x += 1;
        }
        for a in (0..n - 1).rev() {
            idx[a] += 1;
            if idx[a] < lead[a] {
                break;
            }
            idx[a] = 0;
        }
    }
    let count = sets.parent.len() as u32 - 1;
    if merges == 0 {
        // provisional labels are given in scan order: already the final numbering
        return count;
    }
    number(&mut sets.parent, lab)
}

/// Number the sets by their first element in C order, in place: `parent[l] < l` for
/// every label that is not a root (unions point the larger root at the smaller, path
/// halving only shortens), and a root is its set's smallest label, the label of its first
/// element; so one ascending pass turns `parent` into the final numbers.
fn number(parent: &mut [u32], lab: &mut [u32]) -> u32 {
    let mut next = 0u32;
    for l in 1..parent.len() {
        let p = parent[l] as usize;
        parent[l] = if p == l {
            next += 1;
            next
        } else {
            parent[p]
        };
    }
    for v in lab.iter_mut() {
        *v = parent[*v as usize];
    }
    next
}

/// The scan without pruning, for ranks whose backward window has more than 64 elements;
/// `lab` must hold zeros.
fn label_plain(fg: &[u8], shape: &[usize], connectivity: usize, lab: &mut [u32]) -> u32 {
    let n = shape.len();
    let total = fg.len();
    let offsets = backward_offsets(n, connectivity);
    let last = shape[n - 1];
    let rows = total / last;
    let lead = &shape[..n - 1];
    let mut sets = Sets { parent: vec![0] };
    let mut idx = vec![0usize; n - 1];
    // per offset: the start of the neighbouring row (None outside the array) and the
    // change along the last axis
    let mut nbr: Vec<(Option<usize>, i64)> = Vec::with_capacity(offsets.len());
    for r in 0..rows {
        nbr.clear();
        for (dl, dx) in &offsets {
            let mut row = 0usize;
            let mut inside = true;
            for a in 0..n - 1 {
                let p = idx[a] as i64 + dl[a];
                if p < 0 || p >= lead[a] as i64 {
                    inside = false;
                    break;
                }
                row = row * lead[a] + p as usize;
            }
            nbr.push((inside.then_some(row * last), *dx));
        }
        let base = r * last;
        let row_fg = &fg[base..base + last];
        let mut x = 0usize;
        while x < last {
            // background, eight elements at a time
            while x + 8 <= last && u64::from_ne_bytes(row_fg[x..x + 8].try_into().unwrap()) == 0 {
                x += 8;
            }
            if x >= last {
                break;
            }
            if row_fg[x] == 0 {
                x += 1;
                continue;
            }
            let mut got = 0u32;
            for &(row, dx) in &nbr {
                let Some(row) = row else { continue };
                let nx = x as i64 + dx;
                if nx < 0 || nx >= last as i64 {
                    continue;
                }
                let l = lab[row + nx as usize];
                if l == 0 {
                    continue;
                }
                got = if got == 0 {
                    sets.find(l)
                } else {
                    sets.union(got, l)
                };
            }
            if got == 0 {
                got = sets.parent.len() as u32;
                sets.parent.push(got);
            }
            lab[base + x] = got;
            x += 1;
        }
        for a in (0..n - 1).rev() {
            idx[a] += 1;
            if idx[a] < lead[a] {
                break;
            }
            idx[a] = 0;
        }
    }
    number(&mut sets.parent, lab)
}

/// Bytes the labeling of `total` elements holds at most beyond its input: the labels,
/// and the union-find and numbering tables (one entry per provisional label, at most one
/// per element, with a vector's doubling).
pub fn label_bytes(total: usize) -> u64 {
    total as u64 * (4 + 8 + 4) + 64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_dimensional_numbering_follows_the_first_element() {
        // a U shape joins late: provisional 1 and 2 merge, numbered by first element
        let fg: Vec<u8> = [
            1, 0, 1, 0, 0, //
            1, 0, 1, 0, 1, //
            1, 1, 1, 0, 0, //
            0, 0, 0, 1, 0, //
        ]
        .to_vec();
        let (lab, n) = label(&fg, &[4, 5], 1).unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            lab,
            vec![
                1, 0, 1, 0, 0, //
                1, 0, 1, 0, 2, //
                1, 1, 1, 0, 0, //
                0, 0, 0, 3, 0, //
            ]
        );
        // with diagonals the lone element at (3, 3) joins the U
        let (lab, n) = label(&fg, &[4, 5], 2).unwrap();
        assert_eq!(n, 2);
        assert_eq!(lab[3 * 5 + 3], 1);
        assert_eq!(lab[5 + 4], 2);
    }

    #[test]
    fn offsets_are_the_earlier_half_of_the_structure() {
        assert_eq!(backward_offsets(1, 1).len(), 1);
        assert_eq!(backward_offsets(2, 1).len(), 2);
        assert_eq!(backward_offsets(2, 2).len(), 4);
        assert_eq!(backward_offsets(3, 1).len(), 3);
        assert_eq!(backward_offsets(3, 3).len(), 13);
        assert!(backward_offsets(3, 0).is_empty());
    }

    #[test]
    fn pruned_scan_equals_the_plain_scan() {
        // the plain scan is the one checked against scipy (tests/test_engine_labels.py);
        // the pruned scan must give the same labels for every rank, connectivity, density
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let shapes: [&[usize]; 13] = [
            &[1],
            &[37],
            &[1, 9],
            &[13, 11],
            &[2, 1, 7],
            &[9, 10, 11],
            &[17, 3, 23],
            &[3, 4, 5, 6],
            &[5, 2, 7, 4],
            &[90],
            &[6, 75],
            &[4, 5, 67],
            &[2, 3, 3, 41],
        ];
        for shape in shapes {
            let total: usize = shape.iter().product();
            let last = shape[shape.len() - 1];
            let window = backward_offsets(shape.len(), shape.len());
            // random masks, then long runs with gaps (the span fill's case): rows of
            // foreground cut at random places, a few elements wide
            for density in [5u64, 30, 45, 60, 80, 95, 100, 1095, 1098] {
                for _ in 0..4 {
                    let fg: Vec<u8> = if density < 1000 {
                        (0..total).map(|_| (rnd() % 100 < density) as u8).collect()
                    } else {
                        let keep = density - 1000;
                        let mut v = vec![0u8; total];
                        let mut x = 0;
                        while x < total {
                            let cut = rnd() % 100 >= keep;
                            let len = if cut { 1 + rnd() as usize % 3 } else { 1 };
                            for e in v.iter_mut().skip(x).take(len) {
                                *e = (!cut) as u8 * (1 + (rnd() % 200) as u8);
                            }
                            x += len;
                        }
                        v
                    };
                    for c in 1..=shape.len() {
                        let mut want = vec![0u32; total];
                        let n_want = label_plain(&fg, shape, c, &mut want);
                        let tunes = [
                            Tune {
                                look: 0,
                                warm: 0,
                                min_span: 1,
                            },
                            Tune {
                                look: 0,
                                warm: 1,
                                min_span: 2,
                            },
                            Tune {
                                look: 3,
                                warm: 0,
                                min_span: 16,
                            },
                            TUNE,
                            Tune {
                                look: usize::MAX,
                                ..TUNE
                            },
                        ];
                        for tune in tunes {
                            let mut got = vec![7u32; total]; // stale content must not leak
                            let n_got = label_pruned(&fg, shape, c, &window, tune, &mut got);
                            let what = format!("{shape:?} c{c} d{density} {tune:?} {last}");
                            assert_eq!(n_got, n_want, "{what}");
                            assert_eq!(got, want, "{what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn word_scans_find_the_first_byte() {
        let mut row = vec![3u8; 40];
        for z in [0usize, 1, 7, 8, 9, 15, 16, 31, 39] {
            row[z] = 0;
            assert_eq!(next_zero(&row, 0, 40), z);
            assert_eq!(next_zero(&row, z + 1, 40), 40);
            row[z] = 3;
        }
        // 0x01 bytes after a zero (the borrow case) do not move the first zero
        let row: Vec<u8> = [1, 1, 0, 1, 1, 1, 1, 1, 1, 1].to_vec();
        assert_eq!(next_zero(&row, 0, 10), 2);
        assert_eq!(next_zero(&row, 3, 10), 10);
        let mut row = vec![0u8; 40];
        for p in [0usize, 5, 8, 23, 39] {
            row[p] = 200;
            assert_eq!(next_nonzero(&row, 0, 40), p);
            assert_eq!(next_nonzero(&row, 0, p), p); // limit before it
            row[p] = 0;
        }
        // starts of runs: 0 then foreground
        let row: Vec<u8> = [1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1].to_vec();
        assert_eq!(next_start(&row, 1, 20), 4);
        assert_eq!(next_start(&row, 4, 20), 4);
        assert_eq!(next_start(&row, 5, 20), 7);
        assert_eq!(next_start(&row, 8, 20), 19);
        assert_eq!(next_start(&row, 8, 19), 19);
        assert_eq!(next_start(&row, 20, 20), 20);
    }

    #[test]
    fn errors_and_empty_blocks() {
        assert!(label(&[1, 0], &[3], 1).is_err());
        assert!(label(&[], &[], 1).is_err());
        assert_eq!(label(&[], &[0, 4], 1).unwrap(), (vec![], 0));
        assert_eq!(label(&[0, 0, 0], &[3], 1).unwrap(), (vec![0, 0, 0], 0));
    }
}
