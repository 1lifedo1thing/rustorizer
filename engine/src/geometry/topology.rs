use std::collections::HashMap;

use crate::color::ciede2000;
use crate::quantize::{ColorGroup, QuantizedImage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GridPt {
    pub x: i32,
    pub y: i32,
}

impl GridPt {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

#[derive(Clone, Debug)]
pub struct BoundaryChain {
    pub points: Vec<GridPt>,
    pub closed: bool,
}

/// Cleaned component-labeled image after 4-connected labeling and `min_area` island merging.
#[derive(Clone, Debug)]
pub struct RegionMap {
    pub width: u32,
    pub height: u32,
    /// Per-pixel region id (`0` = transparent, `1..` = valid foreground region).
    pub region_grid: Vec<u32>,
    /// Mapping from `region_id` -> `Option<group_id>` (`None` for region 0).
    pub region_group: Vec<Option<usize>>,
}

struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            self.parent[x as usize] = self.parent[p as usize];
            x = p;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) -> u32 {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[drop as usize] = keep;
        keep
    }
}

/// Build 4-connected regions and merge components smaller than `min_area` into their longest-border neighbor.
pub fn build_region_map(q: &QuantizedImage, min_area: f32) -> RegionMap {
    let w = q.width as usize;
    let h = q.height as usize;
    let n = w * h;
    if w == 0 || h == 0 {
        return RegionMap {
            width: q.width,
            height: q.height,
            region_grid: Vec::new(),
            region_group: vec![None],
        };
    }

    let mut labels = vec![0u32; n];
    let mut uf = UnionFind::new(1);
    let mut comp_group: Vec<Option<usize>> = vec![None];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let Some(g) = q.group_grid[idx] else {
                continue;
            };
            let left = if x > 0 && q.group_grid[idx - 1] == Some(g) {
                labels[idx - 1]
            } else {
                0
            };
            let up = if y > 0 && q.group_grid[idx - w] == Some(g) {
                labels[idx - w]
            } else {
                0
            };
            match (left > 0, up > 0) {
                (false, false) => {
                    let id = uf.parent.len() as u32;
                    uf.parent.push(id);
                    comp_group.push(Some(g));
                    labels[idx] = id;
                }
                (true, false) => labels[idx] = left,
                (false, true) => labels[idx] = up,
                (true, true) => {
                    let merged = uf.union(left, up);
                    labels[idx] = merged;
                }
            }
        }
    }

    let mut root_to_id: HashMap<u32, u32> = HashMap::new();
    let mut region_group: Vec<Option<usize>> = vec![None];
    let mut area: Vec<u32> = vec![0];

    for val in &mut labels {
        if *val == 0 {
            continue;
        }
        let r = uf.find(*val);
        let new_id = *root_to_id.entry(r).or_insert_with(|| {
            let id = region_group.len() as u32;
            region_group.push(comp_group[r as usize]);
            area.push(0);
            id
        });
        *val = new_id;
        area[new_id as usize] += 1;
    }

    if min_area > 0.0 && region_group.len() > 1 {
        prune_small_regions(&mut labels, &mut region_group, &mut area, &q.groups, w, h, min_area);
    }

    RegionMap {
        width: q.width,
        height: q.height,
        region_grid: labels,
        region_group,
    }
}

fn prune_small_regions(
    labels: &mut [u32],
    region_group: &mut [Option<usize>],
    area: &mut [u32],
    groups: &[ColorGroup],
    w: usize,
    h: usize,
    min_area: f32,
) {
    let min_px = min_area.ceil() as u32;
    let num_regs = region_group.len();
    let mut remap = UnionFind::new(num_regs);

    let mut adj: Vec<HashMap<u32, u32>> = vec![HashMap::new(); num_regs];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let r = labels[idx];
            if x + 1 < w {
                let r2 = labels[idx + 1];
                if r != r2 {
                    if r > 0 {
                        *adj[r as usize].entry(r2).or_insert(0) += 1;
                    }
                    if r2 > 0 {
                        *adj[r2 as usize].entry(r).or_insert(0) += 1;
                    }
                }
            }
            if y + 1 < h {
                let r2 = labels[idx + w];
                if r != r2 {
                    if r > 0 {
                        *adj[r as usize].entry(r2).or_insert(0) += 1;
                    }
                    if r2 > 0 {
                        *adj[r2 as usize].entry(r).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    let mut order: Vec<u32> = (1..num_regs as u32).collect();
    order.sort_by_key(|&r| area[r as usize]);

    for r in order {
        let cur = remap.find(r);
        if cur == 0 || area[cur as usize] >= min_px {
            continue;
        }
        let mut best_target: Option<(u32, u32, f32)> = None;
        let cur_group = region_group[cur as usize];

        let raw_neighbors: Vec<(u32, u32)> = adj[cur as usize].iter().map(|(&k, &v)| (k, v)).collect();
        let mut collapsed: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
        for (nbr, edge_len) in raw_neighbors {
            let nr = remap.find(nbr);
            if nr != cur {
                *collapsed.entry(nr).or_insert(0) += edge_len;
            }
        }
        for (nr, edge_len) in collapsed {
            let is_opaque = nr != 0;
            let score_len = if is_opaque { edge_len + 1_000_000 } else { edge_len };
            let neg_de = match (cur_group, region_group[nr as usize]) {
                (Some(g1), Some(g2)) => -ciede2000(groups[g1].fill.to_lab(), groups[g2].fill.to_lab()),
                _ => -1000.0,
            };
            let better = match best_target {
                None => true,
                Some((bnr, bl, bde)) => {
                    score_len > bl
                        || (score_len == bl && (neg_de > bde || (neg_de == bde && nr < bnr)))
                }
            };
            if better {
                best_target = Some((nr, score_len, neg_de));
            }
        }

        if let Some((target, _, _)) = best_target {
            remap.parent[cur as usize] = target;
            if target != 0 {
                area[target as usize] += area[cur as usize];
            }
            area[cur as usize] = 0;
            let old_adj = std::mem::take(&mut adj[cur as usize]);
            for (k, v) in old_adj {
                let kr = remap.find(k);
                if kr != cur && kr != 0 {
                    adj[kr as usize].remove(&cur);
                    if target != 0 && kr != target {
                        *adj[kr as usize].entry(target).or_insert(0) += v;
                    }
                }
                if target != 0 && kr != target {
                    *adj[target as usize].entry(kr).or_insert(0) += v;
                }
            }
        }
    }

    for val in labels.iter_mut() {
        if *val > 0 {
            *val = remap.find(*val);
        }
    }
}

/// Extract clean closed crack-edge boundary loops around a binary mask (`w * h`).
/// Each loop moves with the foreground (`true`) on its left in screen coordinates (+y down).
pub fn extract_mask_loops(mask: &[bool], w: u32, h: u32) -> Vec<BoundaryChain> {
    let wi = w as usize;
    let hi = h as usize;
    if wi == 0 || hi == 0 {
        return Vec::new();
    }
    let vw = wi + 1;

    let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();

    let is_fg = |x: isize, y: isize| -> bool {
        if x < 0 || y < 0 || x >= wi as isize || y >= hi as isize {
            false
        } else {
            mask[y as usize * wi + x as usize]
        }
    };

    let mut add_edge = |x0: usize, y0: usize, x1: usize, y1: usize| {
        let u = y0 * vw + x0;
        let v = y1 * vw + x1;
        adj.entry(u).or_default().push(v);
    };

    for y in 0..=hi {
        for x in 0..wi {
            let above = is_fg(x as isize, y as isize - 1);
            let below = is_fg(x as isize, y as isize);
            if below && !above {
                add_edge(x + 1, y, x, y);
            } else if above && !below {
                add_edge(x, y, x + 1, y);
            }
        }
    }

    for y in 0..hi {
        for x in 0..=wi {
            let left = is_fg(x as isize - 1, y as isize);
            let right = is_fg(x as isize, y as isize);
            if right && !left {
                add_edge(x, y, x, y + 1);
            } else if left && !right {
                add_edge(x, y + 1, x, y);
            }
        }
    }

    let mut loops = Vec::new();
    let mut keys: Vec<usize> = adj.keys().copied().collect();
    keys.sort_unstable();

    for start in keys {
        loop {
            let next_opt = adj.get_mut(&start).and_then(|v| {
                if v.is_empty() {
                    None
                } else {
                    Some(v.remove(0))
                }
            });
            let Some(mut cur) = next_opt else {
                break;
            };
            let mut prev = start;
            let mut pts = vec![
                GridPt::new((start % vw) as i32, (start / vw) as i32),
            ];

            while cur != start {
                pts.push(GridPt::new((cur % vw) as i32, (cur / vw) as i32));
                let cand = adj.get_mut(&cur).expect("closed crack manifold missing edge");
                let nxt = if cand.len() == 1 {
                    cand.remove(0)
                } else {
                    let pdx = (cur % vw) as i32 - (prev % vw) as i32;
                    let pdy = (cur / vw) as i32 - (prev / vw) as i32;
                    let rdx = pdy;
                    let rdy = -pdx;
                    let pick_idx = cand
                        .iter()
                        .position(|&nx| {
                            let ndx = (nx % vw) as i32 - (cur % vw) as i32;
                            let ndy = (nx / vw) as i32 - (cur / vw) as i32;
                            ndx == rdx && ndy == rdy
                        })
                        .unwrap_or(0);
                    cand.remove(pick_idx)
                };
                prev = cur;
                cur = nxt;
            }

            loops.push(BoundaryChain {
                points: pts,
                closed: true,
            });
        }
    }

    loops
}

/// Shared topological boundary arc between two labels `(left_group, right_group)`.
#[derive(Clone, Debug)]
pub struct SharedArc {
    pub left_group: Option<usize>,
    pub right_group: Option<usize>,
    pub chain: BoundaryChain,
}

/// Extract planar shared-boundary arcs between color groups (for `NoOverlap` and `Border` modes).
/// Non-manifold vertices (`deg != 2`) become pinned anchor endpoints so adjacent regions share exact curves.
pub fn extract_planar_arcs(
    group_grid: &[Option<usize>],
    w: u32,
    h: u32,
) -> (Vec<SharedArc>, HashMap<usize, Vec<(usize, bool)>>) {
    let wi = w as usize;
    let hi = h as usize;
    let vw = wi + 1;
    if wi == 0 || hi == 0 {
        return (Vec::new(), HashMap::new());
    }

    let get_g = |x: isize, y: isize| -> Option<usize> {
        if x < 0 || y < 0 || x >= wi as isize || y >= hi as isize {
            None
        } else {
            group_grid[y as usize * wi + x as usize]
        }
    };

    #[derive(Clone, Copy)]
    struct DirectedHalfEdge {
        u: usize,
        v: usize,
        left: Option<usize>,
        right: Option<usize>,
    }

    let mut edges: Vec<DirectedHalfEdge> = Vec::new();
    let mut vertex_degree: HashMap<usize, usize> = HashMap::new();
    let mut vertex_edges: HashMap<usize, Vec<usize>> = HashMap::new();

    let mut push_edge = |u: usize, v: usize, left: Option<usize>, right: Option<usize>| {
        let key_l = left.unwrap_or(usize::MAX);
        let key_r = right.unwrap_or(usize::MAX);
        let (cu, cv, cl, cr) = if key_l < key_r {
            (u, v, left, right)
        } else {
            (v, u, right, left)
        };
        let ei = edges.len();
        edges.push(DirectedHalfEdge {
            u: cu,
            v: cv,
            left: cl,
            right: cr,
        });
        *vertex_degree.entry(cu).or_insert(0) += 1;
        *vertex_degree.entry(cv).or_insert(0) += 1;
        vertex_edges.entry(cu).or_default().push(ei);
        vertex_edges.entry(cv).or_default().push(ei);
    };

    for y in 0..=hi {
        for x in 0..wi {
            let above = get_g(x as isize, y as isize - 1);
            let below = get_g(x as isize, y as isize);
            if above != below {
                push_edge(y * vw + (x + 1), y * vw + x, below, above);
            }
        }
    }

    for y in 0..hi {
        for x in 0..=wi {
            let left = get_g(x as isize - 1, y as isize);
            let right = get_g(x as isize, y as isize);
            if left != right {
                push_edge(y * vw + x, (y + 1) * vw + x, right, left);
            }
        }
    }

    let is_anchor = |v: usize| -> bool { vertex_degree.get(&v).copied().unwrap_or(0) != 2 };

    let mut used = vec![false; edges.len()];
    let mut arcs: Vec<SharedArc> = Vec::new();
    let mut group_arcs: HashMap<usize, Vec<(usize, bool)>> = HashMap::new();

    let mut register_arc = |arc: SharedArc| {
        let idx = arcs.len();
        if let Some(lg) = arc.left_group {
            group_arcs.entry(lg).or_default().push((idx, true));
        }
        if let Some(rg) = arc.right_group {
            group_arcs.entry(rg).or_default().push((idx, false));
        }
        arcs.push(arc);
    };

    let mut anchor_verts: Vec<usize> = vertex_degree
        .iter()
        .filter(|(_, &deg)| deg != 2)
        .map(|(&v, _)| v)
        .collect();
    anchor_verts.sort_unstable();

    for &start_v in &anchor_verts {
        let inc = vertex_edges.get(&start_v).cloned().unwrap_or_default();
        for start_e in inc {
            if used[start_e] {
                continue;
            }
            used[start_e] = true;
            let e0 = edges[start_e];
            let (left_g, right_g, mut cur_v) = if e0.u == start_v {
                (e0.left, e0.right, e0.v)
            } else {
                (e0.right, e0.left, e0.u)
            };

            let mut pts = vec![
                GridPt::new((start_v % vw) as i32, (start_v / vw) as i32),
                GridPt::new((cur_v % vw) as i32, (cur_v / vw) as i32),
            ];

            while !is_anchor(cur_v) {
                let Some(next_e) = vertex_edges
                    .get(&cur_v)
                    .and_then(|list| list.iter().copied().find(|&ei| !used[ei]))
                else {
                    break;
                };
                used[next_e] = true;
                let en = edges[next_e];
                cur_v = if en.u == cur_v { en.v } else { en.u };
                pts.push(GridPt::new((cur_v % vw) as i32, (cur_v / vw) as i32));
            }

            register_arc(SharedArc {
                left_group: left_g,
                right_group: right_g,
                chain: BoundaryChain {
                    points: pts,
                    closed: false,
                },
            });
        }
    }

    for start_e in 0..edges.len() {
        if used[start_e] {
            continue;
        }
        used[start_e] = true;
        let e0 = edges[start_e];
        let start_v = e0.u;
        let mut cur_v = e0.v;
        let mut pts = vec![GridPt::new((start_v % vw) as i32, (start_v / vw) as i32)];

        while cur_v != start_v {
            pts.push(GridPt::new((cur_v % vw) as i32, (cur_v / vw) as i32));
            let Some(next_e) = vertex_edges
                .get(&cur_v)
                .and_then(|list| list.iter().copied().find(|&ei| !used[ei]))
            else {
                break;
            };
            used[next_e] = true;
            let en = edges[next_e];
            cur_v = if en.u == cur_v { en.v } else { en.u };
        }

        register_arc(SharedArc {
            left_group: e0.left,
            right_group: e0.right,
            chain: BoundaryChain {
                points: pts,
                closed: true,
            },
        });
    }

    (arcs, group_arcs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_single_pixel_loop_has_four_corners() {
        let mask = vec![
            false, false, false,
            false, true,  false,
            false, false, false,
        ];
        let loops = extract_mask_loops(&mask, 3, 3);
        assert_eq!(loops.len(), 1);
        assert!(loops[0].closed);
        assert_eq!(loops[0].points.len(), 4);
    }

    #[test]
    fn planar_arcs_share_junction_anchors_between_three_colors() {
        let grid = vec![Some(0), Some(1), Some(2), Some(2)];
        let (arcs, group_arcs) = extract_planar_arcs(&grid, 2, 2);
        assert!(!arcs.is_empty());
        assert_eq!(group_arcs.len(), 3);
        for arc in &arcs {
            if !arc.chain.closed {
                assert!(arc.chain.points.len() >= 2);
            }
        }
    }
}
