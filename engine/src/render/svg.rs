use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use serde::{Deserialize, Serialize};

use crate::color::Rgb8;
use crate::config::OutputSizeSpec;
use crate::curve_fit::{FittedChain, PathSegment};
use crate::smooth::Point2;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearGradientDef {
    pub id: String,
    pub x1_10x: f64,
    pub y1_10x: f64,
    pub x2_10x: f64,
    pub y2_10x: f64,
    pub stops: Vec<(u8, Rgb8)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadialGradientDef {
    pub id: String,
    pub cx_10x: f64,
    pub cy_10x: f64,
    pub r_10x: f64,
    pub stops: Vec<(u8, Rgb8)>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PaintByNumbersLabel {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub luma: u8,
    pub color_index: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshBlobGroup {
    pub color: Rgb8,
    pub opacity: f32,
    pub paths: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshGradientLayer {
    pub id: String,
    pub mask_paths: Vec<String>,
    pub bbox_10x: (f64, f64, f64, f64),
    pub base_fill: Rgb8,
    pub base_grad: Option<LinearGradientDef>,
    pub base_radial: Option<RadialGradientDef>,
    pub broad_std_10x: f64,
    pub detail_std_10x: f64,
    pub broad_blobs: Vec<MeshBlobGroup>,
    pub detail_blobs: Vec<MeshBlobGroup>,
    pub turbulence_grain: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SvgRenderOptions {
    pub standalone_xml: bool,
    pub output_size: Option<OutputSizeSpec>,
    pub debug_xray: bool,
    pub emit_circle_primitives: bool,
    pub gradients: HashMap<String, LinearGradientDef>,
    pub radial_gradients: HashMap<String, RadialGradientDef>,
    pub path_fills: HashMap<String, Rgb8>,
    pub layer_opacities: HashMap<String, f32>,
    pub mesh_layers: HashMap<String, MeshGradientLayer>,
    pub circle_paths: HashMap<String, (f64, f64, f64)>,
    pub paint_by_numbers: Vec<PaintByNumbersLabel>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorPath {
    pub id: String,
    pub d: String,
    pub segment_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorLayer {
    pub id: String,
    pub fill: Option<Rgb8>,
    pub stroke: Option<Rgb8>,
    pub stroke_width_10x: Option<u32>,
    pub fill_rule: String,
    pub paths: Vec<VectorPath>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorDocument {
    pub width: u32,
    pub height: u32,
    pub viewbox: String,
    pub layers: Vec<VectorLayer>,
    pub svg: String,
}

#[inline]
fn to_10x(p: Point2) -> (i64, i64) {
    ((p.x * 10.0).round() as i64, (p.y * 10.0).round() as i64)
}

/// Serialize one or more closed/open `FittedChain`s (outer ring + interior holes)
/// into compact relative `M`/`m`/`c`/`l`/`z` path data on a `10×` integer SVG grid.
pub fn chains_to_path_data(chains: &[FittedChain]) -> (String, usize) {
    let mut d = String::with_capacity(256);
    let mut cur_x = 0i64;
    let mut cur_y = 0i64;
    let mut seg_count = 0usize;

    for chain in chains {
        if chain.segments.is_empty() {
            continue;
        }
        let (sx, sy) = to_10x(chain.start);
        let start_len = d.len();
        let prev_x = cur_x;
        let prev_y = cur_y;
        let prev_segs = seg_count;
        if d.is_empty() {
            let _ = write!(d, "M{} {}", sx, sy);
        } else {
            let _ = write!(d, " m{} {}", sx - cur_x, sy - cur_y);
        }
        cur_x = sx;
        cur_y = sy;

        let mut last_cmd = '\0';
        for seg in &chain.segments {
            match *seg {
                PathSegment::Line { to } => {
                    let (tx, ty) = to_10x(to);
                    let dx = tx - cur_x;
                    let dy = ty - cur_y;
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    if last_cmd == 'l' {
                        let _ = write!(d, " {} {}", dx, dy);
                    } else {
                        let _ = write!(d, " l{} {}", dx, dy);
                        last_cmd = 'l';
                    }
                    cur_x = tx;
                    cur_y = ty;
                    seg_count += 1;
                }
                PathSegment::Cubic { c1, c2, to } => {
                    let (c1x, c1y) = to_10x(c1);
                    let (c2x, c2y) = to_10x(c2);
                    let (tx, ty) = to_10x(to);
                    let dx = tx - cur_x;
                    let dy = ty - cur_y;
                    if dx == 0 && dy == 0 && c1x == cur_x && c1y == cur_y && c2x == cur_x && c2y == cur_y {
                        continue;
                    }
                    let d1x = c1x - cur_x;
                    let d1y = c1y - cur_y;
                    let d2x = c2x - cur_x;
                    let d2y = c2y - cur_y;
                    if last_cmd == 'c' {
                        let _ = write!(d, " {} {} {} {} {} {}", d1x, d1y, d2x, d2y, dx, dy);
                    } else {
                        let _ = write!(d, " c{} {} {} {} {} {}", d1x, d1y, d2x, d2y, dx, dy);
                        last_cmd = 'c';
                    }
                    cur_x = tx;
                    cur_y = ty;
                    seg_count += 1;
                }
            }
        }
        if seg_count == prev_segs {
            d.truncate(start_len);
            cur_x = prev_x;
            cur_y = prev_y;
            continue;
        }
        if chain.closed {
            d.push('z');
            cur_x = sx;
            cur_y = sy;
        }
    }

    (d, seg_count)
}

fn escape_xml_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

pub fn render_svg_document(width: u32, height: u32, layers: &[VectorLayer]) -> VectorDocument {
    render_svg_document_with_options(width, height, layers, &SvgRenderOptions::default())
}

pub fn render_svg_document_with_options(
    width: u32,
    height: u32,
    layers: &[VectorLayer],
    opts: &SvgRenderOptions,
) -> VectorDocument {
    let viewbox = format!("0 0 {} {}", u64::from(width) * 10, u64::from(height) * 10);
    let (w_attr, h_attr) = match &opts.output_size {
        Some(spec) if spec.width.is_finite() && spec.height.is_finite() && !spec.unit.is_empty() && spec.unit != "px" => {
            let unit = escape_xml_attr(&spec.unit);
            (format!("{}{}", spec.width, unit), format!("{}{}", spec.height, unit))
        }
        Some(spec) if spec.width.is_finite() && spec.height.is_finite() => {
            (format!("{}", spec.width), format!("{}", spec.height))
        }
        None | Some(_) => (width.to_string(), height.to_string()),
    };

    let mut svg = String::with_capacity(2048);
    if opts.standalone_xml {
        svg.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    }
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="{}">"#,
        w_attr, h_attr, viewbox
    );

    let has_defs = !opts.gradients.is_empty()
        || !opts.radial_gradients.is_empty()
        || !opts.mesh_layers.is_empty();
    if has_defs {
        svg.push_str("  <defs>\n");
        let mut all_grads: Vec<&LinearGradientDef> = opts.gradients.values().collect();
        for mesh in opts.mesh_layers.values() {
            if let Some(bg) = &mesh.base_grad {
                all_grads.push(bg);
            }
        }
        all_grads.sort_by(|a, b| a.id.cmp(&b.id));
        all_grads.dedup_by(|a, b| a.id == b.id);
        for g in all_grads {
            let gid = escape_xml_attr(&g.id);
            let _ = writeln!(
                svg,
                r#"    <linearGradient id="{}" gradientUnits="userSpaceOnUse" x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}">"#,
                gid, g.x1_10x, g.y1_10x, g.x2_10x, g.y2_10x
            );
            for &(pct, col) in &g.stops {
                let _ = writeln!(
                    svg,
                    r#"      <stop offset="{}%" stop-color="{}"/>"#,
                    pct,
                    col.to_hex()
                );
            }
            svg.push_str("    </linearGradient>\n");
        }
        let mut all_radial: Vec<&RadialGradientDef> = opts.radial_gradients.values().collect();
        for mesh in opts.mesh_layers.values() {
            if let Some(rg) = &mesh.base_radial {
                all_radial.push(rg);
            }
        }
        all_radial.sort_by(|a, b| a.id.cmp(&b.id));
        all_radial.dedup_by(|a, b| a.id == b.id);
        for g in all_radial {
            let gid = escape_xml_attr(&g.id);
            let _ = writeln!(
                svg,
                r#"    <radialGradient id="{}" gradientUnits="userSpaceOnUse" cx="{:.1}" cy="{:.1}" r="{:.1}">"#,
                gid, g.cx_10x, g.cy_10x, g.r_10x
            );
            for &(pct, col) in &g.stops {
                let _ = writeln!(
                    svg,
                    r#"      <stop offset="{}%" stop-color="{}"/>"#,
                    pct,
                    col.to_hex()
                );
            }
            svg.push_str("    </radialGradient>\n");
        }
        let mut mesh_defs: Vec<&MeshGradientLayer> = opts.mesh_layers.values().collect();
        mesh_defs.sort_by(|a, b| a.id.cmp(&b.id));
        for mesh in mesh_defs {
            let mid = escape_xml_attr(&mesh.id);
            let (x0, y0, x1, y1) = mesh.bbox_10x;
            let mw = (x1 - x0).max(1.0);
            let mh = (y1 - y0).max(1.0);
            let _ = writeln!(
                svg,
                r#"    <mask id="mask_{}" maskUnits="userSpaceOnUse" x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" style="mask-type:alpha">"#,
                mid, x0, y0, mw, mh
            );
            for d in &mesh.mask_paths {
                let _ = writeln!(
                    svg,
                    r##"      <path fill="#ffffff" fill-rule="evenodd" d="{}"/>"##,
                    escape_xml_attr(d)
                );
            }
            svg.push_str("    </mask>\n");

            if !mesh.broad_blobs.is_empty() {
                let pad = mesh.broad_std_10x * 3.0;
                let _ = writeln!(
                    svg,
                    r#"    <filter id="f_broad_{}" x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" color-interpolation-filters="sRGB" filterUnits="userSpaceOnUse">"#,
                    mid,
                    x0 - pad,
                    y0 - pad,
                    mw + pad * 2.0,
                    mh + pad * 2.0
                );
                svg.push_str(r#"      <feFlood flood-opacity="0" result="bg"/>"#);
                svg.push('\n');
                svg.push_str(r#"      <feBlend in="SourceGraphic" in2="bg" result="shape"/>"#);
                svg.push('\n');
                if mesh.turbulence_grain {
                    let _ = writeln!(
                        svg,
                        r#"      <feGaussianBlur in="shape" stdDeviation="{:.1}" result="blurred"/>"#,
                        mesh.broad_std_10x
                    );
                    svg.push_str(r#"      <feTurbulence type="fractalNoise" baseFrequency="0.065" numOctaves="2" stitchTiles="stitch" result="turb"/>"#);
                    svg.push('\n');
                    svg.push_str(r#"      <feColorMatrix type="matrix" in="turb" values="0.33 0.33 0.33 0 0  0.33 0.33 0.33 0 0  0.33 0.33 0.33 0 0  0 0 0 0.035 0" result="grain"/>"#);
                    svg.push('\n');
                    svg.push_str(r#"      <feBlend in="blurred" in2="grain" mode="overlay"/>"#);
                    svg.push('\n');
                } else {
                    let _ = writeln!(
                        svg,
                        r#"      <feGaussianBlur in="shape" stdDeviation="{:.1}"/>"#,
                        mesh.broad_std_10x
                    );
                }
                svg.push_str("    </filter>\n");
            }
            if !mesh.detail_blobs.is_empty() {
                let pad = mesh.detail_std_10x * 3.0;
                let _ = writeln!(
                    svg,
                    r#"    <filter id="f_detail_{}" x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" color-interpolation-filters="sRGB" filterUnits="userSpaceOnUse">"#,
                    mid,
                    x0 - pad,
                    y0 - pad,
                    mw + pad * 2.0,
                    mh + pad * 2.0
                );
                let _ = writeln!(
                    svg,
                    r#"      <feGaussianBlur stdDeviation="{:.1}"/>"#,
                    mesh.detail_std_10x
                );
                svg.push_str("    </filter>\n");
            }
        }
        svg.push_str("  </defs>\n");
    }

    let write_mesh_group = |svg: &mut String, elem_id: &str, mesh: &MeshGradientLayer, indent: &str| {
        let mid = escape_xml_attr(&mesh.id);
        let eid = escape_xml_attr(elem_id);
        let (x0, y0, x1, y1) = mesh.bbox_10x;
        let mw = (x1 - x0).max(1.0);
        let mh = (y1 - y0).max(1.0);
        let _ = writeln!(svg, r#"{indent}<g id="{}" mask="url(#mask_{})">"#, eid, mid);
        let base_fill_attr = mesh
            .base_grad
            .as_ref()
            .map(|g| format!("url(#{})", escape_xml_attr(&g.id)))
            .or_else(|| mesh.base_radial.as_ref().map(|g| format!("url(#{})", escape_xml_attr(&g.id))))
            .unwrap_or_else(|| mesh.base_fill.to_hex());
        let _ = writeln!(
            svg,
            r#"{indent}  <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="{}"/>"#,
            x0, y0, mw, mh, base_fill_attr
        );
        if !mesh.broad_blobs.is_empty() {
            let _ = writeln!(svg, r#"{indent}  <g filter="url(#f_broad_{})">"#, mid);
            for blob in &mesh.broad_blobs {
                let op_attr = if (blob.opacity - 1.0).abs() > 0.01 {
                    format!(r#" fill-opacity="{:.2}""#, blob.opacity)
                } else {
                    String::new()
                };
                for d in &blob.paths {
                    let _ = writeln!(
                        svg,
                        r#"{indent}    <path fill="{}"{} d="{}"/>"#,
                        blob.color.to_hex(),
                        op_attr,
                        escape_xml_attr(d)
                    );
                }
            }
            let _ = writeln!(svg, "{indent}  </g>");
        }
        if !mesh.detail_blobs.is_empty() {
            let _ = writeln!(svg, r#"{indent}  <g filter="url(#f_detail_{})">"#, mid);
            for blob in &mesh.detail_blobs {
                let op_attr = if (blob.opacity - 1.0).abs() > 0.01 {
                    format!(r#" fill-opacity="{:.2}""#, blob.opacity)
                } else {
                    String::new()
                };
                for d in &blob.paths {
                    let _ = writeln!(
                        svg,
                        r#"{indent}    <path fill="{}"{} d="{}"/>"#,
                        blob.color.to_hex(),
                        op_attr,
                        escape_xml_attr(d)
                    );
                }
            }
            let _ = writeln!(svg, "{indent}  </g>");
        }
        let _ = writeln!(svg, "{indent}</g>");
    };

    let pbn_mode = !opts.paint_by_numbers.is_empty();
    for layer in layers {
        if !pbn_mode {
            if let Some(mesh) = opts.mesh_layers.get(&layer.id) {
                write_mesh_group(&mut svg, &layer.id, mesh, "  ");
                continue;
            }
        }
        let fill_attr = if pbn_mode {
            "none".to_string()
        } else if let Some(grad) = opts.gradients.get(&layer.id) {
            format!("url(#{})", escape_xml_attr(&grad.id))
        } else if let Some(grad) = opts.radial_gradients.get(&layer.id) {
            format!("url(#{})", escape_xml_attr(&grad.id))
        } else {
            layer.fill.map_or_else(|| "none".to_string(), |c| c.to_hex())
        };

        let mut group_attrs = format!(
            r#"  <g id="{}" fill="{}" fill-rule="{}""#,
            escape_xml_attr(&layer.id),
            fill_attr,
            escape_xml_attr(&layer.fill_rule)
        );
        if let Some(&op) = opts.layer_opacities.get(&layer.id) {
            if !pbn_mode && (op - 1.0).abs() > 0.01 {
                let _ = write!(group_attrs, r#" fill-opacity="{:.2}""#, op);
            }
        }
        if pbn_mode {
            group_attrs.push_str(r##" stroke="#444444" stroke-width="5" stroke-linejoin="round""##);
        } else if opts.debug_xray {
            group_attrs.push_str(r#" fill-opacity="0.5" stroke="rgba(0,255,0,0.5)" stroke-width="10""#);
        } else if let Some(stroke) = layer.stroke {
            let sw = layer.stroke_width_10x.unwrap_or(10);
            let _ = write!(
                group_attrs,
                r#" stroke="{}" stroke-width="{}" stroke-linecap="round" stroke-linejoin="round""#,
                stroke.to_hex(),
                sw
            );
        }
        group_attrs.push('>');
        let _ = writeln!(svg, "{group_attrs}");
        for p in &layer.paths {
            if !pbn_mode {
                if let Some(mesh) = opts.mesh_layers.get(&p.id) {
                    write_mesh_group(&mut svg, &p.id, mesh, "    ");
                    continue;
                }
            }
            let path_fill_attr = if !pbn_mode {
                if let Some(g) = opts.gradients.get(&p.id) {
                    format!(r#" fill="url(#{})""#, g.id)
                } else if let Some(g) = opts.radial_gradients.get(&p.id) {
                    format!(r#" fill="url(#{})""#, g.id)
                } else if let Some(col) = opts.path_fills.get(&p.id) {
                    format!(r#" fill="{}""#, col.to_hex())
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            if opts.emit_circle_primitives {
                if let Some(&(cx, cy, r)) = opts.circle_paths.get(&p.id) {
                    if cx.is_finite() && cy.is_finite() && r.is_finite() {
                        let _ = writeln!(
                            svg,
                            r#"    <circle id="{}"{} cx="{:.1}" cy="{:.1}" r="{:.1}"/>"#,
                            escape_xml_attr(&p.id),
                            path_fill_attr,
                            cx * 10.0,
                            cy * 10.0,
                            r * 10.0
                        );
                        continue;
                    }
                }
            }
            let _ = writeln!(
                svg,
                r#"    <path id="{}"{} d="{}"/>"#,
                escape_xml_attr(&p.id),
                path_fill_attr,
                escape_xml_attr(&p.d)
            );
        }
        let _ = writeln!(svg, "  </g>");
    }

    if !opts.paint_by_numbers.is_empty() {
        svg.push_str("  <g id=\"paintbynumberslabels\">\n");
        for lbl in &opts.paint_by_numbers {
            if !lbl.x.is_finite() || !lbl.y.is_finite() {
                continue;
            }
            let c_hex = format!("#{:02x}{:02x}{:02x}", lbl.luma, lbl.luma, lbl.luma);
            let stroke_hex = if lbl.luma < 128 { "#ffffff" } else { "#000000" };
            let raw_r = if lbl.radius.is_finite() { lbl.radius } else { 5.0 };
            let font_size = (raw_r * 8.0).clamp(40.0, 280.0);
            let sw = font_size / 50.0;
            let _ = writeln!(
                svg,
                r#"    <text x="{:.1}" y="{:.1}" font-family="Arial" font-size="{:.1}" fill="{}" stroke="{}" stroke-width="{:.2}" dominant-baseline="middle" text-anchor="middle" opacity="0.80">{}</text>"#,
                lbl.x * 10.0,
                lbl.y * 10.0,
                font_size,
                c_hex,
                stroke_hex,
                sw,
                lbl.color_index + 1
            );
        }
        svg.push_str("  </g>\n");
    }

    if opts.debug_xray {
        write_xray_group(&mut svg, layers, opts);
    }

    svg.push_str("</svg>\n");

    VectorDocument {
        width,
        height,
        viewbox,
        layers: layers.to_vec(),
        svg,
    }
}

/// Remove duplicate paths that share identical layer paint and path data (`d`).
pub fn deduplicate_layer_paths(layers: &mut [VectorLayer]) {
    let mut seen: HashSet<(Option<u32>, Option<u32>, Option<u32>, String)> = HashSet::new();
    for layer in layers.iter_mut().rev() {
        let f = layer.fill.map(|c| c.to_u32());
        let s = layer.stroke.map(|c| c.to_u32());
        let sw = layer.stroke_width_10x;
        layer.paths.retain(|p| seen.insert((f, s, sw, p.d.clone())));
    }
}

fn write_xray_group(svg: &mut String, layers: &[VectorLayer], opts: &SvgRenderOptions) {
    svg.push_str(r#"  <g id="xray" fill="lightgreen" stroke="green" stroke-width="5">"#);
    svg.push('\n');
    let mut seen: HashSet<(i64, i64)> = HashSet::new();
    for layer in layers {
        for p in &layer.paths {
            if opts.emit_circle_primitives {
                if let Some(&(cx, cy, _)) = opts.circle_paths.get(&p.id) {
                    let key = ((cx * 10.0).round() as i64 - 12, (cy * 10.0).round() as i64 - 12);
                    if seen.insert(key) {
                        let _ = writeln!(svg, r#"    <rect x="{}" y="{}" width="24" height="24"/>"#, key.0, key.1);
                    }
                    continue;
                }
            }
            let (line_pts, curve_pts) = extract_path_anchors_10x(&p.d);
            for (x, y) in line_pts {
                let key = (x - 10, y - 10);
                if seen.insert(key) {
                    let _ = writeln!(svg, r#"    <rect x="{}" y="{}" width="20" height="20"/>"#, key.0, key.1);
                }
            }
            for (x, y) in curve_pts {
                let key = (x - 15, y - 15);
                if seen.insert(key) {
                    let _ = writeln!(svg, r#"    <rect x="{}" y="{}" width="30" height="30"/>"#, key.0, key.1);
                }
            }
        }
    }
    svg.push_str("  </g>\n");
}

fn extract_path_anchors_10x(d: &str) -> (Vec<(i64, i64)>, Vec<(i64, i64)>) {
    let mut line_pts = Vec::new();
    let mut curve_pts = Vec::new();
    let bytes = d.as_bytes();
    let mut i = 0;
    let mut cmd = b'M';
    let mut cx = 0i64;
    let mut cy = 0i64;
    let mut sx = 0i64;
    let mut sy = 0i64;

    let read_num = |idx: &mut usize| -> Option<i64> {
        while *idx < bytes.len() && (bytes[*idx] == b' ' || bytes[*idx] == b',' || bytes[*idx] == b'\n') {
            *idx += 1;
        }
        if *idx >= bytes.len() {
            return None;
        }
        let start = *idx;
        if bytes[*idx] == b'-' || bytes[*idx] == b'+' {
            *idx += 1;
        }
        let mut any = false;
        while *idx < bytes.len() && (bytes[*idx].is_ascii_digit() || bytes[*idx] == b'.') {
            any = true;
            *idx += 1;
        }
        if !any {
            *idx = start;
            return None;
        }
        std::str::from_utf8(&bytes[start..*idx])
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map(|v| v.round() as i64)
    };

    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
            if cmd == b'z' || cmd == b'Z' {
                cx = sx;
                cy = sy;
                continue;
            }
        }
        match cmd {
            b'M' => {
                if let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) {
                    cx = x;
                    cy = y;
                    sx = x;
                    sy = y;
                    cmd = b'L';
                } else {
                    break;
                }
            }
            b'm' => {
                if let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) {
                    cx += dx;
                    cy += dy;
                    sx = cx;
                    sy = cy;
                    cmd = b'l';
                } else {
                    break;
                }
            }
            b'L' => {
                if let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) {
                    cx = x;
                    cy = y;
                    line_pts.push((cx, cy));
                } else {
                    break;
                }
            }
            b'l' => {
                if let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) {
                    cx += dx;
                    cy += dy;
                    line_pts.push((cx, cy));
                } else {
                    break;
                }
            }
            b'C' => {
                if let (Some(_), Some(_), Some(_), Some(_), Some(x), Some(y)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) {
                    cx = x;
                    cy = y;
                    curve_pts.push((cx, cy));
                } else {
                    break;
                }
            }
            b'c' => {
                if let (Some(_), Some(_), Some(_), Some(_), Some(dx), Some(dy)) = (
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                    read_num(&mut i),
                ) {
                    cx += dx;
                    cy += dy;
                    curve_pts.push((cx, cy));
                } else {
                    break;
                }
            }
            _ => i += 1,
        }
    }

    (line_pts, curve_pts)
}
