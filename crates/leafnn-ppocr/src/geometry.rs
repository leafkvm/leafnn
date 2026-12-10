use leafnn_types::{Point, Quad};

/// Pixels on the border of one text region of the probability map.
pub struct Contour {
    pub points: Vec<Point>,
}

/// A rectangle at any angle: corners in order around it, `width` along the
/// edge from the first corner to the second.
pub struct RotatedRect {
    pub corners: [Point; 4],
    pub width: f32,
    pub height: f32,
}

impl Contour {
    /// Convex hull (monotone chain), counter-clockwise with y down.
    fn hull(mut self) -> Vec<Point> {
        let points = &mut self.points;
        points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
        points.dedup();
        if points.len() < 3 {
            return self.points;
        }
        let mut lower: Vec<Point> = Vec::new();
        for &p in points.iter() {
            while lower.len() >= 2 && lower[lower.len() - 2].cross(lower[lower.len() - 1], p) <= 0.
            {
                lower.pop();
            }
            lower.push(p);
        }
        let mut upper: Vec<Point> = Vec::new();
        for &p in points.iter().rev() {
            while upper.len() >= 2 && upper[upper.len() - 2].cross(upper[upper.len() - 1], p) <= 0.
            {
                upper.pop();
            }
            upper.push(p);
        }
        lower.pop();
        upper.pop();
        lower.extend(upper);
        lower
    }

    /// The minimum-area enclosing rectangle: one of its sides lies on an edge
    /// of the convex hull, so every hull edge is tried.
    pub fn min_area_rect(self) -> Option<RotatedRect> {
        let hull = self.hull();
        if hull.len() < 3 {
            return None;
        }
        let mut best: Option<(RotatedRect, f32)> = None;
        for (i, &a) in hull.iter().enumerate() {
            let b = hull[(i + 1) % hull.len()];
            let length = a.distance(b);
            if length == 0. {
                continue;
            }
            let (ux, uy) = ((b.x - a.x) / length, (b.y - a.y) / length);
            let (mut lo_u, mut hi_u, mut lo_v, mut hi_v) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for p in &hull {
                let u = (p.x - a.x) * ux + (p.y - a.y) * uy;
                let v = -(p.x - a.x) * uy + (p.y - a.y) * ux;
                lo_u = lo_u.min(u);
                hi_u = hi_u.max(u);
                lo_v = lo_v.min(v);
                hi_v = hi_v.max(v);
            }
            let area = (hi_u - lo_u) * (hi_v - lo_v);
            if best.as_ref().is_none_or(|(_, best_area)| area < *best_area) {
                let corner = |u: f32, v: f32| Point {
                    x: a.x + u * ux - v * uy,
                    y: a.y + u * uy + v * ux,
                };
                let rect = RotatedRect {
                    corners: [
                        corner(lo_u, lo_v),
                        corner(hi_u, lo_v),
                        corner(hi_u, hi_v),
                        corner(lo_u, hi_v),
                    ],
                    width: hi_u - lo_u,
                    height: hi_v - lo_v,
                };
                best = Some((rect, area));
            }
        }
        best.map(|(rect, _)| rect)
    }
}

impl RotatedRect {
    /// Grows the rectangle by `area * ratio / perimeter` on every side (the
    /// DB unclip, which restores the text extent around its shrunk kernel),
    /// clamps it to `0..=max_x` x `0..=max_y` and orders the corners from
    /// the top-left one (smallest x + y), clockwise.
    pub fn unclip(&self, ratio: f32, max_x: f32, max_y: f32) -> Quad {
        let (w, h) = (self.width, self.height);
        let d = w * h * ratio / (2. * (w + h));
        let mut q = self.corners;
        let cx = q.iter().map(|p| p.x).sum::<f32>() / 4.;
        let cy = q.iter().map(|p| p.y).sum::<f32>() / 4.;
        let (ux, uy) = ((q[1].x - q[0].x) / w, (q[1].y - q[0].y) / w);
        for p in &mut q {
            let (dx, dy) = (p.x - cx, p.y - cy);
            let u = (dx * ux + dy * uy) * (w + 2. * d) / w;
            let v = (-dx * uy + dy * ux) * (h + 2. * d) / h;
            p.x = (cx + u * ux - v * uy).clamp(0., max_x);
            p.y = (cy + u * uy + v * ux).clamp(0., max_y);
        }
        let first = (0..4)
            .min_by(|&a, &b| (q[a].x + q[a].y).total_cmp(&(q[b].x + q[b].y)))
            .unwrap_or(0);
        q.rotate_left(first);
        if q[0].cross(q[1], q[2]) < 0. {
            q.swap(1, 3);
        }
        Quad { points: q }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_and_corner_order() -> Result<(), String> {
        // Corners of a 10 x 4 rectangle, edge midpoints and an interior point.
        let points = [
            (2., 3.),
            (12., 3.),
            (12., 7.),
            (2., 7.),
            (7., 3.),
            (12., 5.),
            (7., 5.),
        ]
        .map(|(x, y)| Point { x, y })
        .to_vec();
        let rect = Contour { points }.min_area_rect().ok_or("no rectangle")?;
        assert!((rect.width * rect.height - 40.).abs() < 1e-3);
        let quad = rect.unclip(0., 100., 100.);
        // Top-left first, then clockwise on screen (y down).
        let expected = [(2., 3.), (12., 3.), (12., 7.), (2., 7.)];
        for (p, (x, y)) in quad.points.iter().zip(expected) {
            assert!(
                (p.x - x).abs() < 1e-3 && (p.y - y).abs() < 1e-3,
                "{:?}",
                quad.points
            );
        }
        Ok(())
    }
}
