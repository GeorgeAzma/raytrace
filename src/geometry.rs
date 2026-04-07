use crate::vec::Vec3;

pub struct Hit {
    #[allow(unused)]
    pub t: f32,
    pub n: Vec3,
}

impl Hit {
    pub fn new(t: f32, n: Vec3) -> Self {
        Self { t, n }
    }
}

pub trait Geometry {
    fn intersect(&self, ray: Ray) -> Option<Hit>;
}

pub struct Ray {
    pub p: Vec3,
    pub d: Vec3,
}

impl Ray {
    pub fn new(position: Vec3, direction: Vec3) -> Self {
        Self {
            p: position,
            d: direction,
        }
    }

    pub fn at(&self, t: f32) -> Vec3 {
        self.p + self.d * t
    }
}

pub struct Sphere {
    p: Vec3,
    r: f32,
}

impl Sphere {
    pub fn new(position: Vec3, radius: f32) -> Self {
        Self {
            p: position,
            r: radius,
        }
    }
}

impl Geometry for Sphere {
    fn intersect(&self, r: Ray) -> Option<Hit> {
        // Ray-Sphere intersection:
        // Ray: P(t) = O + tD
        // Sphere: (P - C)·(P - C) = r^2
        // Substitute P(t): (O + tD - C)·(O + tD - C) = r^2
        // Let L = O - C: (tD + L)·(tD + L) = r^2
        // t^2(D·D) + 2t(D·L) + (L·L) - r^2 = 0
        // This is a quadratic equation at^2 + bt + c = 0 where:
        // a = D·D = 1
        // b = 2(D·L)
        // c = L·L - r^2
        //
        // t = (-b ± sqrt(b^2 - 4ac)) / 2a
        // t = (-2(D·L) ± sqrt(4(D·L)^2 - 4ac)) / 2(D·D)
        // t = (-2(D·L) ± 2sqrt((D·L)^2 - ac)) / 2(D·D)
        // t = (-(D·L) ± sqrt(|D·L|^2 - ac)) / |D|^2

        let l = r.p - self.p;
        let dl = r.d.dot(l);
        let c = l.len2() - self.r * self.r;
        let discriminant = dl * dl - c;

        if discriminant < 0.0 {
            None
        } else {
            let sqrt_d = discriminant.sqrt();
            let t1 = -dl - sqrt_d;
            let t2 = -dl + sqrt_d;
            let t = if t1 > 0.0 { t1 } else { t2 };
            (t > 0.0).then(|| {
                let p = r.at(t);
                let n = (p - self.p).norm();
                Hit::new(t, n)
            })
        }
    }
}
