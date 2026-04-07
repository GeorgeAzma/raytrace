#![feature(portable_simd)]
#![feature(macro_metavar_expr)]
mod geometry;
mod image;
mod vec;
use std::{error::Error, hint::black_box, time::Instant};

use rayon::prelude::*;

use crate::{
    geometry::{Geometry, Ray, Sphere},
    image::Image,
    vec::{Vec2, Vec3},
};

pub type ResultAny<T = ()> = Result<T, Box<dyn Error>>;

pub struct RayTracer {
    width: u32,
    height: u32,
    camera: Vec3,
    sphere: Sphere,
    uv_scale: Vec2,
}

impl RayTracer {
    pub fn new(width: u32, height: u32) -> Self {
        let res = Vec2::new(width as f32, height as f32);
        let uv_scale = res / res.min_elem();
        Self {
            width,
            height,
            camera: -Vec3::Z,
            sphere: Sphere::new(Vec3::ZERO, 0.5),
            uv_scale,
        }
    }

    pub fn render(&self) -> Image {
        let mut image = Image::new(self.width, self.height);
        let t = Instant::now();
        image
            .pixels()
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, px)| {
                let (x, y) = (i as u32 % self.width, i as u32 / self.width);
                let uv = Vec2::new(
                    (x as f32 + 0.5) / self.width as f32,
                    (self.height as f32 - 0.5 - y as f32) / self.height as f32,
                );
                *px = self.render_pixel(uv);
            });
        println!("{:?}", Instant::now() - t);
        image
    }

    fn render_pixel(&self, uv: Vec2) -> Vec3 {
        let nuv = (uv * 2.0 - 1.0) * self.uv_scale;
        let dir = Vec3::new(nuv.x(), nuv.y(), 1.0).norm();
        let r = Ray::new(self.camera, dir);
        let hit = self.sphere.intersect(r);
        if let Some(hit) = hit {
            hit.n.abs()
        } else {
            Vec3::ZERO
        }
    }
}

// cargo watch -c -q -w "src" -x "run --release"
fn main() -> ResultAny {
    let tracer = RayTracer::new(1000, 1000);
    let image = tracer.render();
    // image.print();
    black_box(image);
    // image.save("out.ppm")?;
    Ok(())
}
