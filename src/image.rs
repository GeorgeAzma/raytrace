use std::{fs::File, io::Write};

use crate::{
    ResultAny,
    vec::{Vec3, Vec3u},
};

pub struct Image {
    width: u32,
    height: u32,
    pixels: Vec<Vec3>,
}

impl Image {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![Vec3::ZERO; width as usize * height as usize],
        }
    }

    pub fn set(&mut self, x: u32, y: u32, rgb: Vec3) {
        self.pixels[x as usize + y as usize * self.width as usize] = rgb;
    }

    pub fn print(&self) {
        for y in (0..self.height).step_by(2) {
            for x in 0..self.width {
                let top_i = (y * self.width + x) as usize;
                let top: Vec3u = (self.pixels[top_i].clamp_scalar(0.0, 1.0) * 255.0)
                    .round()
                    .into();

                if y + 1 < self.height {
                    let bot_i = ((y + 1) * self.width + x) as usize;
                    let bot: Vec3u = (self.pixels[bot_i].clamp_scalar(0.0, 1.0) * 255.0)
                        .round()
                        .into();
                    // Foreground = Top, Background = Bottom
                    print!(
                        "\x1b[38;2;{};{};{}m\x1b[48;2;{};{};{}m▀\x1b[0m",
                        top.x(),
                        top.y(),
                        top.z(),
                        bot.x(),
                        bot.y(),
                        bot.z()
                    );
                } else {
                    // Odd height: just print the top half
                    print!("\x1b[38;2;{};{};{}m▀\x1b[0m", top.x(), top.y(), top.z());
                }
            }
            println!();
        }
    }

    pub fn save(&self, path: &str) -> ResultAny {
        let mut file = File::create(path)?;
        let header = format!("P6\n{} {}\n255\n", self.width, self.height);
        let total_size = header.len() + (self.width * self.height * 3) as usize;
        let mut buffer = Vec::with_capacity(total_size);
        buffer.extend_from_slice(header.as_bytes());
        for &pixel in &self.pixels {
            let rgb: Vec3u = (pixel.clamp_scalar(0.0, 1.0) * 255.0).round().into();
            buffer.extend_from_slice(&[rgb.x() as u8, rgb.y() as u8, rgb.z() as u8]);
        }
        file.write_all(&buffer)?;
        file.flush()?;
        Ok(())
    }

    pub fn pixels(&mut self) -> &mut [Vec3] {
        &mut self.pixels
    }
}
