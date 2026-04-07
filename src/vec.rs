#![allow(dead_code)]
use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Mul, MulAssign, Neg, Not, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};
#[cfg(feature = "simd")]
use std::simd::{
    StdFloat,
    cmp::{SimdOrd, SimdPartialOrd},
    f32x4, i32x4,
    num::{SimdFloat, SimdInt, SimdUint},
    simd_swizzle, u32x4,
};

// ============================================================================
// Common Operator Macros
// ============================================================================

macro_rules! impl_arith_ops {
    ($vec:ident, $scalar:ty, $simd:ty, [$($i:tt),+]) => {
        // Vec op Vec
        #[cfg(feature = "simd")]
        impl Add for $vec { type Output = Self; #[inline] fn add(self, rhs: Self) -> Self { Self(self.0 + rhs.0) } }
        #[cfg(feature = "simd")]
        impl Sub for $vec { type Output = Self; #[inline] fn sub(self, rhs: Self) -> Self { Self(self.0 - rhs.0) } }
        #[cfg(feature = "simd")]
        impl Mul for $vec { type Output = Self; #[inline] fn mul(self, rhs: Self) -> Self { Self(self.0 * rhs.0) } }
        #[cfg(feature = "simd")]
        impl Div for $vec { type Output = Self; #[inline] fn div(self, rhs: Self) -> Self { Self(self.0 / rhs.0) } }
        #[cfg(feature = "simd")]
        impl Rem for $vec { type Output = Self; #[inline] fn rem(self, rhs: Self) -> Self { Self(self.0 % rhs.0) } }
        #[cfg(not(feature = "simd"))]
        impl Add for $vec { type Output = Self; #[inline] fn add(self, rhs: Self) -> Self { Self([$(self.0[$i] + rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Sub for $vec { type Output = Self; #[inline] fn sub(self, rhs: Self) -> Self { Self([$(self.0[$i] - rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Mul for $vec { type Output = Self; #[inline] fn mul(self, rhs: Self) -> Self { Self([$(self.0[$i] * rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Div for $vec { type Output = Self; #[inline] fn div(self, rhs: Self) -> Self { Self([$(self.0[$i] / rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Rem for $vec { type Output = Self; #[inline] fn rem(self, rhs: Self) -> Self { Self([$(self.0[$i] % rhs.0[$i]),+]) } }

        // Vec op scalar
        #[cfg(feature = "simd")]
        impl Mul<$scalar> for $vec { type Output = Self; #[inline] fn mul(self, rhs: $scalar) -> Self { Self(self.0 * <$simd>::splat(rhs)) } }
        #[cfg(feature = "simd")]
        impl Div<$scalar> for $vec { type Output = Self; #[inline] fn div(self, rhs: $scalar) -> Self { Self(self.0 / <$simd>::splat(rhs)) } }
        #[cfg(feature = "simd")]
        impl Add<$scalar> for $vec { type Output = Self; #[inline] fn add(self, rhs: $scalar) -> Self { Self(self.0 + <$simd>::splat(rhs)) } }
        #[cfg(feature = "simd")]
        impl Sub<$scalar> for $vec { type Output = Self; #[inline] fn sub(self, rhs: $scalar) -> Self { Self(self.0 - <$simd>::splat(rhs)) } }
        #[cfg(feature = "simd")]
        impl Rem<$scalar> for $vec { type Output = Self; #[inline] fn rem(self, rhs: $scalar) -> Self { Self(self.0 % <$simd>::splat(rhs)) } }
        #[cfg(not(feature = "simd"))]
        impl Mul<$scalar> for $vec { type Output = Self; #[inline] fn mul(self, rhs: $scalar) -> Self { Self([$(self.0[$i] * rhs),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Div<$scalar> for $vec { type Output = Self; #[inline] fn div(self, rhs: $scalar) -> Self { Self([$(self.0[$i] / rhs),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Add<$scalar> for $vec { type Output = Self; #[inline] fn add(self, rhs: $scalar) -> Self { Self([$(self.0[$i] + rhs),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Sub<$scalar> for $vec { type Output = Self; #[inline] fn sub(self, rhs: $scalar) -> Self { Self([$(self.0[$i] - rhs),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Rem<$scalar> for $vec { type Output = Self; #[inline] fn rem(self, rhs: $scalar) -> Self { Self([$(self.0[$i] % rhs),+]) } }

        // Assign ops
        #[cfg(feature = "simd")]
        impl AddAssign for $vec { #[inline] fn add_assign(&mut self, rhs: Self) { self.0 += rhs.0; } }
        #[cfg(feature = "simd")]
        impl SubAssign for $vec { #[inline] fn sub_assign(&mut self, rhs: Self) { self.0 -= rhs.0; } }
        #[cfg(feature = "simd")]
        impl MulAssign for $vec { #[inline] fn mul_assign(&mut self, rhs: Self) { self.0 *= rhs.0; } }
        #[cfg(feature = "simd")]
        impl DivAssign for $vec { #[inline] fn div_assign(&mut self, rhs: Self) { self.0 /= rhs.0; } }
        #[cfg(feature = "simd")]
        impl RemAssign for $vec { #[inline] fn rem_assign(&mut self, rhs: Self) { self.0 %= rhs.0; } }
        #[cfg(not(feature = "simd"))]
        impl AddAssign for $vec { #[inline] fn add_assign(&mut self, rhs: Self) { $(self.0[$i] += rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl SubAssign for $vec { #[inline] fn sub_assign(&mut self, rhs: Self) { $(self.0[$i] -= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl MulAssign for $vec { #[inline] fn mul_assign(&mut self, rhs: Self) { $(self.0[$i] *= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl DivAssign for $vec { #[inline] fn div_assign(&mut self, rhs: Self) { $(self.0[$i] /= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl RemAssign for $vec { #[inline] fn rem_assign(&mut self, rhs: Self) { $(self.0[$i] %= rhs.0[$i];)+ } }

        #[cfg(feature = "simd")]
        impl AddAssign<$scalar> for $vec { #[inline] fn add_assign(&mut self, rhs: $scalar) { self.0 += <$simd>::splat(rhs); } }
        #[cfg(feature = "simd")]
        impl SubAssign<$scalar> for $vec { #[inline] fn sub_assign(&mut self, rhs: $scalar) { self.0 -= <$simd>::splat(rhs); } }
        #[cfg(feature = "simd")]
        impl MulAssign<$scalar> for $vec { #[inline] fn mul_assign(&mut self, rhs: $scalar) { self.0 *= <$simd>::splat(rhs); } }
        #[cfg(feature = "simd")]
        impl DivAssign<$scalar> for $vec { #[inline] fn div_assign(&mut self, rhs: $scalar) { self.0 /= <$simd>::splat(rhs); } }
        #[cfg(feature = "simd")]
        impl RemAssign<$scalar> for $vec { #[inline] fn rem_assign(&mut self, rhs: $scalar) { self.0 %= <$simd>::splat(rhs); } }
        #[cfg(not(feature = "simd"))]
        impl AddAssign<$scalar> for $vec { #[inline] fn add_assign(&mut self, rhs: $scalar) { $(self.0[$i] += rhs;)+ } }
        #[cfg(not(feature = "simd"))]
        impl SubAssign<$scalar> for $vec { #[inline] fn sub_assign(&mut self, rhs: $scalar) { $(self.0[$i] -= rhs;)+ } }
        #[cfg(not(feature = "simd"))]
        impl MulAssign<$scalar> for $vec { #[inline] fn mul_assign(&mut self, rhs: $scalar) { $(self.0[$i] *= rhs;)+ } }
        #[cfg(not(feature = "simd"))]
        impl DivAssign<$scalar> for $vec { #[inline] fn div_assign(&mut self, rhs: $scalar) { $(self.0[$i] /= rhs;)+ } }
        #[cfg(not(feature = "simd"))]
        impl RemAssign<$scalar> for $vec { #[inline] fn rem_assign(&mut self, rhs: $scalar) { $(self.0[$i] %= rhs;)+ } }

        impl Add<$vec> for $scalar { type Output = $vec; #[inline] fn add(self, rhs: $vec) -> $vec { rhs + self } }
        impl Mul<$vec> for $scalar { type Output = $vec; #[inline] fn mul(self, rhs: $vec) -> $vec { rhs * self } }

        #[cfg(feature = "simd")]
        impl Sub<$vec> for $scalar { type Output = $vec; #[inline] fn sub(self, rhs: $vec) -> $vec { $vec(<$simd>::splat(self) - rhs.0) } }
        #[cfg(not(feature = "simd"))]
        impl Sub<$vec> for $scalar { type Output = $vec; #[inline] fn sub(self, rhs: $vec) -> $vec { $vec([$(self - rhs.0[$i]),+]) } }

        #[cfg(feature = "simd")]
        impl Div<$vec> for $scalar { type Output = $vec; #[inline] fn div(self, rhs: $vec) -> $vec { $vec(<$simd>::splat(self) / rhs.0) } }
        #[cfg(not(feature = "simd"))]
        impl Div<$vec> for $scalar { type Output = $vec; #[inline] fn div(self, rhs: $vec) -> $vec { $vec([$(self / rhs.0[$i]),+]) } }

        #[cfg(feature = "simd")]
        impl Rem<$vec> for $scalar { type Output = $vec; #[inline] fn rem(self, rhs: $vec) -> $vec { $vec(<$simd>::splat(self) % rhs.0) } }
        #[cfg(not(feature = "simd"))]
        impl Rem<$vec> for $scalar { type Output = $vec; #[inline] fn rem(self, rhs: $vec) -> $vec { $vec([$(self % rhs.0[$i]),+]) } }
    };
}

macro_rules! impl_neg {
    ($vec:ident, [$($i:tt),+]) => {
        #[cfg(feature = "simd")]
        impl Neg for $vec { type Output = Self; #[inline] fn neg(self) -> Self { Self(-self.0) } }
        #[cfg(not(feature = "simd"))]
        impl Neg for $vec { type Output = Self; #[inline] fn neg(self) -> Self { Self([$(-self.0[$i]),+]) } }
    };
}

macro_rules! impl_bit_ops_i32 {
    ($vec:ident, [$($i:tt),+]) => {
        #[cfg(feature = "simd")]
        impl BitAnd for $vec { type Output = Self; #[inline] fn bitand(self, rhs: Self) -> Self { Self(self.0 & rhs.0) } }
        #[cfg(feature = "simd")]
        impl BitOr for $vec { type Output = Self; #[inline] fn bitor(self, rhs: Self) -> Self { Self(self.0 | rhs.0) } }
        #[cfg(feature = "simd")]
        impl BitXor for $vec { type Output = Self; #[inline] fn bitxor(self, rhs: Self) -> Self { Self(self.0 ^ rhs.0) } }
        #[cfg(feature = "simd")]
        impl Not for $vec { type Output = Self; #[inline] fn not(self) -> Self { Self(!self.0) } }
        #[cfg(feature = "simd")]
        impl Shl<i32> for $vec { type Output = Self; #[inline] fn shl(self, rhs: i32) -> Self { Self(self.0 << i32x4::splat(rhs)) } }
        #[cfg(feature = "simd")]
        impl Shr<i32> for $vec { type Output = Self; #[inline] fn shr(self, rhs: i32) -> Self { Self(self.0 >> i32x4::splat(rhs)) } }
        #[cfg(not(feature = "simd"))]
        impl BitAnd for $vec { type Output = Self; #[inline] fn bitand(self, rhs: Self) -> Self { Self([$(self.0[$i] & rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl BitOr for $vec { type Output = Self; #[inline] fn bitor(self, rhs: Self) -> Self { Self([$(self.0[$i] | rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl BitXor for $vec { type Output = Self; #[inline] fn bitxor(self, rhs: Self) -> Self { Self([$(self.0[$i] ^ rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Not for $vec { type Output = Self; #[inline] fn not(self) -> Self { Self([$(! self.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Shl<i32> for $vec { type Output = Self; #[inline] fn shl(self, rhs: i32) -> Self { Self([$(self.0[$i] << rhs),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Shr<i32> for $vec { type Output = Self; #[inline] fn shr(self, rhs: i32) -> Self { Self([$(self.0[$i] >> rhs),+]) } }

        #[cfg(feature = "simd")]
        impl BitAndAssign for $vec { #[inline] fn bitand_assign(&mut self, rhs: Self) { self.0 &= rhs.0; } }
        #[cfg(feature = "simd")]
        impl BitOrAssign for $vec { #[inline] fn bitor_assign(&mut self, rhs: Self) { self.0 |= rhs.0; } }
        #[cfg(feature = "simd")]
        impl BitXorAssign for $vec { #[inline] fn bitxor_assign(&mut self, rhs: Self) { self.0 ^= rhs.0; } }
        #[cfg(feature = "simd")]
        impl ShlAssign<i32> for $vec { #[inline] fn shl_assign(&mut self, rhs: i32) { self.0 <<= i32x4::splat(rhs); } }
        #[cfg(feature = "simd")]
        impl ShrAssign<i32> for $vec { #[inline] fn shr_assign(&mut self, rhs: i32) { self.0 >>= i32x4::splat(rhs); } }
        #[cfg(not(feature = "simd"))]
        impl BitAndAssign for $vec { #[inline] fn bitand_assign(&mut self, rhs: Self) { $(self.0[$i] &= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl BitOrAssign for $vec { #[inline] fn bitor_assign(&mut self, rhs: Self) { $(self.0[$i] |= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl BitXorAssign for $vec { #[inline] fn bitxor_assign(&mut self, rhs: Self) { $(self.0[$i] ^= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl ShlAssign<i32> for $vec { #[inline] fn shl_assign(&mut self, rhs: i32) { $(self.0[$i] <<= rhs;)+ } }
        #[cfg(not(feature = "simd"))]
        impl ShrAssign<i32> for $vec { #[inline] fn shr_assign(&mut self, rhs: i32) { $(self.0[$i] >>= rhs;)+ } }
    };
}

macro_rules! impl_bit_ops_u32 {
    ($vec:ident, [$($i:tt),+]) => {
        #[cfg(feature = "simd")]
        impl BitAnd for $vec { type Output = Self; #[inline] fn bitand(self, rhs: Self) -> Self { Self(self.0 & rhs.0) } }
        #[cfg(feature = "simd")]
        impl BitOr for $vec { type Output = Self; #[inline] fn bitor(self, rhs: Self) -> Self { Self(self.0 | rhs.0) } }
        #[cfg(feature = "simd")]
        impl BitXor for $vec { type Output = Self; #[inline] fn bitxor(self, rhs: Self) -> Self { Self(self.0 ^ rhs.0) } }
        #[cfg(feature = "simd")]
        impl Not for $vec { type Output = Self; #[inline] fn not(self) -> Self { Self(!self.0) } }
        #[cfg(feature = "simd")]
        impl Shl<u32> for $vec { type Output = Self; #[inline] fn shl(self, rhs: u32) -> Self { Self(self.0 << u32x4::splat(rhs)) } }
        #[cfg(feature = "simd")]
        impl Shr<u32> for $vec { type Output = Self; #[inline] fn shr(self, rhs: u32) -> Self { Self(self.0 >> u32x4::splat(rhs)) } }
        #[cfg(not(feature = "simd"))]
        impl BitAnd for $vec { type Output = Self; #[inline] fn bitand(self, rhs: Self) -> Self { Self([$(self.0[$i] & rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl BitOr for $vec { type Output = Self; #[inline] fn bitor(self, rhs: Self) -> Self { Self([$(self.0[$i] | rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl BitXor for $vec { type Output = Self; #[inline] fn bitxor(self, rhs: Self) -> Self { Self([$(self.0[$i] ^ rhs.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Not for $vec { type Output = Self; #[inline] fn not(self) -> Self { Self([$(! self.0[$i]),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Shl<u32> for $vec { type Output = Self; #[inline] fn shl(self, rhs: u32) -> Self { Self([$(self.0[$i] << rhs),+]) } }
        #[cfg(not(feature = "simd"))]
        impl Shr<u32> for $vec { type Output = Self; #[inline] fn shr(self, rhs: u32) -> Self { Self([$(self.0[$i] >> rhs),+]) } }

        #[cfg(feature = "simd")]
        impl BitAndAssign for $vec { #[inline] fn bitand_assign(&mut self, rhs: Self) { self.0 &= rhs.0; } }
        #[cfg(feature = "simd")]
        impl BitOrAssign for $vec { #[inline] fn bitor_assign(&mut self, rhs: Self) { self.0 |= rhs.0; } }
        #[cfg(feature = "simd")]
        impl BitXorAssign for $vec { #[inline] fn bitxor_assign(&mut self, rhs: Self) { self.0 ^= rhs.0; } }
        #[cfg(feature = "simd")]
        impl ShlAssign<u32> for $vec { #[inline] fn shl_assign(&mut self, rhs: u32) { self.0 <<= u32x4::splat(rhs); } }
        #[cfg(feature = "simd")]
        impl ShrAssign<u32> for $vec { #[inline] fn shr_assign(&mut self, rhs: u32) { self.0 >>= u32x4::splat(rhs); } }
        #[cfg(not(feature = "simd"))]
        impl BitAndAssign for $vec { #[inline] fn bitand_assign(&mut self, rhs: Self) { $(self.0[$i] &= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl BitOrAssign for $vec { #[inline] fn bitor_assign(&mut self, rhs: Self) { $(self.0[$i] |= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl BitXorAssign for $vec { #[inline] fn bitxor_assign(&mut self, rhs: Self) { $(self.0[$i] ^= rhs.0[$i];)+ } }
        #[cfg(not(feature = "simd"))]
        impl ShlAssign<u32> for $vec { #[inline] fn shl_assign(&mut self, rhs: u32) { $(self.0[$i] <<= rhs;)+ } }
        #[cfg(not(feature = "simd"))]
        impl ShrAssign<u32> for $vec { #[inline] fn shr_assign(&mut self, rhs: u32) { $(self.0[$i] >>= rhs;)+ } }
    };
}

// ============================================================================
// Float Vector Definition
// ============================================================================

macro_rules! define_vecf {
    ($vec:ident, $vecu:ident, $veci:ident, $n:literal, [$($i:tt),+], [$($comp:ident),+], $arr_simd:expr) => {
        #[derive(Clone, Copy, Debug)]
        #[cfg(feature = "simd")]
        pub struct $vec(f32x4);
        #[derive(Clone, Copy, Debug, PartialEq)]
        #[cfg(not(feature = "simd"))]
        pub struct $vec([f32; $n]);

        #[cfg(feature = "simd")]
        impl PartialEq for $vec {
            #[inline] fn eq(&self, rhs: &Self) -> bool { true $(&& self.0[$i] == rhs.0[$i])+ }
        }

        impl_arith_ops!($vec, f32, f32x4, [$($i),+]);
        impl_neg!($vec, [$($i),+]);

        #[cfg(feature = "simd")]
        impl $vec {
            pub const ZERO: $vec = $vec::splat(0.0);
            pub const ONE: $vec = $vec::splat(1.0);
            #[inline] pub const fn new($($comp: f32),+) -> Self { Self(f32x4::from_array($arr_simd)) }
            #[inline] pub const fn splat(v: f32) -> Self { Self(f32x4::splat(v)) }
            $(#[inline] pub fn $comp(&self) -> f32 { self.0[${index()}] })+
            #[inline] pub fn dot(self, rhs: Self) -> f32 { 0.0 $(+ self.0[$i] * rhs.0[$i])+ }
            #[inline] pub fn len2(self) -> f32 { self.dot(self) }
            #[inline] pub fn len(self) -> f32 { self.len2().sqrt() }
            #[inline] pub fn dist2(self, rhs: Self) -> f32 { (rhs - self).len2() }
            #[inline] pub fn dist(self, rhs: Self) -> f32 { (rhs - self).len() }
            #[inline] pub fn norm(self) -> Self { let l = self.len(); if l > 0.0 { self / l } else { self } }
            #[inline] pub fn sign(self) -> Self { Self(self.0.signum()) }
            #[inline] pub fn abs(self) -> Self { Self(self.0.abs()) }
            #[inline] pub fn floor(self) -> Self { Self(self.0.floor()) }
            #[inline] pub fn round(self) -> Self { Self(self.0.round()) }
            #[inline] pub fn ceil(self) -> Self { Self(self.0.ceil()) }
            #[inline] pub fn fract(self) -> Self { Self(self.0.fract()) }
            #[inline] pub fn exp(self) -> Self { Self(self.0.exp()) }
            #[inline] pub fn pow(self, p: Self) -> Self { let mut res = self.0; $(res[$i] = self.0[$i].powf(p.0[$i]);)+ Self(res) }
            #[inline] pub fn sqrt(self) -> Self { Self(self.0.sqrt()) }
            #[inline] pub fn cbrt(self) -> Self { let mut res = self.0; $(res[$i] = self.0[$i].cbrt();)+ Self(res) }
            #[inline] pub fn sin(self) -> Self { Self(self.0.sin()) }
            #[inline] pub fn cos(self) -> Self { Self(self.0.cos()) }
            #[inline] pub fn min(self, rhs: Self) -> Self { Self(self.0.simd_min(rhs.0)) }
            #[inline] pub fn max(self, rhs: Self) -> Self { Self(self.0.simd_max(rhs.0)) }
            #[inline] pub fn min_elem(self) -> f32 { let mut m = self.0[0]; $(m = m.min(self.0[$i]);)+ m }
            #[inline] pub fn max_elem(self) -> f32 { let mut m = self.0[0]; $(m = m.max(self.0[$i]);)+ m }
            #[inline] pub fn clamp(self, min: Self, max: Self) -> Self { Self(self.0.simd_clamp(min.0, max.0)) }
            #[inline] pub fn clamp_scalar(self, min: f32, max: f32) -> Self { self.clamp(Self::splat(min), Self::splat(max)) }
            #[inline] pub fn rem_euclid(self, div: Self) -> Self {
                let r = self.0 % div.0;
                Self(r.simd_lt(f32x4::splat(0.0)).select(r + div.0.abs(), r))
            }
            #[inline] pub fn angle_between(self, rhs: Self) -> f32 { (self.dot(rhs) / (self.len() * rhs.len())).acos() }
            #[inline] pub fn to_bits(self) -> $vecu { $vecu(self.0.to_bits()) }
            #[inline] pub fn to_int(self) -> $veci { $veci(self.0.cast::<i32>()) }
            #[inline] pub fn to_uint(self) -> $vecu { $vecu(self.0.cast::<u32>()) }
        }
        #[cfg(not(feature = "simd"))]
        impl $vec {
            pub const ZERO: $vec = $vec::splat(0.0);
            pub const ONE: $vec = $vec::splat(1.0);
            #[inline] pub const fn new($($comp: f32),+) -> Self { Self([$($comp),+]) }
            #[inline] pub const fn splat(v: f32) -> Self { Self([$({ let _ = stringify!($comp); v }),+]) }
            $(#[inline] pub fn $comp(&self) -> f32 { self.0[${index()}] })+
            #[inline] pub fn dot(self, rhs: Self) -> f32 { 0.0 $(+ self.0[$i] * rhs.0[$i])+ }
            #[inline] pub fn len2(self) -> f32 { self.dot(self) }
            #[inline] pub fn len(self) -> f32 { self.len2().sqrt() }
            #[inline] pub fn dist2(self, rhs: Self) -> f32 { (rhs - self).len2() }
            #[inline] pub fn dist(self, rhs: Self) -> f32 { (rhs - self).len() }
            #[inline] pub fn norm(self) -> Self { let l = self.len(); if l > 0.0 { self / l } else { self } }
            #[inline] pub fn sign(self) -> Self { Self([$(self.0[$i].signum()),+]) }
            #[inline] pub fn abs(self) -> Self { Self([$(self.0[$i].abs()),+]) }
            #[inline] pub fn floor(self) -> Self { Self([$(self.0[$i].floor()),+]) }
            #[inline] pub fn round(self) -> Self { Self([$(self.0[$i].round()),+]) }
            #[inline] pub fn ceil(self) -> Self { Self([$(self.0[$i].ceil()),+]) }
            #[inline] pub fn fract(self) -> Self { Self([$(self.0[$i].fract()),+]) }
            #[inline] pub fn exp(self) -> Self { Self([$(self.0[$i].exp()),+]) }
            #[inline] pub fn pow(self, p: Self) -> Self { Self([$(self.0[$i].powf(p.0[$i])),+]) }
            #[inline] pub fn sqrt(self) -> Self { Self([$(self.0[$i].sqrt()),+]) }
            #[inline] pub fn cbrt(self) -> Self { Self([$(self.0[$i].cbrt()),+]) }
            #[inline] pub fn sin(self) -> Self { Self([$(self.0[$i].sin()),+]) }
            #[inline] pub fn cos(self) -> Self { Self([$(self.0[$i].cos()),+]) }
            #[inline] pub fn min(self, rhs: Self) -> Self { Self([$(self.0[$i].min(rhs.0[$i])),+]) }
            #[inline] pub fn max(self, rhs: Self) -> Self { Self([$(self.0[$i].max(rhs.0[$i])),+]) }
            #[inline] pub fn min_elem(self) -> f32 { let mut m = self.0[0]; $(m = m.min(self.0[$i]);)+ m }
            #[inline] pub fn max_elem(self) -> f32 { let mut m = self.0[0]; $(m = m.max(self.0[$i]);)+ m }
            #[inline] pub fn clamp(self, min: Self, max: Self) -> Self { Self([$(self.0[$i].clamp(min.0[$i], max.0[$i])),+]) }
            #[inline] pub fn clamp_scalar(self, min: f32, max: f32) -> Self { Self([$(self.0[$i].clamp(min, max)),+]) }
            #[inline] pub fn rem_euclid(self, div: Self) -> Self { Self([$(self.0[$i].rem_euclid(div.0[$i])),+]) }
            #[inline] pub fn angle_between(self, rhs: Self) -> f32 { (self.dot(rhs) / (self.len() * rhs.len())).acos() }
            #[inline] pub fn to_bits(self) -> $vecu { $vecu([$(self.0[$i].to_bits()),+]) }
            #[inline] pub fn to_int(self) -> $veci { $veci([$(self.0[$i] as i32),+]) }
            #[inline] pub fn to_uint(self) -> $vecu { $vecu([$(self.0[$i] as u32),+]) }
        }
    };
}

// ============================================================================
// Signed Integer Vector Definition
// ============================================================================

macro_rules! define_veci {
    ($vec:ident, $vecf:ident, $vecu:ident, $n:literal, [$($i:tt),+], [$($comp:ident),+], $arr_simd:expr) => {
        #[derive(Clone, Copy, Debug)]
        #[cfg(feature = "simd")]
        pub struct $vec(i32x4);
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[cfg(not(feature = "simd"))]
        pub struct $vec([i32; $n]);

        #[cfg(feature = "simd")]
        impl PartialEq for $vec {
            #[inline] fn eq(&self, rhs: &Self) -> bool { true $(&& self.0[$i] == rhs.0[$i])+ }
        }
        #[cfg(feature = "simd")]
        impl Eq for $vec {}

        impl_arith_ops!($vec, i32, i32x4, [$($i),+]);
        impl_neg!($vec, [$($i),+]);
        impl_bit_ops_i32!($vec, [$($i),+]);

        #[cfg(feature = "simd")]
        impl $vec {
            pub const ZERO: $vec = $vec::splat(0);
            pub const ONE: $vec = $vec::splat(1);
            #[inline] pub const fn new($($comp: i32),+) -> Self { Self(i32x4::from_array($arr_simd)) }
            #[inline] pub const fn splat(v: i32) -> Self { Self(i32x4::splat(v)) }
            $(#[inline] pub fn $comp(&self) -> i32 { self.0[${index()}] })+
            #[inline] pub fn abs(self) -> Self { Self(self.0.abs()) }
            #[inline] pub fn signum(self) -> Self { Self(self.0.signum()) }
            #[inline] pub fn min(self, rhs: Self) -> Self { Self(self.0.simd_min(rhs.0)) }
            #[inline] pub fn max(self, rhs: Self) -> Self { Self(self.0.simd_max(rhs.0)) }
            #[inline] pub fn min_elem(self) -> i32 { let mut m = self.0[0]; $(m = m.min(self.0[$i]);)+ m }
            #[inline] pub fn max_elem(self) -> i32 { let mut m = self.0[0]; $(m = m.max(self.0[$i]);)+ m }
            #[inline] pub fn clamp(self, min: Self, max: Self) -> Self { Self(self.0.simd_clamp(min.0, max.0)) }
            #[inline] pub fn to_float(self) -> $vecf { $vecf(self.0.cast::<f32>()) }
            #[inline] pub fn to_uint(self) -> $vecu { $vecu(self.0.cast::<u32>()) }
            #[inline] pub fn to_bits(self) -> $vecu { $vecu(self.0.cast::<u32>()) }
        }
        #[cfg(not(feature = "simd"))]
        impl $vec {
            pub const ZERO: $vec = $vec::splat(0);
            pub const ONE: $vec = $vec::splat(1);
            #[inline] pub const fn new($($comp: i32),+) -> Self { Self([$($comp),+]) }
            #[inline] pub const fn splat(v: i32) -> Self { Self([$({ let _ = stringify!($comp); v }),+]) }
            $(#[inline] pub fn $comp(&self) -> i32 { self.0[${index()}] })+
            #[inline] pub fn abs(self) -> Self { Self([$(self.0[$i].abs()),+]) }
            #[inline] pub fn signum(self) -> Self { Self([$(self.0[$i].signum()),+]) }
            #[inline] pub fn min(self, rhs: Self) -> Self { Self([$(self.0[$i].min(rhs.0[$i])),+]) }
            #[inline] pub fn max(self, rhs: Self) -> Self { Self([$(self.0[$i].max(rhs.0[$i])),+]) }
            #[inline] pub fn min_elem(self) -> i32 { let mut m = self.0[0]; $(m = m.min(self.0[$i]);)+ m }
            #[inline] pub fn max_elem(self) -> i32 { let mut m = self.0[0]; $(m = m.max(self.0[$i]);)+ m }
            #[inline] pub fn clamp(self, min: Self, max: Self) -> Self { Self([$(self.0[$i].clamp(min.0[$i], max.0[$i])),+]) }
            #[inline] pub fn to_float(self) -> $vecf { $vecf([$(self.0[$i] as f32),+]) }
            #[inline] pub fn to_uint(self) -> $vecu { $vecu([$(self.0[$i] as u32),+]) }
            #[inline] pub fn to_bits(self) -> $vecu { $vecu([$(self.0[$i] as u32),+]) }
        }
    };
}

// ============================================================================
// Unsigned Integer Vector Definition
// ============================================================================

macro_rules! define_vecu {
    ($vec:ident, $vecf:ident, $veci:ident, $n:literal, [$($i:tt),+], [$($comp:ident),+], $arr_simd:expr) => {
        #[derive(Clone, Copy, Debug)]
        #[cfg(feature = "simd")]
        pub struct $vec(u32x4);
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[cfg(not(feature = "simd"))]
        pub struct $vec([u32; $n]);

        #[cfg(feature = "simd")]
        impl PartialEq for $vec {
            #[inline] fn eq(&self, rhs: &Self) -> bool { true $(&& self.0[$i] == rhs.0[$i])+ }
        }
        #[cfg(feature = "simd")]
        impl Eq for $vec {}

        impl_arith_ops!($vec, u32, u32x4, [$($i),+]);
        impl_bit_ops_u32!($vec, [$($i),+]);

        #[cfg(feature = "simd")]
        impl $vec {
            pub const ZERO: $vec = $vec::splat(0);
            pub const ONE: $vec = $vec::splat(1);
            #[inline] pub const fn new($($comp: u32),+) -> Self { Self(u32x4::from_array($arr_simd)) }
            #[inline] pub const fn splat(v: u32) -> Self { Self(u32x4::splat(v)) }
            $(#[inline] pub fn $comp(&self) -> u32 { self.0[${index()}] })+
            #[inline] pub fn min(self, rhs: Self) -> Self { Self(self.0.simd_min(rhs.0)) }
            #[inline] pub fn max(self, rhs: Self) -> Self { Self(self.0.simd_max(rhs.0)) }
            #[inline] pub fn min_elem(self) -> u32 { let mut m = self.0[0]; $(m = m.min(self.0[$i]);)+ m }
            #[inline] pub fn max_elem(self) -> u32 { let mut m = self.0[0]; $(m = m.max(self.0[$i]);)+ m }
            #[inline] pub fn clamp(self, min: Self, max: Self) -> Self { Self(self.0.simd_clamp(min.0, max.0)) }
            #[inline] pub fn to_float(self) -> $vecf { $vecf(self.0.cast::<f32>()) }
            #[inline] pub fn to_int(self) -> $veci { $veci(self.0.cast::<i32>()) }
        }
        #[cfg(not(feature = "simd"))]
        impl $vec {
            pub const ZERO: $vec = $vec::splat(0);
            pub const ONE: $vec = $vec::splat(1);
            #[inline] pub const fn new($($comp: u32),+) -> Self { Self([$($comp),+]) }
            #[inline] pub const fn splat(v: u32) -> Self { Self([$({ let _ = stringify!($comp); v }),+]) }
            $(#[inline] pub fn $comp(&self) -> u32 { self.0[${index()}] })+
            #[inline] pub fn min(self, rhs: Self) -> Self { Self([$(self.0[$i].min(rhs.0[$i])),+]) }
            #[inline] pub fn max(self, rhs: Self) -> Self { Self([$(self.0[$i].max(rhs.0[$i])),+]) }
            #[inline] pub fn min_elem(self) -> u32 { let mut m = self.0[0]; $(m = m.min(self.0[$i]);)+ m }
            #[inline] pub fn max_elem(self) -> u32 { let mut m = self.0[0]; $(m = m.max(self.0[$i]);)+ m }
            #[inline] pub fn clamp(self, min: Self, max: Self) -> Self { Self([$(self.0[$i].clamp(min.0[$i], max.0[$i])),+]) }
            #[inline] pub fn to_float(self) -> $vecf { $vecf([$(self.0[$i] as f32),+]) }
            #[inline] pub fn to_int(self) -> $veci { $veci([$(self.0[$i] as i32),+]) }
        }

        #[cfg(feature = "simd")]
        impl From<$vecf> for $vec {
            #[inline] fn from(v: $vecf) -> Self { Self(v.0.simd_max(f32x4::splat(0.0)).cast::<u32>()) }
        }
        #[cfg(not(feature = "simd"))]
        impl From<$vecf> for $vec {
            #[inline] fn from(v: $vecf) -> Self { Self([$(v.0[$i].max(0.0) as u32),+]) }
        }
    };
}

// ============================================================================
// Instantiate All Vector Types
// ============================================================================

define_vecf!(Vec2, Vec2u, Vec2i, 2, [0, 1], [x, y], [x, y, 0.0, 0.0]);
define_vecf!(Vec3, Vec3u, Vec3i, 3, [0, 1, 2], [x, y, z], [x, y, z, 0.0]);
define_vecf!(
    Vec4,
    Vec4u,
    Vec4i,
    4,
    [0, 1, 2, 3],
    [x, y, z, w],
    [x, y, z, w]
);

define_veci!(Vec2i, Vec2, Vec2u, 2, [0, 1], [x, y], [x, y, 0, 0]);
define_veci!(Vec3i, Vec3, Vec3u, 3, [0, 1, 2], [x, y, z], [x, y, z, 0]);
define_veci!(
    Vec4i,
    Vec4,
    Vec4u,
    4,
    [0, 1, 2, 3],
    [x, y, z, w],
    [x, y, z, w]
);

define_vecu!(Vec2u, Vec2, Vec2i, 2, [0, 1], [x, y], [x, y, 0, 0]);
define_vecu!(Vec3u, Vec3, Vec3i, 3, [0, 1, 2], [x, y, z], [x, y, z, 0]);
define_vecu!(
    Vec4u,
    Vec4,
    Vec4i,
    4,
    [0, 1, 2, 3],
    [x, y, z, w],
    [x, y, z, w]
);

// ============================================================================
// Vec2-specific
// ============================================================================

impl Vec2 {
    pub const X: Vec2 = Vec2::new(1.0, 0.0);
    pub const Y: Vec2 = Vec2::new(0.0, 1.0);
}

impl Vec2i {
    pub const X: Vec2i = Vec2i::new(1, 0);
    pub const Y: Vec2i = Vec2i::new(0, 1);
}

impl Vec2u {
    pub const X: Vec2u = Vec2u::new(1, 0);
    pub const Y: Vec2u = Vec2u::new(0, 1);
}

// ============================================================================
// Vec3-specific
// ============================================================================

impl Vec3 {
    pub const X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
    pub const Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
    pub const Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);

    #[cfg(feature = "simd")]
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let a_yzx = simd_swizzle!(a, [1, 2, 0, 3]);
        let b_zxy = simd_swizzle!(b, [2, 0, 1, 3]);
        let a_zxy = simd_swizzle!(a, [2, 0, 1, 3]);
        let b_yzx = simd_swizzle!(b, [1, 2, 0, 3]);
        Self((a_yzx * b_zxy) - (a_zxy * b_yzx))
    }
    #[cfg(not(feature = "simd"))]
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self([
            self.0[1] * rhs.0[2] - self.0[2] * rhs.0[1],
            self.0[2] * rhs.0[0] - self.0[0] * rhs.0[2],
            self.0[0] * rhs.0[1] - self.0[1] * rhs.0[0],
        ])
    }
}

impl Vec3i {
    pub const X: Vec3i = Vec3i::new(1, 0, 0);
    pub const Y: Vec3i = Vec3i::new(0, 1, 0);
    pub const Z: Vec3i = Vec3i::new(0, 0, 1);

    #[cfg(feature = "simd")]
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let a_yzx = simd_swizzle!(a, [1, 2, 0, 3]);
        let b_zxy = simd_swizzle!(b, [2, 0, 1, 3]);
        let a_zxy = simd_swizzle!(a, [2, 0, 1, 3]);
        let b_yzx = simd_swizzle!(b, [1, 2, 0, 3]);
        Self((a_yzx * b_zxy) - (a_zxy * b_yzx))
    }
    #[cfg(not(feature = "simd"))]
    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self([
            self.0[1] * rhs.0[2] - self.0[2] * rhs.0[1],
            self.0[2] * rhs.0[0] - self.0[0] * rhs.0[2],
            self.0[0] * rhs.0[1] - self.0[1] * rhs.0[0],
        ])
    }
}

impl Vec3u {
    pub const X: Vec3u = Vec3u::new(1, 0, 0);
    pub const Y: Vec3u = Vec3u::new(0, 1, 0);
    pub const Z: Vec3u = Vec3u::new(0, 0, 1);
}

// ============================================================================
// Vec4-specific
// ============================================================================

impl Vec4 {
    pub const X: Vec4 = Vec4::new(1.0, 0.0, 0.0, 0.0);
    pub const Y: Vec4 = Vec4::new(0.0, 1.0, 0.0, 0.0);
    pub const Z: Vec4 = Vec4::new(0.0, 0.0, 1.0, 0.0);
    pub const W: Vec4 = Vec4::new(0.0, 0.0, 0.0, 1.0);
}

impl Vec4i {
    pub const X: Vec4i = Vec4i::new(1, 0, 0, 0);
    pub const Y: Vec4i = Vec4i::new(0, 1, 0, 0);
    pub const Z: Vec4i = Vec4i::new(0, 0, 1, 0);
    pub const W: Vec4i = Vec4i::new(0, 0, 0, 1);
}

impl Vec4u {
    pub const X: Vec4u = Vec4u::new(1, 0, 0, 0);
    pub const Y: Vec4u = Vec4u::new(0, 1, 0, 0);
    pub const Z: Vec4u = Vec4u::new(0, 0, 1, 0);
    pub const W: Vec4u = Vec4u::new(0, 0, 0, 1);
}
