//! Optional sensor-image stress in the simulator, before ordinary RGB delivery.
//! No target, geometry, motion, hit, serial or device-time information is used.
use bevy::prelude::Reflect;
use serde::{Deserialize, Deserializer, Serialize};
use std::sync::OnceLock;
use std::time::Instant;

pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize, Reflect)]
#[serde(default, deny_unknown_fields)]
pub struct CameraNoiseConfig {
    pub enabled: bool,
    pub seed: u64,
    pub read_std_dn: f32,
    pub shot_variance_per_dn: f32,
    pub gain_log_std: f32,
    pub blur_sigma_px: f32,
    pub impulse_probability: f32,
}

impl Default for CameraNoiseConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            seed: 20261125,
            read_std_dn: 1.5,
            shot_variance_per_dn: 0.01,
            gain_log_std: 0.01,
            blur_sigma_px: 0.4,
            impulse_probability: 1e-6,
        }
    }
}

impl CameraNoiseConfig {
    pub fn validate(&self) -> Result<(), String> {
        for (name, value, max) in [
            ("read_std_dn", self.read_std_dn, 64.),
            ("shot_variance_per_dn", self.shot_variance_per_dn, 4.),
            ("gain_log_std", self.gain_log_std, 0.25),
            ("blur_sigma_px", self.blur_sigma_px, 0.8),
            ("impulse_probability", self.impulse_probability, 1.),
        ] {
            if !value.is_finite() || value < 0. || value > max {
                return Err(format!("capture.noise.{name} must be finite in [0,{max}]"));
            }
        }
        Ok(())
    }
}

pub fn deserialize_config<'de, D: Deserializer<'de>>(d: D) -> Result<CameraNoiseConfig, D::Error> {
    let c = CameraNoiseConfig::deserialize(d)
        .map_err(|e| serde::de::Error::custom(format!("capture.noise: {e}")))?;
    c.validate().map_err(serde::de::Error::custom)?;
    Ok(c)
}

// Private RNG: never consumes the random stream used for rune motion/selection.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
struct NoiseRng(u64);
impl NoiseRng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / 9007199254740992.
    }
    fn normal(&mut self) -> f32 {
        normal_table()[(self.next() >> 52) as usize]
    }
}

fn normal_table() -> &'static [f32; 4096] {
    static TABLE: OnceLock<[f32; 4096]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0.; 4096];
        let mut rng = NoiseRng(mix(0x5c4d28a731e9));
        for pair in table.chunks_exact_mut(2) {
            let radius = (-2. * rng.uniform().ln()).sqrt();
            let angle = std::f64::consts::TAU * rng.uniform();
            pair[0] = (radius * angle.cos()) as f32;
            pair[1] = (radius * angle.sin()) as f32;
        }
        let mean = table.iter().map(|x| *x as f64).sum::<f64>() / 4096.;
        let sd = (table
            .iter()
            .map(|x| (*x as f64 - mean).powi(2))
            .sum::<f64>()
            / 4096.)
            .sqrt();
        for x in &mut table {
            *x = ((*x as f64 - mean) / sd) as f32;
        }
        table
    })
}

#[derive(Debug, Default, Clone, Copy)]
pub struct NoiseStats {
    pub applied: bool,
    pub gain: f32,
    pub impulse_pixels: usize,
    pub elapsed_us: u64,
    pub sampled_radiometric_rms_dn: Option<f32>,
}
// Rust float->u8 conversion saturates. Avoid a scalar roundf call per channel.
fn byte(v: f32) -> u8 {
    (v + 0.5) as u8
}

fn blend(dst: &mut [u8], centre: &[u8], before: &[u8], after: &[u8], side: u32) {
    let middle = 65536 - 2 * side;
    for (((out, c), a), b) in dst.iter_mut().zip(centre).zip(before).zip(after) {
        *out =
            ((middle * u32::from(*c) + side * (u32::from(*a) + u32::from(*b)) + 32768) >> 16) as u8;
    }
}

/// Mutates only the already packed RGB buffer. Scratch is bounded and reusable.
/// The caller owns image identity/time/pose; this function cannot change them.
pub fn apply_rgb_noise(
    c: &CameraNoiseConfig,
    sequence: u64,
    width: u32,
    height: u32,
    rgb: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<NoiseStats, String> {
    if !c.enabled {
        return Ok(NoiseStats::default());
    }
    c.validate()?;
    let size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3));
    if width == 0 || height == 0 || size != Some(rgb.len()) || rgb.len() > MAX_IMAGE_BYTES {
        return Err("capture.noise: invalid or oversized RGB image".into());
    }
    let start = Instant::now();
    let mut rng = NoiseRng(mix(c.seed ^ mix(sequence)).max(1));
    let gain = if c.gain_log_std > 0. {
        (c.gain_log_std * rng.normal().clamp(-3., 3.) - 0.5 * c.gain_log_std.powi(2)).exp()
    } else {
        1.
    };
    if c.blur_sigma_px > 0. {
        // Separable, normalized three-tap Gaussian. This is spatial PSF stress,
        // not exposure integration, camera motion, calibration or geometry.
        scratch.resize(rgb.len(), 0);
        let side = (-0.5 / c.blur_sigma_px.powi(2)).exp();
        let side = (side / (1. + 2. * side) * 65536.).round() as u32;
        let w = width as usize;
        let h = height as usize;
        let stride = w * 3;
        for (row, out) in rgb
            .chunks_exact(stride)
            .zip(scratch.chunks_exact_mut(stride))
        {
            if w == 1 {
                out.copy_from_slice(row);
                continue;
            }
            blend(&mut out[..3], &row[..3], &row[..3], &row[3..6], side);
            blend(
                &mut out[3..stride - 3],
                &row[3..stride - 3],
                &row[..stride - 6],
                &row[6..],
                side,
            );
            blend(
                &mut out[stride - 3..],
                &row[stride - 3..],
                &row[stride - 6..stride - 3],
                &row[stride - 3..],
                side,
            );
        }
        for y in 0..h {
            let row = y * stride;
            let prev = y.saturating_sub(1) * stride;
            let next = (y + 1).min(h - 1) * stride;
            blend(
                &mut rgb[row..row + stride],
                &scratch[row..row + stride],
                &scratch[prev..prev + stride],
                &scratch[next..next + stride],
                side,
            );
        }
    }
    let mut sigma = [0.; 256];
    for (i, x) in sigma.iter_mut().enumerate() {
        *x = (c.read_std_dn.powi(2) + c.shot_variance_per_dn * i as f32).sqrt();
    }
    let random_noise = c.read_std_dn > 0. || c.shot_variance_per_dn > 0.;
    let normals = if random_noise {
        Some(normal_table())
    } else {
        None
    };
    let impulse_threshold = (c.impulse_probability as f64 * 4294967296.).ceil() as u64;
    let mut impulses = 0;
    let measure = sequence % 128 == 0;
    let mut squared_error = 0_u64;
    for pixel in rgb.chunks_exact_mut(3) {
        let before = if measure {
            [pixel[0], pixel[1], pixel[2]]
        } else {
            [0; 3]
        };
        for v in pixel.iter_mut() {
            let noise = normals.map_or(0., |table| {
                sigma[*v as usize] * table[(rng.next() >> 52) as usize]
            });
            *v = byte(gain * *v as f32 + noise);
        }
        if impulse_threshold > 0 && (rng.next() >> 32) < impulse_threshold {
            if rng.next() & 1 == 1 {
                pixel[(rng.next() % 3) as usize] = 255;
            } else {
                pixel.fill(0);
            }
            impulses += 1;
        }
        if measure {
            for ch in 0..3 {
                let delta = i32::from(pixel[ch]) - i32::from(before[ch]);
                squared_error += (delta * delta) as u64;
            }
        }
    }
    Ok(NoiseStats {
        applied: true,
        gain,
        impulse_pixels: impulses,
        elapsed_us: start.elapsed().as_micros().min(u64::MAX as u128) as u64,
        sampled_radiometric_rms_dn: measure
            .then(|| (squared_error as f64 / rgb.len() as f64).sqrt() as f32),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bare() -> CameraNoiseConfig {
        CameraNoiseConfig {
            enabled: true,
            read_std_dn: 0.,
            shot_variance_per_dn: 0.,
            gain_log_std: 0.,
            blur_sigma_px: 0.,
            impulse_probability: 0.,
            ..Default::default()
        }
    }
    #[test]
    fn missing_noise_is_off_and_invalid_config_is_rejected() {
        let cfg: crate::config::CapturePipelineConfig = toml::from_str("").unwrap();
        assert!(!cfg.noise.enabled);
        for item in [
            "seed=-1",
            "read_std_dn=-1",
            "gain_log_std=nan",
            "blur_sigma_px=inf",
            "impulse_probability=1.01",
            "unknown=1",
        ] {
            let error =
                toml::from_str::<crate::config::CapturePipelineConfig>(&format!("[noise]\n{item}"))
                    .err()
                    .expect("bad test profile must not silently become defaults");
            assert!(error.to_string().contains("capture.noise"));
        }
    }
    #[test]
    fn off_zero_and_reordered_frames_preserve_identity_and_pixels() {
        let raw: Vec<u8> = (0..120 * 80 * 3).map(|n| (20 + n % 200) as u8).collect();
        let mut data = raw.clone();
        let mut scratch = Vec::new();
        assert!(
            !apply_rgb_noise(&Default::default(), 7, 120, 80, &mut data, &mut scratch)
                .unwrap()
                .applied
        );
        assert_eq!(data, raw);
        assert_eq!(scratch.capacity(), 0);
        apply_rgb_noise(&bare(), 7, 120, 80, &mut data, &mut scratch).unwrap();
        assert_eq!(data, raw);
        let c = CameraNoiseConfig {
            enabled: true,
            ..Default::default()
        };
        let mut first = raw.clone();
        let mut other = raw.clone();
        let mut again = raw.clone();
        apply_rgb_noise(&c, 7, 120, 80, &mut first, &mut scratch).unwrap();
        apply_rgb_noise(&c, 8, 120, 80, &mut other, &mut scratch).unwrap();
        apply_rgb_noise(&c, 7, 120, 80, &mut again, &mut scratch).unwrap();
        assert_eq!(first, again);
        assert_ne!(first, other);
        assert_ne!(first, raw);
        assert!(scratch.capacity() <= MAX_IMAGE_BYTES);
    }
    #[test]
    fn read_and_signal_noise_have_declared_variance() {
        let mut raw = [60, 120, 180].repeat(300 * 300);
        let mut scratch = Vec::new();
        let c = CameraNoiseConfig {
            read_std_dn: 3.,
            shot_variance_per_dn: 0.05,
            ..bare()
        };
        apply_rgb_noise(&c, 3, 300, 300, &mut raw, &mut scratch).unwrap();
        for ch in 0..3 {
            let errors: Vec<f64> = raw
                .chunks_exact(3)
                .map(|p| p[ch] as f64 - (60 + 60 * ch) as f64)
                .collect();
            let mean = errors.iter().sum::<f64>() / errors.len() as f64;
            let sd = (errors.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / errors.len() as f64)
                .sqrt();
            assert!(mean.abs() < 0.06);
            assert!((sd - (9. + 0.05 * (60 + 60 * ch) as f64).sqrt()).abs() < 0.08);
        }
    }
    #[test]
    fn malformed_images_do_not_publish_fake_pixels() {
        assert!(apply_rgb_noise(&bare(), 1, 0, 1, &mut [], &mut vec![]).is_err());
        assert!(apply_rgb_noise(&bare(), 1, 2, 2, &mut [1, 2, 3], &mut vec![]).is_err());
    }

    #[test]
    #[ignore = "manual Release fixed-input timing, not a hard realtime assertion"]
    fn full_frame_noise_cost() {
        for (name, config) in [
            ("off", CameraNoiseConfig::default()),
            (
                "mild",
                CameraNoiseConfig {
                    enabled: true,
                    ..Default::default()
                },
            ),
            (
                "stress",
                CameraNoiseConfig {
                    enabled: true,
                    read_std_dn: 4.,
                    shot_variance_per_dn: 0.05,
                    gain_log_std: 0.03,
                    blur_sigma_px: 0.7,
                    impulse_probability: 1e-5,
                    ..Default::default()
                },
            ),
        ] {
            let original = [40, 90, 160].repeat(1440 * 1080);
            let mut bytes = original.clone();
            let mut scratch = vec![];
            let mut us = vec![];
            for sequence in 0..45 {
                bytes.copy_from_slice(&original);
                let start = Instant::now();
                let stats =
                    apply_rgb_noise(&config, sequence, 1440, 1080, &mut bytes, &mut scratch)
                        .unwrap();
                let elapsed = start.elapsed().as_micros();
                if sequence >= 5 {
                    us.push(elapsed);
                }
                assert_eq!(stats.applied, config.enabled);
                if !config.enabled {
                    assert_eq!(bytes, original);
                }
            }
            us.sort_unstable();
            println!(
                "NOISE_BENCH profile={name} n={} p50_us={} p95_us={} p99_us={} max_us={} scratch_bytes={}",
                us.len(),
                us[us.len() / 2],
                us[(us.len() * 95).div_ceil(100) - 1],
                us[(us.len() * 99).div_ceil(100) - 1],
                us.last().unwrap(),
                scratch.capacity()
            );
        }
    }
}
