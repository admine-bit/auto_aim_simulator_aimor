//! Fixed elevated RMUC 2027 radar station sensor rig, 8-robot replay driver,
//! and zero-ROS POSIX shared-memory (`/dev/shm/imca_radar_sim_v1`) exporter.
//!
//! Strictly opt-in: active ONLY when `[radar_station] enabled = true` in `config.toml`
//! or `DAEDALUS_RADAR_ENABLE=1` in the environment. When disabled, this module is a
//! complete no-op and preserves 100% of existing auto-aim (`start_legacy_vision.sh`) behavior.

use bevy::camera::RenderTarget;
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::ecs::world::DeferredWorld;
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use bevy::render::{Extract, ExtractSchedule, RenderApp};
use memmap2::MmapMut;
use serde::Deserialize;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs::OpenOptions;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::capture::driver::{
    CaptureConfig, CaptureFrameId, CapturedFrame, CapturedFrameKind, GpuCaptureHandler,
    SnapshotAsync, SnapshotSync,
};
use crate::capture::{CaptureBundle, ImageHandle, setup_preview_window};
use crate::components::{CameraMode, FollowingType};
use crate::config::{RadarStationConfig, SimulationConfig};

pub const RADAR_COLOR_CAMERA_ORDER: isize = -120;
pub const RADAR_DEPTH_CAMERA_ORDER: isize = -121;

/// Bevy floor Y offset corresponding to `wz = 0.0` in the `imca_radar` 28x15m arena frame.
pub const BEVY_ARENA_FLOOR_Y: f32 = 0.0893;
/// Vehicle root height above ground floor (`0.2313m` collider bottom + ~`5mm` contact clearance).
pub const BEVY_VEHICLE_ROOT_ABOVE_FLOOR: f32 = 0.2363;

// =============================================================================
// Shared-Memory ABI (`/dev/shm/imca_radar_sim_v1`) — must match C++ side 1:1
// =============================================================================
pub const RADAR_SHM_MAGIC: u64 = 0x494D_4341_5244_5331; // "IMCARDS1"
pub const RADAR_MAX_WIDTH: usize = 1440;
pub const RADAR_MAX_HEIGHT: usize = 1080;
pub const RADAR_RGB_BYTES: usize = RADAR_MAX_WIDTH * RADAR_MAX_HEIGHT * 3; // 4,665,600
pub const RADAR_MAX_POINTS: usize = 40_000;
pub const RADAR_MAX_GT_ROBOTS: usize = 16;

pub const RADAR_HEADER_OFFSET: usize = 0;
pub const RADAR_GT_OFFSET: usize = 256;
pub const RADAR_RGB_OFFSET: usize = RADAR_GT_OFFSET + RADAR_MAX_GT_ROBOTS * 32; // 768
pub const RADAR_LIDAR_OFFSET: usize = RADAR_RGB_OFFSET + RADAR_RGB_BYTES; // 4,666,368
pub const RADAR_SHM_TOTAL_BYTES: usize = RADAR_LIDAR_OFFSET + RADAR_MAX_POINTS * 16; // 5,306,368

#[repr(C)]
pub struct RadarSimHeader {
    pub magic: u64,
    pub rgb_seq: AtomicU64,   // seqlock: odd = writing, even = committed
    pub lidar_seq: AtomicU64, // seqlock: odd = writing, even = committed
    pub gt_seq: AtomicU64,    // seqlock: odd = writing, even = committed
    pub rgb_timestamp_ns: u64,
    pub lidar_timestamp_ns: u64,
    pub gt_timestamp_ns: u64,
    pub rgb_width: u32,
    pub rgb_height: u32,
    pub lidar_point_count: u32,
    pub gt_robot_count: u32,
    pub sim_time_s: f32,
    pub _pad0: u32,
    pub cam_fx: f64,
    pub cam_fy: f64,
    pub cam_cx: f64,
    pub cam_cy: f64,
    pub radar_pose: [f32; 6], // [wx, wy, wz, roll, pitch_down, yaw] in imca_radar metres/rad
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RadarSimGtRobot {
    pub slot_id: i32, // 0..5 Blue(1,2,3,4,5,7), 6..11 Red(1,2,3,4,5,7)
    pub alive: u32,   // 1 = alive, 0 = dead
    pub wx: f32,
    pub wy: f32,
    pub wz: f32,
    pub vx: f32,
    pub vy: f32,
    pub yaw: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RadarSimPointXYZI {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
}

const _: () = {
    assert!(std::mem::size_of::<RadarSimHeader>() <= RADAR_GT_OFFSET);
    assert!(std::mem::size_of::<RadarSimGtRobot>() == 32);
    assert!(std::mem::size_of::<RadarSimPointXYZI>() == 16);
};

pub struct RadarShmWriter {
    mmap: MmapMut,
}

impl RadarShmWriter {
    pub fn create(path: &str, cfg: &RadarStationConfig) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        file.set_len(RADAR_SHM_TOTAL_BYTES as u64)?;
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };

        let fov_y = cfg.color_fov_y_deg.to_radians() as f64;
        let fy = (cfg.color_height as f64 * 0.5) / (fov_y * 0.5).tan();
        let fx = fy;
        let cx = cfg.color_width as f64 * 0.5 - 0.5;
        let cy = cfg.color_height as f64 * 0.5 - 0.5;

        let hdr = unsafe { &mut *(mmap.as_mut_ptr() as *mut RadarSimHeader) };
        hdr.rgb_seq.store(0, Ordering::Release);
        hdr.lidar_seq.store(0, Ordering::Release);
        hdr.gt_seq.store(0, Ordering::Release);
        hdr.rgb_width = cfg.color_width;
        hdr.rgb_height = cfg.color_height;
        hdr.lidar_point_count = 0;
        hdr.gt_robot_count = 0;
        hdr.sim_time_s = 0.0;
        hdr.cam_fx = fx;
        hdr.cam_fy = fy;
        hdr.cam_cx = cx;
        hdr.cam_cy = cy;
        hdr.radar_pose = [
            cfg.arena_position[0],
            cfg.arena_position[1],
            cfg.arena_position[2],
            0.0,
            cfg.pitch_down_deg.to_radians(),
            cfg.yaw_deg.to_radians(),
        ];
        std::sync::atomic::fence(Ordering::SeqCst);
        hdr.magic = RADAR_SHM_MAGIC;

        Ok(Self { mmap })
    }

    pub fn publish_rgb(&mut self, width: u32, height: u32, rgb_bytes: &[u8], timestamp_ns: u64) {
        let byte_len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(3);
        if byte_len == 0 || byte_len > RADAR_RGB_BYTES || rgb_bytes.len() < byte_len {
            return;
        }
        let ptr = self.mmap.as_mut_ptr();
        let hdr = unsafe { &mut *(ptr as *mut RadarSimHeader) };
        let prev = hdr.rgb_seq.load(Ordering::Relaxed);
        let writing = (prev & !1) + 1;
        hdr.rgb_seq.store(writing, Ordering::Release);

        hdr.rgb_width = width;
        hdr.rgb_height = height;
        hdr.rgb_timestamp_ns = timestamp_ns;
        unsafe {
            std::ptr::copy_nonoverlapping(
                rgb_bytes.as_ptr(),
                ptr.add(RADAR_RGB_OFFSET),
                byte_len,
            );
        }

        hdr.rgb_seq.store(writing + 1, Ordering::Release);
    }

    pub fn publish_lidar(&mut self, points: &[RadarSimPointXYZI], timestamp_ns: u64) {
        let count = points.len().min(RADAR_MAX_POINTS);
        let ptr = self.mmap.as_mut_ptr();
        let hdr = unsafe { &mut *(ptr as *mut RadarSimHeader) };
        let prev = hdr.lidar_seq.load(Ordering::Relaxed);
        let writing = (prev & !1) + 1;
        hdr.lidar_seq.store(writing, Ordering::Release);

        hdr.lidar_timestamp_ns = timestamp_ns;
        hdr.lidar_point_count = count as u32;
        if count > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    points.as_ptr() as *const u8,
                    ptr.add(RADAR_LIDAR_OFFSET),
                    count * std::mem::size_of::<RadarSimPointXYZI>(),
                );
            }
        }

        hdr.lidar_seq.store(writing + 1, Ordering::Release);
    }

    pub fn publish_gt(&mut self, robots: &[RadarSimGtRobot], sim_time_s: f32, timestamp_ns: u64) {
        let count = robots.len().min(RADAR_MAX_GT_ROBOTS);
        let ptr = self.mmap.as_mut_ptr();
        let hdr = unsafe { &mut *(ptr as *mut RadarSimHeader) };
        let prev = hdr.gt_seq.load(Ordering::Relaxed);
        let writing = (prev & !1) + 1;
        hdr.gt_seq.store(writing, Ordering::Release);

        hdr.gt_timestamp_ns = timestamp_ns;
        hdr.sim_time_s = sim_time_s;
        hdr.gt_robot_count = count as u32;
        if count > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    robots.as_ptr() as *const u8,
                    ptr.add(RADAR_GT_OFFSET),
                    count * std::mem::size_of::<RadarSimGtRobot>(),
                );
            }
        }

        hdr.gt_seq.store(writing + 1, Ordering::Release);
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Convert `imca_radar` unified arena pose `(wx, wy, wz, yaw_rad, pitch_down_rad)` into Bevy `Transform`.
pub fn arena_sensor_pose_to_bevy(
    arena_pos: [f32; 3],
    yaw_rad: f32,
    pitch_down_rad: f32,
) -> Transform {
    let [wx, wy, wz] = arena_pos;
    let translation = Vec3::new(wx - 14.0, wz + BEVY_ARENA_FLOOR_Y, 7.5 - wy);

    let (sy, cy) = yaw_rad.sin_cos();
    let (sp, cp) = pitch_down_rad.sin_cos();

    // Sensor axes in imca_radar world (+X east, +Y north, +Z up):
    let fwd_w = Vec3::new(cy * cp, sy * cp, -sp);
    let left_w = Vec3::new(-sy, cy, 0.0);
    let up_w = Vec3::new(cy * sp, sy * sp, cp);

    // Map imca_radar vector (vx, vy, vz) -> Bevy vector (vx, vz, -vy)
    let to_bevy = |v: Vec3| Vec3::new(v.x, v.z, -v.y);

    let cam_right_b = -to_bevy(left_w);
    let cam_up_b = to_bevy(up_w);
    let cam_back_b = -to_bevy(fwd_w); // Bevy Camera3d looks along -Z

    let rot = Quat::from_mat3(&Mat3::from_cols(cam_right_b, cam_up_b, cam_back_b)).normalize();
    Transform::from_translation(translation).with_rotation(rot)
}

#[derive(Component)]
pub struct RadarColorCamera;

#[derive(Component)]
pub struct RadarDepthCamera;

#[derive(Component, Clone, Debug)]
pub struct RadarReplayRobot {
    pub key: &'static str,
    pub slot_id: i32,
}

#[derive(Resource, Clone)]
pub struct RadarRuntimeShared {
    pub shm: Arc<Mutex<RadarShmWriter>>,
    pub cfg: RadarStationConfig,
    pub last_rgb_ns: Arc<AtomicU64>,
    pub last_lidar_ns: Arc<AtomicU64>,
}

// =============================================================================
// GPU Capture Handlers (Color RGB8 + Depth32F -> Livox Horizon local PointXYZI)
// =============================================================================
struct RadarColorSnapshot {
    shared: RadarRuntimeShared,
    timestamp_ns: u64,
}

impl SnapshotSync for RadarColorSnapshot {
    fn captured(
        self: Box<Self>,
        _world: &mut DeferredWorld,
        _config: &CaptureConfig,
    ) -> Box<dyn SnapshotAsync> {
        self
    }
}

impl SnapshotAsync for RadarColorSnapshot {
    fn captured(&mut self, frame: CapturedFrame<'_>) {
        if frame.kind != CapturedFrameKind::Rgb8 {
            return;
        }
        if let Ok(mut shm) = self.shared.shm.lock() {
            shm.publish_rgb(frame.width, frame.height, frame.data, self.timestamp_ns);
        }
    }
}

struct RadarColorCaptureHandler;

impl GpuCaptureHandler for RadarColorCaptureHandler {
    fn captured(
        &self,
        world: &World,
        _frame_id: Option<CaptureFrameId>,
    ) -> Option<Box<dyn SnapshotSync>> {
        let shared = world.get_resource::<RadarRuntimeShared>()?.clone();
        // Rate-limit RGB SHM export to ~30 Hz so CPU stays light while YOLO runs smoothly
        let ts = now_ns();
        let min_period_ns = 30_000_000_u64;
        let last = shared.last_rgb_ns.load(Ordering::Relaxed);
        if ts < last.saturating_add(min_period_ns) {
            return None;
        }
        if shared
            .last_rgb_ns
            .compare_exchange(last, ts, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return None;
        }
        Some(Box::new(RadarColorSnapshot {
            shared,
            timestamp_ns: ts,
        }))
    }
}

struct RadarDepthSnapshot {
    shared: RadarRuntimeShared,
    timestamp_ns: u64,
}

impl SnapshotSync for RadarDepthSnapshot {
    fn captured(
        self: Box<Self>,
        _world: &mut DeferredWorld,
        _config: &CaptureConfig,
    ) -> Box<dyn SnapshotAsync> {
        self
    }
}

impl SnapshotAsync for RadarDepthSnapshot {
    fn captured(&mut self, frame: CapturedFrame<'_>) {
        if frame.kind != CapturedFrameKind::Depth32F || frame.width == 0 || frame.height == 0 {
            return;
        }
        let cfg = &self.shared.cfg;
        let fov_y = cfg.lidar_fov_y_deg.to_radians();
        let fy = (frame.height as f32 * 0.5) / (fov_y * 0.5).tan();
        let fx = fy;
        let cx = frame.width as f32 * 0.5 - 0.5;
        let cy = frame.height as f32 * 0.5 - 0.5;
        let half_hfov_tan = (cfg.lidar_hfov_deg.to_radians() * 0.5).tan();

        let pixel_count = frame.data.len() / 4;
        let target_pts = (cfg.lidar_max_points as usize).clamp(1000, RADAR_MAX_POINTS);
        let step = ((pixel_count as f32 / target_pts as f32).ceil() as usize).max(1);

        let mut pts = Vec::with_capacity(target_pts);
        for idx in (0..pixel_count).step_by(step) {
            let off = idx * 4;
            let depth = f32::from_le_bytes([
                frame.data[off],
                frame.data[off + 1],
                frame.data[off + 2],
                frame.data[off + 3],
            ]);
            if !depth.is_finite() || depth <= f32::EPSILON {
                continue;
            }
            // Reverse-Z linearization: z_view is perpendicular distance along sensor +X_L
            let z_view = cfg.lidar_near / depth;
            if !z_view.is_finite() || z_view <= cfg.lidar_near || z_view > cfg.lidar_far {
                continue;
            }

            let u = (idx as u32 % frame.width) as f32 + 0.5;
            let v = (idx as u32 / frame.width) as f32 + 0.5;
            let norm_x = (u - cx) / fx;
            if norm_x.abs() > half_hfov_tan {
                continue; // Enforce Livox Horizon 81.7 deg horizontal FOV cone
            }
            let norm_y = (v - cy) / fy;

            let x_livox = z_view;
            let y_livox = -norm_x * z_view;
            let z_livox = -norm_y * z_view;

            pts.push(RadarSimPointXYZI {
                x: x_livox,
                y: y_livox,
                z: z_livox,
                intensity: 120.0,
            });
            if pts.len() >= target_pts {
                break;
            }
        }

        if let Ok(mut shm) = self.shared.shm.lock() {
            shm.publish_lidar(&pts, self.timestamp_ns);
        }
    }
}

struct RadarDepthCaptureHandler;

impl GpuCaptureHandler for RadarDepthCaptureHandler {
    fn captured(
        &self,
        world: &World,
        _frame_id: Option<CaptureFrameId>,
    ) -> Option<Box<dyn SnapshotSync>> {
        let shared = world.get_resource::<RadarRuntimeShared>()?.clone();
        let hz = shared.cfg.lidar_publish_hz.max(1.0);
        let period_ns = (1_000_000_000.0_f64 / hz as f64) as u64;
        let ts = now_ns();
        let last = shared.last_lidar_ns.load(Ordering::Relaxed);
        if ts < last.saturating_add(period_ns) {
            return None;
        }
        if shared
            .last_lidar_ns
            .compare_exchange(last, ts, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return None;
        }
        Some(Box::new(RadarDepthSnapshot {
            shared,
            timestamp_ns: ts,
        }))
    }
}

fn extract_radar_shared(
    mut commands: Commands,
    shared: Extract<Option<Res<RadarRuntimeShared>>>,
) {
    if let Some(shared) = shared.as_ref() {
        commands.insert_resource((*shared).clone());
    }
}

// =============================================================================
// 8-Robot Trajectory Replay Resource & Interpolation System
// =============================================================================
#[derive(Clone, Debug, Deserialize)]
struct ReplayRobotPose {
    wx: f32,
    wy: f32,
    wz: f32,
    yaw: f32,
    alive: bool,
    spin: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct ReplayFrame {
    t: f32,
    robots: HashMap<String, ReplayRobotPose>,
}

#[derive(Clone, Debug, Deserialize)]
struct ReplayDocument {
    duration_s: f32,
    frames: Vec<ReplayFrame>,
}

#[derive(Resource)]
struct RadarReplayTimeline {
    doc: ReplayDocument,
    cursor_s: f32,
    speed: f32,
}

fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let mut diff = (b - a) % (2.0 * PI);
    if diff > PI {
        diff -= 2.0 * PI;
    } else if diff < -PI {
        diff += 2.0 * PI;
    }
    a + diff * t
}

fn setup_radar_cameras(world: &mut World) {
    let cfg = world
        .resource::<SimulationConfig>()
        .radar_station
        .clone();
    let color_handle = world.resource::<ImageHandle>().0.clone();
    let sensor_tf = arena_sensor_pose_to_bevy(
        cfg.arena_position,
        cfg.yaw_deg.to_radians(),
        cfg.pitch_down_deg.to_radians(),
    );

    // Put MainCamera into Free mode at the radar pose so user controls don't fight the preview
    if let Some(mut mode) = world.get_resource_mut::<CameraMode>() {
        mode.0 = FollowingType::Free;
    }

    // Gentle angled radar-side fill light (radar-mode only, shadow-less): keeps the low-exposure
    // dark arena floor intact for car.onnx while softly illuminating vertical chassis & armor numbers.
    world.spawn((
        DirectionalLight {
            color: Color::srgb(0.96, 0.98, 1.0),
            illuminance: 260.0,
            shadow_maps_enabled: false,
            contact_shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-14.0, 14.0, 5.0).looking_at(Vec3::new(2.0, 0.0, -1.0), Vec3::Y),
    ));

    world.spawn((
        Camera3d::default(),
        Tonemapping::None,
        RenderTarget::Image(color_handle.into()),
        Camera {
            order: RADAR_COLOR_CAMERA_ORDER,
            ..default()
        },
        Projection::Perspective(PerspectiveProjection {
            fov: cfg.color_fov_y_deg.to_radians(),
            near: 0.2,
            far: 200.0,
            ..default()
        }),
        Msaa::Off,
        sensor_tf,
        RadarColorCamera,
    ));

    world.spawn((
        Camera3d::default(),
        Camera {
            order: RADAR_DEPTH_CAMERA_ORDER,
            ..default()
        },
        Projection::Perspective(PerspectiveProjection {
            fov: cfg.lidar_fov_y_deg.to_radians(),
            near: cfg.lidar_near,
            far: cfg.lidar_far,
            ..default()
        }),
        RenderTarget::None {
            size: UVec2::new(cfg.lidar_width, cfg.lidar_height),
        },
        Msaa::Off,
        DepthPrepass,
        sensor_tf,
        RadarDepthCamera,
    ));

    info!(
        "RadarStation rig initialized at arena=({:.2}, {:.2}, {:.2})m, pitch_down={:.1}deg, yaw={:.1}deg",
        cfg.arena_position[0],
        cfg.arena_position[1],
        cfg.arena_position[2],
        cfg.pitch_down_deg,
        cfg.yaw_deg,
    );
}

fn drive_radar_replay_and_publish_gt(
    time: Res<Time>,
    shared: Option<Res<RadarRuntimeShared>>,
    mut timeline: Option<ResMut<RadarReplayTimeline>>,
    mut robots: Query<(&RadarReplayRobot, &mut Transform, &mut Visibility)>,
) {
    let Some(shared) = shared else {
        return;
    };
    let Some(ref mut tl) = timeline else {
        return;
    };
    if tl.doc.frames.is_empty() {
        return;
    }

    let dur = tl.doc.duration_s.max(1.0);
    tl.cursor_s = (tl.cursor_s + time.delta_secs() * tl.speed) % dur;
    let cur_t = tl.cursor_s;

    // Binary search surrounding keyframes
    let frames = &tl.doc.frames;
    let idx1 = frames.partition_point(|f| f.t <= cur_t);
    let (f0, f1, alpha) = if idx1 == 0 {
        (&frames[0], &frames[0], 0.0_f32)
    } else if idx1 >= frames.len() {
        let last = &frames[frames.len() - 1];
        (last, last, 0.0_f32)
    } else {
        let a = &frames[idx1 - 1];
        let b = &frames[idx1];
        let span = (b.t - a.t).max(1e-4);
        (a, b, ((cur_t - a.t) / span).clamp(0.0, 1.0))
    };

    let dt_span = (f1.t - f0.t).max(0.04);
    let mut gt_list = Vec::with_capacity(8);

    for (tag, mut tf, mut vis) in &mut robots {
        let Some(p0) = f0.robots.get(tag.key) else {
            continue;
        };
        let p1 = f1.robots.get(tag.key).unwrap_or(p0);

        if !p0.alive && !p1.alive {
            *vis = Visibility::Hidden;
            tf.translation = Vec3::new(-30.0, -5.0, -30.0);
            gt_list.push(RadarSimGtRobot {
                slot_id: tag.slot_id,
                alive: 0,
                ..Default::default()
            });
            continue;
        }

        *vis = Visibility::Visible;
        let wx = p0.wx + (p1.wx - p0.wx) * alpha;
        let wy = p0.wy + (p1.wy - p0.wy) * alpha;
        let wz = p0.wz + (p1.wz - p0.wz) * alpha;
        let vx = (p1.wx - p0.wx) / dt_span;
        let vy = (p1.wy - p0.wy) / dt_span;
        let base_yaw = lerp_angle(p0.yaw, p1.yaw, alpha);
        let spin_offset = if p0.spin || p1.spin {
            cur_t * 6.5
        } else {
            0.0
        };
        let yaw_w = base_yaw + spin_offset;

        // Convert imca_radar world (wx, wy, wz, yaw_w) -> Bevy world (Y-up)
        let bx = wx - 14.0;
        let by = BEVY_ARENA_FLOOR_Y + BEVY_VEHICLE_ROOT_ABOVE_FLOOR + wz;
        let bz = 7.5 - wy;
        tf.translation = Vec3::new(bx, by, bz);
        // Bevy vehicle forward is -Z; yaw_w=0 (+X_w = +X_b) -> rotate -PI/2 + yaw_w around +Y
        tf.rotation = Quat::from_rotation_y(-PI * 0.5 + yaw_w);

        gt_list.push(RadarSimGtRobot {
            slot_id: tag.slot_id,
            alive: 1,
            wx,
            wy,
            wz,
            vx,
            vy,
            yaw: yaw_w,
        });
    }

    if let Ok(mut shm) = shared.shm.lock() {
        shm.publish_gt(&gt_list, cur_t, now_ns());
    }
}

pub struct RadarStationPlugin;

impl Plugin for RadarStationPlugin {
    fn build(&self, app: &mut App) {
        let cfg = app
            .world()
            .resource::<SimulationConfig>()
            .radar_station
            .clone();
        if !cfg.is_enabled() {
            return;
        }

        let writer = match RadarShmWriter::create(&cfg.shm_path, &cfg) {
            Ok(w) => {
                info!("RadarStation SHM created at {}", cfg.shm_path);
                w
            }
            Err(e) => {
                error!("Failed to create RadarStation SHM at {}: {}", cfg.shm_path, e);
                return;
            }
        };

        let shared = RadarRuntimeShared {
            shm: Arc::new(Mutex::new(writer)),
            cfg: cfg.clone(),
            last_rgb_ns: Arc::new(AtomicU64::new(0)),
            last_lidar_ns: Arc::new(AtomicU64::new(0)),
        };

        let color_capture = CaptureBundle::color(
            app,
            CaptureConfig {
                width: cfg.color_width,
                height: cfg.color_height,
                texture_format: TextureFormat::Rgba8UnormSrgb,
                frame_kind: CapturedFrameKind::Rgb8,
            },
            vec![Box::new(RadarColorCaptureHandler)],
        );
        let color_handle = color_capture.color_target().unwrap().clone();

        let depth_capture = CaptureBundle::depth_from_camera_order(
            app,
            CaptureConfig {
                width: cfg.lidar_width,
                height: cfg.lidar_height,
                texture_format: TextureFormat::Depth32Float,
                frame_kind: CapturedFrameKind::Depth32F,
            },
            RADAR_DEPTH_CAMERA_ORDER,
            vec![Box::new(RadarDepthCaptureHandler)],
        );

        if cfg.replay_8robots {
            let replay_path = std::env::var("DAEDALUS_RADAR_REPLAY_PATH")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| cfg.replay_path.clone());
            match std::fs::read_to_string(&replay_path)
                .ok()
                .and_then(|s| serde_json::from_str::<ReplayDocument>(&s).ok())
            {
                Some(doc) => {
                    info!(
                        "Loaded 8-robot RMUC 2027 trajectory '{}' ({} frames, {:.1}s)",
                        replay_path,
                        doc.frames.len(),
                        doc.duration_s
                    );
                    app.insert_resource(RadarReplayTimeline {
                        cursor_s: cfg.replay_start_s.clamp(0.0, doc.duration_s.max(0.0)),
                        speed: cfg.replay_speed.max(0.1),
                        doc,
                    });
                }
                None => {
                    warn!(
                        "Could not load radar replay JSON '{}'; 8-robot motion disabled",
                        replay_path
                    );
                }
            }
        }

        app.add_plugins(color_capture)
            .add_plugins(depth_capture)
            .insert_resource(ImageHandle(color_handle))
            .insert_resource(shared.clone())
            .add_systems(Startup, (setup_radar_cameras, setup_preview_window))
            .add_systems(Update, drive_radar_replay_and_publish_gt);

        app.sub_app_mut(RenderApp)
            .insert_resource(shared)
            .add_systems(ExtractSchedule, extract_radar_shared);
    }
}
