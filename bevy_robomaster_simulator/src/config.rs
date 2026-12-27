use avian3d::prelude::SubstepCount;
use bevy::prelude::*;
use crossbeam_channel::{Receiver, Sender, unbounded};
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Deserializer};
use std::path::{Component, Path};

#[derive(Resource, Deserialize, Reflect, Clone)]
#[reflect(Resource)]
pub struct SimulationConfig {
    #[serde(default)]
    pub window: WindowConfig,
    #[serde(default)]
    pub debug: DebugConfig,
    #[serde(default)]
    pub preview: PreviewConfig,
    #[serde(default)]
    pub render: RenderConfig,
    #[serde(default)]
    pub scene: SceneConfig,
    #[serde(default)]
    pub power_rune: PowerRuneConfig,
    #[serde(default)]
    pub capture: CapturePipelineConfig,
    #[serde(default)]
    pub livox_ros: LivoxRosConfig,
    pub physics: PhysicsConfig,
    pub vehicle: VehicleConfig,
    #[serde(default)]
    pub mecanum: MecanumConfig,
    pub projectile: ProjectileConfig,
    pub camera: CameraConfig,
    #[serde(default)]
    pub ballistic_hud: BallisticHudConfig,
    #[serde(default)]
    pub waveform: WaveformConfig,
    #[serde(default)]
    pub radar_station: RadarStationConfig,
}

#[derive(Deserialize, Reflect, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct RadarStationConfig {
    pub enabled: bool,
    pub shm_path: String,
    pub arena_position: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_down_deg: f32,
    pub color_width: u32,
    pub color_height: u32,
    pub color_fov_y_deg: f32,
    pub lidar_width: u32,
    pub lidar_height: u32,
    pub lidar_fov_y_deg: f32,
    pub lidar_hfov_deg: f32,
    pub lidar_publish_hz: f32,
    pub lidar_max_points: u32,
    pub lidar_near: f32,
    pub lidar_far: f32,
    pub replay_8robots: bool,
    pub replay_path: String,
    pub replay_speed: f32,
    pub replay_start_s: f32,
}

impl Default for RadarStationConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            shm_path: "/dev/shm/imca_radar_sim_v1".to_string(),
            arena_position: [-0.43, 7.50, 4.10],
            yaw_deg: 0.0,
            pitch_down_deg: 16.5,
            color_width: 1440,
            color_height: 1080,
            color_fov_y_deg: 52.0,
            lidar_width: 1248,
            lidar_height: 320,
            lidar_fov_y_deg: 25.1,
            lidar_hfov_deg: 81.7,
            lidar_publish_hz: 10.0,
            lidar_max_points: 24_000,
            lidar_near: 0.2,
            lidar_far: 35.0,
            replay_8robots: true,
            replay_path: "assets/maps/rmuc2027/radar_replay_8robots.json".to_string(),
            replay_speed: 1.0,
            replay_start_s: 12.0,
        }
    }
}

impl RadarStationConfig {
    pub fn is_enabled(&self) -> bool {
        self.enabled
            || std::env::var("DAEDALUS_RADAR_ENABLE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
    }
}

#[derive(Deserialize, Reflect, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct WaveformConfig {
    /// Enable the built-in UDP waveform viewer and listener.
    pub enabled: bool,
    /// Show the bottom waveform dock immediately on startup (toggle anytime with F4).
    pub open_on_start: bool,
    /// Local UDP bind address for incoming JSON (`Plotter::plot`) or VOFA JustFloat packets.
    pub bind: String,
    /// Default sliding time window in seconds for live follow mode.
    pub time_window_s: f64,
    /// Maximum samples retained per channel in the ring buffer.
    pub max_samples: usize,
    /// Prefer packet timestamp fields (`1t`, `time`, `timestamp`, `t`, `command_time_s`) if monotonic.
    pub use_packet_time: bool,
    /// Default height of the bottom waveform dock in logical pixels.
    pub panel_height: f32,
    /// Scale factor (0.5..=1.0) applied to the video preview inside the top area above the dock.
    pub preview_scale: f32,
}

impl Default for WaveformConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            open_on_start: true,
            bind: "0.0.0.0:9870".to_string(),
            time_window_s: 10.0,
            max_samples: 6000,
            use_packet_time: true,
            panel_height: 340.0,
            preview_scale: 0.92,
        }
    }
}

impl WaveformConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.bind
            .parse::<std::net::SocketAddr>()
            .map_err(|e| format!("waveform.bind must be a valid socket address: {e}"))?;
        if !self.time_window_s.is_finite() || self.time_window_s <= 0.0 {
            return Err("waveform.time_window_s must be a finite value > 0".to_string());
        }
        if self.max_samples < 10 {
            return Err("waveform.max_samples must be at least 10".to_string());
        }
        if !self.panel_height.is_finite() || self.panel_height < 120.0 {
            return Err("waveform.panel_height must be a finite value >= 120".to_string());
        }
        if !self.preview_scale.is_finite() || !(0.4..=1.0).contains(&self.preview_scale) {
            return Err("waveform.preview_scale must be between 0.4 and 1.0".to_string());
        }
        Ok(())
    }
}

#[derive(Deserialize, Reflect, Clone, Default)]
#[serde(default)]
pub struct PowerRuneConfig {
    /// 手动固定大符缩环档：0 未成功（1–10 环）、1 已成功一次（4–10 环）、2 已成功两次（7–10 环）。
    /// 需要练习不同缩环范围时修改；仿真成功不会自动累加，保存配置后热生效。
    #[serde(deserialize_with = "deserialize_large_success_count")]
    pub large_success_count: u8,
}

impl PowerRuneConfig {
    pub fn minimum_large_ring(&self) -> u8 {
        match self.large_success_count {
            0 => 1,
            1 => 4,
            _ => 7,
        }
    }

    fn log_manual_setting(&self) {
        info!(
            "大符手动成功档 large_success_count={}，有效环数={}..10（固定档位，不自动累加）",
            self.large_success_count,
            self.minimum_large_ring(),
        );
    }
}

fn deserialize_large_success_count<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: Deserializer<'de>,
{
    let count = u8::deserialize(deserializer)?;
    if count > 2 {
        return Err(serde::de::Error::custom(
            "power_rune.large_success_count must be an integer from 0 to 2",
        ));
    }
    Ok(count)
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct BallisticHudConfig {
    pub enabled: bool,
    pub automatic_range: bool,
    pub manual_range_m: f32,
    pub max_range_m: f32,
    pub range_step_m: f32,
}

impl Default for BallisticHudConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            automatic_range: true,
            manual_range_m: 5.0,
            max_range_m: 50.0,
            range_step_m: 0.5,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct WindowConfig {
    pub present_mode: String,
    pub max_fps: u32,
    pub width: u32,
    pub height: u32,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            // Presentation is independent of the configurable CPU frame budget.
            present_mode: "auto_no_vsync".to_string(),
            max_fps: 100,
            width: 1600,
            height: 980,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct DebugConfig {
    pub egui: bool,
    pub inspector: bool,
    pub diagnostics: bool,
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            egui: false,
            inspector: false,
            diagnostics: false,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
pub struct PreviewConfig {
    pub enabled: bool,
}

impl Default for PreviewConfig {
    fn default() -> Self {
        Self { enabled: true }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct RenderConfig {
    pub illuminance: f32,
    pub shadows: bool,
    pub main_camera_fxaa: bool,
    #[serde(alias = "main_camera_metalfx_temporal")]
    pub metalfx_temporal: bool,
    #[serde(alias = "main_camera_metalfx_frame_generation")]
    pub metalfx_frame_generation: bool,
    #[serde(alias = "main_camera_metalfx_scale")]
    pub metalfx_scale: f32,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            illuminance: 50.0,
            shadows: false,
            main_camera_fxaa: false,
            metalfx_temporal: cfg!(target_os = "macos"),
            metalfx_frame_generation: false,
            metalfx_scale: 2.0,
        }
    }
}

#[derive(Deserialize, Reflect, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct SceneConfig {
    pub map: SceneMap,
    pub models: Vec<SceneModelConfig>,
    pub player_start: PlayerStartConfig,
}

#[derive(Deserialize, Reflect, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SceneMap {
    Legacy,
    #[default]
    Rmuc2027,
}

#[derive(Deserialize, Reflect, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct PlayerStartConfig {
    /// Bevy world coordinates in metres (Y is up).
    pub position: [f32; 3],
    /// Root rotation, XYZ Euler angles in radians.
    pub rotation: [f32; 3],
    /// Gimbal rotation relative to the vehicle model, in radians.
    pub gimbal_yaw: f32,
    pub gimbal_pitch: f32,
}

impl Default for PlayerStartConfig {
    fn default() -> Self {
        Self {
            position: [0.8, 1.0, 6.0],
            rotation: [0.0; 3],
            gimbal_yaw: 0.0,
            gimbal_pitch: 0.0,
        }
    }
}

impl PlayerStartConfig {
    pub fn transform(&self) -> Transform {
        let [x, y, z] = self.position;
        let [rx, ry, rz] = self.rotation;
        Transform::from_xyz(x, y, z).with_rotation(Quat::from_euler(EulerRot::XYZ, rx, ry, rz))
    }
}

#[derive(Deserialize, Reflect, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct SceneModelConfig {
    /// Asset path relative to the simulator's `assets/` directory.
    pub path: String,
    pub enabled: bool,
    /// glTF scene index. Blender's ordinary single-scene export uses 0.
    pub scene_index: usize,
    /// World-space translation in metres.
    pub position: [f32; 3],
    /// XYZ Euler rotation in degrees.
    #[serde(alias = "rotation_degrees")]
    pub rotation: [f32; 3],
    /// Uniform model scale.
    pub scale: f32,
    /// Generate static triangle-mesh colliders from this model.
    pub collision: bool,
    /// Empty means the whole model hierarchy. Otherwise, only exact named nodes are collidable.
    pub collision_nodes: Vec<String>,
}

impl Default for SceneModelConfig {
    fn default() -> Self {
        Self {
            path: String::new(),
            enabled: true,
            scene_index: 0,
            position: [0.0; 3],
            rotation: [0.0; 3],
            scale: 1.0,
            collision: false,
            collision_nodes: Vec::new(),
        }
    }
}

impl SceneModelConfig {
    pub fn validate(&self) -> Result<(), String> {
        let path = self.path.trim();
        if path.is_empty() {
            return Err("path cannot be empty".to_string());
        }

        let asset_path = Path::new(path);
        if asset_path.is_absolute()
            || asset_path.components().any(|component| {
                matches!(
                    component,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err("path must stay inside the assets directory".to_string());
        }

        let extension = asset_path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default();
        if !extension.eq_ignore_ascii_case("glb") && !extension.eq_ignore_ascii_case("gltf") {
            return Err("path must point to a .glb or .gltf asset".to_string());
        }

        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err("scale must be a finite value greater than zero".to_string());
        }
        if self
            .position
            .iter()
            .chain(self.rotation.iter())
            .any(|value| !value.is_finite())
        {
            return Err("position and rotation values must be finite".to_string());
        }
        if self
            .collision_nodes
            .iter()
            .any(|name| name.trim().is_empty())
        {
            return Err("collision_nodes cannot contain an empty node name".to_string());
        }

        Ok(())
    }

    pub fn transform(&self) -> Transform {
        let [x, y, z] = self.position;
        let [rx, ry, rz] = self.rotation.map(f32::to_radians);
        Transform::from_xyz(x, y, z)
            .with_rotation(Quat::from_euler(EulerRot::XYZ, rx, ry, rz))
            .with_scale(Vec3::splat(self.scale))
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct PhysicsConfig {
    pub substep_count: u32,
    pub fixed_hz: f64,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            substep_count: 8,
            fixed_hz: 120.0,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct VehicleConfig {
    pub rotation_speed: f32,
    pub yaw_acceleration: f32,
    pub tilt_rotation_speed: f32,
    pub gimbal_rotation_speed: f32,
    pub gimbal_pitch_limit: f32,
    pub max_speed: f32,
    pub linear_acceleration: f32,
    pub acceleration_exponent: f32,
    pub gimbal_offset: GimbalOffsetConfig,
    #[serde(default)]
    pub gimbal_pid: GimbalPidConfig,
}

impl Default for VehicleConfig {
    fn default() -> Self {
        Self {
            rotation_speed: 3.0,
            yaw_acceleration: 24.0,
            tilt_rotation_speed: 3.0,
            gimbal_rotation_speed: 3.0,
            gimbal_pitch_limit: 0.785,
            max_speed: 4.0,
            linear_acceleration: 8.0,
            acceleration_exponent: 10.0,
            gimbal_offset: GimbalOffsetConfig::default(),
            gimbal_pid: GimbalPidConfig::default(),
        }
    }
}

/// 默认联调启动器叠加到生成的视觉运行配置，单位为度；修改后需重启联调。
#[derive(Deserialize, Reflect, Clone, Copy, Debug, Default, PartialEq)]
#[serde(default)]
pub struct GimbalOffsetConfig {
    /// 瞄准偏右时调正（向左），偏左时调负（向右）。
    #[serde(deserialize_with = "deserialize_gimbal_offset")]
    pub yaw_deg: f32,
    /// 瞄准偏低时调正（抬高），偏高时调负（压低）。
    #[serde(deserialize_with = "deserialize_gimbal_offset")]
    pub pitch_deg: f32,
}

fn deserialize_gimbal_offset<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: Deserializer<'de>,
{
    let angle = f32::deserialize(deserializer)?;
    if !angle.is_finite() {
        return Err(serde::de::Error::custom(
            "vehicle.gimbal_offset angles must be finite numbers in degrees",
        ));
    }
    Ok(angle)
}

/// Gains for the closed-loop gimbal tracking used by every remote/auto-aim command.
/// The two axes carry different inertia and travel limits, so they are tuned apart.
#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct GimbalPidConfig {
    pub yaw: GimbalAxisPidConfig,
    pub pitch: GimbalAxisPidConfig,
}

impl Default for GimbalPidConfig {
    fn default() -> Self {
        Self {
            yaw: GimbalAxisPidConfig {
                kp: 7.0,
                ki: 0.0,
                kd: 0.0,
                integral_limit: 0.5,
                max_rate: 5.0,
            },
            pitch: GimbalAxisPidConfig {
                kp: 7.0,
                ki: 0.0,
                kd: 0.0,
                integral_limit: 0.5,
                max_rate: 5.0,
            },
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct GimbalAxisPidConfig {
    pub kp: f32,
    pub ki: f32,
    pub kd: f32,
    /// Bound on the accumulated error term (rad·s), guards against windup.
    pub integral_limit: f32,
    /// Saturation of the commanded angular rate for this axis (rad/s).
    pub max_rate: f32,
}

impl Default for GimbalAxisPidConfig {
    fn default() -> Self {
        Self {
            kp: 4.0,
            ki: 0.0,
            kd: 0.0,
            integral_limit: 0.5,
            max_rate: 3.0,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct MecanumConfig {
    pub wheel_radius_m: f32,
    pub half_wheelbase_m: f32,
    pub half_trackwidth_m: f32,
}

impl Default for MecanumConfig {
    fn default() -> Self {
        Self {
            wheel_radius_m: 0.076,
            half_wheelbase_m: 0.18,
            half_trackwidth_m: 0.15,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
pub struct ProjectileConfig {
    pub lifetime: f32,
    pub speed: f32,
    pub cooldown: f32,
    pub diameter: f32,
    pub uav_size: f32,
    pub uav_vel: f32,
    pub mass: f32,
    pub friction: f32,
    pub linear_damping: f32,
    #[serde(default)]
    pub aerodynamics: ProjectileAerodynamicsConfig,
}

#[derive(Deserialize, Reflect, Clone)]
pub struct ProjectileAerodynamicsConfig {
    pub enabled: bool,
    pub air_density: f32,
    pub drag_coefficient: f32,
    pub wind: [f32; 3],
}

impl Default for ProjectileAerodynamicsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            // kg/m^3 - air density at sea level (15°C)
            air_density: 1.225,
            // Drag coefficient for a smooth sphere, typical Re for 17mm @ ~25m/s.
            drag_coefficient: 0.47,
            // m/s - wind velocity in world coordinates.
            wind: [0.0, 0.0, 0.0],
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
pub struct CameraConfig {
    pub fov: f32,
    pub free_move_speed: f32,
    pub follow_offset: [f32; 3],
    pub mouse_sensitivity: f32,
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct CapturePipelineConfig {
    pub color: CaptureStreamConfig,
    pub depth: DepthCaptureConfig,
    #[serde(deserialize_with = "crate::capture::noise::deserialize_config")]
    pub noise: crate::capture::noise::CameraNoiseConfig,
}

impl Default for CapturePipelineConfig {
    fn default() -> Self {
        Self {
            color: CaptureStreamConfig::default(),
            depth: DepthCaptureConfig::default(),
            noise: crate::capture::noise::CameraNoiseConfig::default(),
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct CaptureStreamConfig {
    pub width: u32,
    pub height: u32,
}

impl Default for CaptureStreamConfig {
    fn default() -> Self {
        Self {
            width: 1440,
            height: 1080,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct DepthCaptureConfig {
    pub width: u32,
    pub height: u32,
    pub near: f32,
    pub far: f32,
}

impl Default for DepthCaptureConfig {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            near: 0.1,
            far: 80.0,
        }
    }
}

#[derive(Deserialize, Reflect, Clone)]
#[serde(default)]
pub struct LivoxRosConfig {
    pub enabled: bool,
    pub frame_id: String,
    pub publish_freq: f32,
    pub points_per_second: u32,
    pub line_num: u8,
    pub tag_default: u8,
    pub intensity_default: f32,
}

impl Default for LivoxRosConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            frame_id: "livox_frame".to_string(),
            publish_freq: 10.0,
            points_per_second: 100_000,
            line_num: 6,
            tag_default: 0,
            intensity_default: 100.0,
        }
    }
}

impl SimulationConfig {
    pub fn load() -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let content = std::fs::read_to_string("config.toml")?;
        let config: Self = toml::from_str(&content)?;
        crate::components::ProjectileCooldown::duration(config.projectile.cooldown)?;
        config.capture.noise.validate()?;
        config.waveform.validate()?;
        Ok(config)
    }
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self::load().unwrap_or_else(|e| {
            if e.to_string().contains("projectile.cooldown")
                || e.to_string().contains("vehicle.gimbal_offset")
                || e.to_string().contains("capture.noise")
                || e.to_string().contains("waveform.")
            {
                panic!("Invalid simulation configuration: {e}");
            }
            warn!("Failed to load config.toml: {}, using defaults", e);
            Self {
                window: WindowConfig::default(),
                debug: DebugConfig::default(),
                preview: PreviewConfig::default(),
                render: RenderConfig::default(),
                scene: SceneConfig::default(),
                power_rune: PowerRuneConfig::default(),
                capture: CapturePipelineConfig::default(),
                livox_ros: LivoxRosConfig::default(),
                physics: PhysicsConfig::default(),
                vehicle: VehicleConfig::default(),
                mecanum: MecanumConfig::default(),
                projectile: ProjectileConfig {
                    lifetime: 5.0,
                    speed: 25.0,
                    cooldown: 0.1,
                    diameter: 0.017,
                    mass: 0.017,
                    friction: 1.1,
                    linear_damping: 0.0,
                    aerodynamics: ProjectileAerodynamicsConfig::default(),
                    uav_size: 1.0,
                    uav_vel: 2.0,
                },
                camera: CameraConfig {
                    fov: 45.0,
                    free_move_speed: 8.0,
                    follow_offset: [0.0, 3.0, 2.0],
                    mouse_sensitivity: 0.003,
                },
                ballistic_hud: BallisticHudConfig::default(),
                waveform: WaveformConfig::default(),
                radar_station: RadarStationConfig::default(),
            }
        })
    }
}

#[derive(Resource)]
pub struct ConfigWatcher {
    _watcher: RecommendedWatcher,
    receiver: Receiver<Result<Event, notify::Error>>,
}

pub struct ConfigPlugin;

impl Plugin for ConfigPlugin {
    fn build(&self, app: &mut App) {
        let config = SimulationConfig::default();
        config.power_rune.log_manual_setting();
        info!("CAMERA_NOISE_CONFIG {}", serde_json::to_string(&config.capture.noise).unwrap());

        // Set up file watcher using crossbeam-channel for thread safety
        let (tx, rx): (
            Sender<Result<Event, notify::Error>>,
            Receiver<Result<Event, notify::Error>>,
        ) = unbounded();
        let watcher_result = RecommendedWatcher::new(
            move |res| {
                let _ = tx.send(res);
            },
            notify::Config::default(),
        );

        match watcher_result {
            Ok(mut watcher) => {
                // Watch the directory: editors may atomically replace config.toml,
                // which removes a watcher attached only to the old file's inode.
                if let Err(e) = watcher.watch(Path::new("."), RecursiveMode::NonRecursive) {
                    warn!("Failed to watch config.toml: {}", e);
                } else {
                    info!("Config hot-reload enabled for config.toml");
                    app.insert_resource(ConfigWatcher {
                        _watcher: watcher,
                        receiver: rx,
                    });
                    app.add_systems(Update, config_hot_reload);
                }
            }
            Err(e) => {
                warn!("Failed to create config watcher: {}", e);
            }
        }

        app.insert_resource(config)
            .register_type::<SimulationConfig>();
    }
}

fn config_hot_reload(
    mut config: ResMut<SimulationConfig>,
    watcher: Option<Res<ConfigWatcher>>,
    mut substeps: Option<ResMut<SubstepCount>>,
    mut fixed_time: Option<ResMut<Time<Fixed>>>,
) {
    let Some(watcher) = watcher else {
        return;
    };

    // Non-blocking check for file changes
    while let Ok(Ok(event)) = watcher.receiver.try_recv() {
        if (event.kind.is_modify() || event.kind.is_create())
            && event
                .paths
                .iter()
                .any(|path| path.file_name() == Some(std::ffi::OsStr::new("config.toml")))
        {
            match SimulationConfig::load() {
                Ok(new_config) => {
                    info!("Config reloaded successfully");
                    if config.power_rune.large_success_count
                        != new_config.power_rune.large_success_count
                    {
                        new_config.power_rune.log_manual_setting();
                    }
                    if config.scene != new_config.scene {
                        warn!("Scene model changes take effect after restarting the simulator");
                    }
                    if config.capture.noise != new_config.capture.noise {
                        info!("CAMERA_NOISE_CONFIG {}", serde_json::to_string(&new_config.capture.noise).unwrap());
                    }
                    if config.physics.substep_count != new_config.physics.substep_count {
                        if let Some(substeps) = substeps.as_deref_mut() {
                            substeps.0 = new_config.physics.substep_count;
                        }
                    }
                    // Changing only the manual ring range must not reset the fixed clock.
                    if config.physics.fixed_hz != new_config.physics.fixed_hz {
                        if let Some(fixed_time) = fixed_time.as_deref_mut() {
                            *fixed_time =
                                Time::<Fixed>::from_hz(new_config.physics.fixed_hz.max(1.0));
                        }
                    }
                    *config = new_config;
                }
                Err(e) => {
                    warn!("Failed to reload config: {}", e);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct SceneOnlyConfig {
        #[serde(default)]
        scene: SceneConfig,
    }

    #[test]
    fn scene_models_default_to_empty() {
        let config: SceneOnlyConfig = toml::from_str("").unwrap();
        assert!(config.scene.models.is_empty());
    }

    #[test]
    fn checked_in_config_parses() {
        SimulationConfig::load().unwrap();
    }

    #[test]
    fn gimbal_offsets_default_to_zero_in_legacy_config() {
        let mut document: toml::Value = toml::from_str(include_str!("../config.toml")).unwrap();
        document["vehicle"].as_table_mut().unwrap().remove("gimbal_offset");
        let config: SimulationConfig = document.try_into().unwrap();
        assert_eq!(config.vehicle.gimbal_offset, GimbalOffsetConfig::default());
    }

    #[test]
    fn gimbal_offsets_parse_degrees_and_reject_nonfinite_values() {
        let offsets: GimbalOffsetConfig =
            toml::from_str("yaw_deg = -1.25\npitch_deg = 2.5").unwrap();
        assert_eq!(offsets.yaw_deg, -1.25);
        assert_eq!(offsets.pitch_deg, 2.5);
        for field in ["yaw_deg", "pitch_deg"] {
            for value in ["nan", "+nan", "inf", "-inf", "1e100", "\"1.0\""] {
                assert!(
                    toml::from_str::<GimbalOffsetConfig>(&format!("{field} = {value}")).is_err(),
                    "accepted invalid {field}: {value}"
                );
            }
        }
    }

    #[test]
    fn power_rune_defaults_to_full_ring_range() {
        let config: PowerRuneConfig = toml::from_str("").unwrap();
        assert_eq!(config.large_success_count, 0);
        assert_eq!(config.minimum_large_ring(), 1);
        assert_eq!(PowerRuneConfig::default().large_success_count, 0);
    }

    #[test]
    fn legacy_config_without_power_rune_section_uses_default() {
        let mut document: toml::Value = toml::from_str(include_str!("../config.toml")).unwrap();
        document.as_table_mut().unwrap().remove("power_rune");
        let config: SimulationConfig = document.try_into().unwrap();
        assert_eq!(config.power_rune.large_success_count, 0);
        assert_eq!(config.power_rune.minimum_large_ring(), 1);
    }

    #[test]
    fn manual_large_success_count_parses_and_maps_ring_ranges() {
        for (count, minimum_ring) in [(0, 1), (1, 4), (2, 7)] {
            let config: PowerRuneConfig =
                toml::from_str(&format!("large_success_count = {count}")).unwrap();
            assert_eq!(config.large_success_count, count);
            assert_eq!(config.minimum_large_ring(), minimum_ring);
        }
    }

    #[test]
    fn manual_large_success_count_rejects_invalid_values() {
        for value in ["-1", "3", "256", "1.0", "1.5", "\"1\"", "true"] {
            let result =
                toml::from_str::<PowerRuneConfig>(&format!("large_success_count = {value}"));
            assert!(result.is_err(), "accepted invalid success count: {value}");
        }
    }

    #[test]
    fn custom_scene_model_parses_and_builds_transform() {
        let config: SceneOnlyConfig = toml::from_str(
            r#"
                [scene]
                [[scene.models]]
                path = "custom/obstacle.glb"
                scene_index = 2
                position = [1.0, 2.0, 3.0]
                rotation = [0.0, 90.0, 0.0]
                scale = 1.5
                collision = true
                collision_nodes = ["COLLIDER"]
            "#,
        )
        .unwrap();

        let model = &config.scene.models[0];
        assert!(model.enabled);
        assert_eq!(model.scene_index, 2);
        assert_eq!(model.collision_nodes, ["COLLIDER"]);
        assert!(model.validate().is_ok());

        let transform = model.transform();
        assert_eq!(transform.translation, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(transform.scale, Vec3::splat(1.5));
        assert!((transform.rotation * Vec3::X - Vec3::NEG_Z).length() < 1e-5);
    }

    #[test]
    fn custom_scene_model_rejects_unsafe_or_invalid_values() {
        let mut model = SceneModelConfig {
            path: "../outside.glb".to_string(),
            ..default()
        };
        assert!(model.validate().is_err());

        model.path = "inside/model.obj".to_string();
        assert!(model.validate().is_err());

        model.path = "inside/model.glb".to_string();
        model.scale = 0.0;
        assert!(model.validate().is_err());
    }
}
