#![allow(dead_code)]
mod capture;
mod components;
mod config;
mod eval_scenario;
mod frame_pacing;
mod fire_trace;
mod handler;
mod radar_station;
mod robomaster;
mod scene;
mod setup;
mod statistic;
mod systems;
mod telemetry;
mod terrain_collision;
mod util;
mod waveform;

#[cfg(feature = "ros2")]
mod ros2;
#[cfg(feature = "talos")]
mod talos;

use avian3d::prelude::*;
use bevy::app::{TaskPoolOptions, TaskPoolPlugin};
use bevy::diagnostic::{FrameTimeDiagnosticsPlugin, LogDiagnosticsPlugin};
use bevy::ecs::schedule::{ScheduleLabel, SingleThreadedExecutor};
use bevy::prelude::*;
use bevy::render::settings::{InstanceFlags, RenderCreation, WgpuSettings, WgpuSettingsPriority};
use bevy::render::{RenderPlugin, RenderSystems};
use bevy::window::PresentMode;
use bevy::winit::WinitSettings;
use bevy_inspector_egui::bevy_egui::EguiPlugin;
use bevy_inspector_egui::quick::WorldInspectorPlugin;
use std::sync::atomic::AtomicBool;

use crate::components::{CameraMode, FollowingType, ProjectileCooldown, SubscribeAutoAim};
use crate::config::{ConfigPlugin, SimulationConfig};
use crate::handler::{on_activate, on_hit};
use crate::robomaster::prelude::RoboMasterPlugins;
use crate::setup::setup;
use crate::statistic::ProjectileStatistics;
use crate::systems::{
    ChassisObservationFrame, ControllerState, GameplaySystems, PreviousKinematicState, VisionMode,
    capture_cursor_on_startup, change_appearance, cleanup_projectiles, clear_controller_input,
    controller_dart_just_pressed, controller_shoot_pressed, cursor_capture_controls, dart_launch,
    following_controls, freecam_controls, gimbal_controls, gimbal_pid_controls,
    projectile_aerodynamics, projectile_launch, remote_gimbal_controls, remote_vehicle_controls,
    reset_vehicle_contact_friction, sample_gamepad_controller, sample_keyboard_controller,
    sample_mouse_controller, screenshot_on_f2, screenshot_saving, select_vision_mode,
    setup_projectile, switch_slapper_control, uav_launch, update_auto_aim_subscription,
    update_chassis_observation, update_help_text, vehicle_controls,
};
use bevy_metalfx::MetalFxPlugin;

#[cfg(feature = "ros2")]
use crate::ros2::plugin::ROS2Plugin;
#[cfg(feature = "talos")]
use talos::TalosPlugin;

fn present_mode_from_config(value: &str) -> Option<PresentMode> {
    match value.trim().to_ascii_lowercase().as_str() {
        "auto_vsync" | "vsync" => Some(PresentMode::AutoVsync),
        "auto_no_vsync" | "no_vsync" | "novsync" => Some(PresentMode::AutoNoVsync),
        "fifo" => Some(PresentMode::Fifo),
        "fifo_relaxed" | "fifo-relaxed" => Some(PresentMode::FifoRelaxed),
        "mailbox" => Some(PresentMode::Mailbox),
        "immediate" => Some(PresentMode::Immediate),
        _ => None,
    }
}

fn is_wsl() -> bool {
    std::env::var_os("WSL_DISTRO_NAME").is_some()
        || std::env::var_os("WSL_INTEROP").is_some()
        || std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .map(|release| release.to_ascii_lowercase().contains("microsoft"))
            .unwrap_or(false)
}

fn render_plugin_for_platform() -> RenderPlugin {
    if cfg!(target_os = "linux") && is_wsl() {
        return RenderPlugin {
            render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                instance_flags: InstanceFlags::default()
                    | InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER,
                priority: WgpuSettingsPriority::Functionality,
                ..default()
            })),
            ..default()
        };
    }

    RenderPlugin::default()
}

fn fixed_time_from_config(config: &SimulationConfig) -> Time<Fixed> {
    Time::<Fixed>::from_hz(config.physics.fixed_hz.max(1.0))
}

#[cfg(feature = "talos")]
fn should_enable_talos_plugin(app: &App) -> bool {
    if app
        .world()
        .get_resource::<SimulationConfig>()
        .is_some_and(|c| c.radar_station.is_enabled())
    {
        return false;
    }
    #[cfg(feature = "ros2")]
    let ros_capture_active = app
        .world()
        .contains_resource::<crate::ros2::capture::RosCaptureContext>();
    #[cfg(not(feature = "ros2"))]
    let ros_capture_active = false;

    let force_talos_capture = std::env::var("DAEDALUS_FORCE_TALOS_CAPTURE")
        .map(|v| v == "1")
        .unwrap_or(false);

    !ros_capture_active || force_talos_capture
}

fn main() {
    let config = SimulationConfig::default();
    let present_mode = present_mode_from_config(&config.window.present_mode).unwrap_or_else(|| {
        warn!(
            "Unknown window.present_mode {:?}, falling back to auto_no_vsync",
            config.window.present_mode
        );
        PresentMode::AutoNoVsync
    });
    let mut app = App::new();
    let task_pool_options = std::env::var("DAEDALUS_TASK_THREADS")
        .ok()
        .map(|value| {
            let threads = value
                .parse::<usize>()
                .expect("DAEDALUS_TASK_THREADS must be an integer");
            assert!(threads >= 3, "DAEDALUS_TASK_THREADS must be >= 3");
            TaskPoolOptions::with_num_threads(threads)
        })
        .unwrap_or_default();
    app.add_plugins((
        DefaultPlugins
            .set(TaskPoolPlugin { task_pool_options })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Daedalus Simulator".to_string(),
                    resolution: bevy::window::WindowResolution::new(
                        config.window.width.max(960),
                        config.window.height.max(600),
                    ),
                    present_mode,
                    fit_canvas_to_parent: true,
                    ..default()
                }),
                ..default()
            })
            .set(render_plugin_for_platform()),
        PhysicsPlugins::default()
            .with_collision_hooks::<terrain_collision::SimulationCollisionHooks>(),
    ));
    app.insert_resource(WinitSettings::continuous());
    app.insert_resource(ClearColor(Color::srgb(0.055, 0.065, 0.08)));
    app.add_plugins(frame_pacing::FramePacingPlugin);

    if config.debug.egui || (config.waveform.enabled && !config.radar_station.is_enabled()) {
        app.add_plugins(EguiPlugin::default());
        if config.debug.egui && config.debug.inspector {
            app.add_plugins(WorldInspectorPlugin::new());
        }
    }

    app.add_plugins(RoboMasterPlugins)
        .add_plugins(systems::BallisticHudPlugin)
        .add_plugins(MetalFxPlugin)
        .add_plugins(crate::scene::ScenePlugin)
        .add_plugins(crate::eval_scenario::EvalScenarioPlugin)
        .add_plugins(ConfigPlugin);
    if config.waveform.enabled && !config.radar_station.is_enabled() {
        app.add_plugins(waveform::WaveformPlugin);
    }
    if config.radar_station.is_enabled() {
        app.add_plugins(radar_station::RadarStationPlugin);
    }
    app.init_resource::<CameraMode>()
        .init_resource::<ProjectileStatistics>()
        .init_resource::<ChassisObservationFrame>()
        .init_resource::<PreviousKinematicState>()
        .init_resource::<ControllerState>()
        .init_resource::<VisionMode>()
        .register_type::<ProjectileStatistics>()
        .insert_resource(Gravity(Vec3::NEG_Y * 9.81))
        .insert_resource(SubstepCount(config.physics.substep_count))
        .insert_resource(fixed_time_from_config(&config))
        .insert_resource(SubscribeAutoAim(AtomicBool::new(false)))
        .init_resource::<ProjectileCooldown>()
        .add_systems(
            Startup,
            (setup, setup_projectile, capture_cursor_on_startup),
        )
        .add_observer(on_hit)
        .add_observer(on_activate)
        .configure_sets(
            Update,
            (
                GameplaySystems::Input,
                GameplaySystems::GameLogic,
                GameplaySystems::Camera,
                GameplaySystems::Cleanup,
            )
                .chain(),
        )
        .add_systems(
            Update,
            (
                // Input phase
                (
                    clear_controller_input,
                    cursor_capture_controls,
                    sample_keyboard_controller,
                    select_vision_mode,
                    sample_mouse_controller,
                    sample_gamepad_controller,
                    update_auto_aim_subscription,
                    following_controls,
                    switch_slapper_control,
                    reset_vehicle_contact_friction,
                    vehicle_controls.run_if(|mode: Res<CameraMode>| mode.0 != FollowingType::Free),
                    remote_vehicle_controls,
                    gimbal_controls,
                    gimbal_pid_controls.run_if(|enabled: Res<SubscribeAutoAim>| {
                        enabled.load(std::sync::atomic::Ordering::Acquire)
                    }),
                    remote_gimbal_controls,
                )
                    .chain()
                    .in_set(GameplaySystems::Input),
                // GameLogic phase
                (change_appearance, update_help_text).in_set(GameplaySystems::GameLogic),
                // Camera phase
                (
                    freecam_controls.run_if(|mode: Res<CameraMode>| mode.0 == FollowingType::Free),
                    systems::update_camera_follow
                        .run_if(|mode: Res<CameraMode>| mode.0 != FollowingType::Free),
                )
                    .in_set(GameplaySystems::Camera)
                    .before(RenderSystems::Render),
                // Cleanup phase
                (
                    cleanup_projectiles,
                    screenshot_on_f2
                        .run_if(|input: Res<ButtonInput<KeyCode>>| input.just_pressed(KeyCode::F2)),
                    screenshot_saving,
                )
                    .in_set(GameplaySystems::Cleanup),
            ),
        )
        .add_systems(
            PostUpdate,
            update_chassis_observation.after(TransformSystems::Propagate),
        )
        .add_systems(
            PostUpdate,
            projectile_launch
                .after(TransformSystems::Propagate)
                .run_if(controller_shoot_pressed),
        )
        .add_systems(
            PostUpdate,
            dart_launch
                .after(TransformSystems::Propagate)
                .run_if(controller_dart_just_pressed),
        )
        .add_systems(PostUpdate, uav_launch.after(TransformSystems::Propagate))
        .add_systems(FixedUpdate, projectile_aerodynamics);

    if config.debug.diagnostics {
        app.add_plugins((
            FrameTimeDiagnosticsPlugin::default(),
            LogDiagnosticsPlugin::default(),
        ));
    }

    #[cfg(feature = "ros2")]
    {
        app.add_plugins(ROS2Plugin::default());
        info!("ROS2 integration enabled");
    }
    #[cfg(not(feature = "ros2"))]
    {
        info!("ROS2 integration disabled");
    }

    #[cfg(feature = "talos")]
    {
        if should_enable_talos_plugin(&app) {
            app.add_plugins(TalosPlugin::default());
            info!("talos integration enabled");
        } else {
            info!(
                "talos integration skipped: ROS2 capture already active \
                 (set DAEDALUS_FORCE_TALOS_CAPTURE=1 to override)"
            );
        }
    }

    // On a small reserved CPU set, dispatching every short ECS system to workers costs more
    // than running it in order. Parallel GPU submission and asynchronous readback stay enabled.
    if std::env::var("DAEDALUS_SERIAL_SCHEDULES").as_deref() == Ok("1") {
        for label in [
            First.intern(),
            PreUpdate.intern(),
            Update.intern(),
            PostUpdate.intern(),
            Last.intern(),
            FixedFirst.intern(),
            FixedPreUpdate.intern(),
            FixedUpdate.intern(),
            FixedPostUpdate.intern(),
            FixedLast.intern(),
        ] {
            app.edit_schedule(label, |schedule| {
                schedule.set_executor(SingleThreadedExecutor::new());
            });
        }
    }

    app.run();
}
