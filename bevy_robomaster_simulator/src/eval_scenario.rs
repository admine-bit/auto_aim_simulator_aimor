//! Optional deterministic scenario & occlusion driver for RMUC 2027 auto-aim evaluation.
//!
//! Strictly gated by `DAEDALUS_EVAL_SCENARIO_SPEC`. When unset, this plugin is a complete no-op.
//! Drives only scenario geometry (target/ego chassis trajectories and physical occluders);
//! never feeds ground truth to vision and never alters projectile physics or hit validity.

use avian3d::prelude::*;
use bevy::app::AppExit;
use bevy::prelude::*;
use serde::Deserialize;
use std::f32::consts::PI;

use crate::components::{
    ActiveSlapper, Controlled, GameLayer, Infantry, InfantryGimbal, SlapperInfantry,
};
use crate::robomaster::outpost::rotation::RotationMode;
use crate::robomaster::outpost::update::Outpost;
use crate::robomaster::outpost::update::OutpostRotationMode;
use crate::robomaster::prelude::{ArmorLabel, Team};

const ROBOT_BOTTOM_OFFSET_M: f32 = 0.231298; // cylinder center -0.115649, height 0.231298
const RAMP_S: f32 = 0.25; // smooth acceleration/deceleration ramp at turn points
const STRAFE_HALF_RANGE_M: f32 = 3.0; // target ping-pong lane
const EGO_STRAFE_HALF_RANGE_M: f32 = 2.5; // realistic ego lateral oscillation half-range
const EGO_RADIAL_HALF_RANGE_M: f32 = 1.0; // realistic ego fore-aft oscillation half-range
pub const STANDARD_TEST_DISTANCES_M: [f32; 6] = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
pub const LONG_FOCAL_TEST_DISTANCES_M: [f32; 7] = [7.0, 8.0, 9.0, 10.0, 11.0, 13.0, 15.0];
pub const MAX_STANDARD_DISTANCE_M: f32 = 15.0;

/// Compute arena slab and backdrop geometry covering short-focal 2–8 m and dual-lens up to 15 m.
pub fn eval_arena_bounds(distance_m: f32) -> (f32, f32, f32) {
    let max_d = distance_m.max(MAX_STANDARD_DISTANCE_M);
    let backdrop_z = -(max_d + 4.0);
    let floor_depth = (max_d + 16.0).max(24.0);
    let floor_center_z = 4.0 - floor_depth * 0.5;
    (floor_depth, floor_center_z, backdrop_z)
}

#[derive(Debug, Clone, Deserialize)]
pub struct EvalScenarioSpec {
    #[serde(default = "default_session")]
    pub session_id: String,
    #[serde(default = "default_template")]
    pub template_id: String,
    #[serde(default = "default_subcase")]
    pub subcase_id: String,
    #[serde(default = "default_warmup")]
    pub warmup_s: f32,
    #[serde(default = "default_duration")]
    pub duration_s: f32,
    #[serde(default = "default_tail")]
    pub tail_s: f32,
    #[serde(default = "default_distance")]
    pub distance_m: f32,
    #[serde(default = "default_edge")]
    pub edge: String,
    #[serde(default)]
    pub dz_m: f32,
    #[serde(default)]
    pub pretrack: bool,
    /// "infantry" (default) or "outpost" (Blue Outpost rotating armor target).
    #[serde(default = "default_target_kind")]
    pub target_kind: String,
    /// Optional outpost rotation mode: "forward" | "stopped" | "reverse".
    pub outpost_rotation: Option<String>,
    #[serde(default)]
    pub strafe_mps: f32,
    #[serde(default)]
    pub radial_mps: f32,
    #[serde(default)]
    pub spin_rad_s: f32,
    pub turn_time_s: Option<f32>,
    pub turn_action: Option<String>,
    pub mode: Option<String>,
    #[serde(default = "default_dither_deg")]
    pub dither_deg: f32,
    pub approach_dir: Option<String>,
    pub target_strafe_mps: Option<f32>,
    #[serde(default)]
    pub ego_strafe_mps: f32,
    #[serde(default)]
    pub ego_radial_mps: f32,
    /// Optional full-cycle fore-aft travel in meters (e.g. 6.0 -> 8m -> 2m -> 8m over `duration_s`).
    pub ego_radial_cycle_m: Option<f32>,
    #[serde(default)]
    pub ego_spin_rad_s: f32,
    /// Enable realistic chassis suspension squat/roll, wheel micro-vibration, and spin ripple when ego moves.
    #[serde(default = "default_true")]
    pub ego_realistic_disturbance: bool,
    pub expose_duration_s: Option<f32>,
    pub occlude_start_s: Option<f32>,
    pub occlude_end_s: Option<f32>,
    pub occlude_type: Option<String>,
    #[serde(default = "default_arena_x")]
    pub arena_x: f32,
    #[serde(default = "default_arena_y")]
    pub arena_y: f32,
    #[serde(default = "default_fov")]
    pub fov_deg: f32,
    #[serde(default = "default_aspect")]
    pub aspect: f32,
    #[serde(default = "default_true")]
    pub auto_exit: bool,
    // RMUC 2027 17 mm ammo & heat-lock referee (active only during eval scenarios)
    #[serde(default = "default_ammo_budget")]
    pub ammo_budget: u32,
    #[serde(default = "default_heat_per_shot")]
    pub heat_per_shot_tenths: i64, // 10.0 -> 100
    #[serde(default = "default_heat_limit_q0")]
    pub heat_limit_q0_tenths: i64, // 40.0 -> 400
    #[serde(default = "default_cool_step")]
    pub cool_step_tenths: i64, // 1.2 -> 12
    #[serde(default = "default_heat_limit_q2")]
    pub heat_limit_q2_tenths: i64, // 140.0 -> 1400
    #[serde(default = "default_true")]
    pub permanent_lock_inclusive: bool,
}

fn default_session() -> String { "eval".to_string() }
fn default_template() -> String { "A01".to_string() }
fn default_subcase() -> String { "A01_center_5m".to_string() }
fn default_warmup() -> f32 { 3.0 }
fn default_duration() -> f32 { 15.0 }
fn default_tail() -> f32 { 2.5 }
fn default_distance() -> f32 { 5.0 }
fn default_edge() -> String { "center".to_string() }
fn default_target_kind() -> String { "infantry".to_string() }
fn default_dither_deg() -> f32 { 5.0 }
fn default_arena_x() -> f32 { 40.0 }
fn default_arena_y() -> f32 { 0.0 }
fn default_fov() -> f32 { 45.0 }
fn default_aspect() -> f32 { 1440.0 / 1080.0 }
fn default_true() -> bool { true }
fn default_ammo_budget() -> u32 { 40 }
fn default_heat_per_shot() -> i64 { 100 }
fn default_heat_limit_q0() -> i64 { 400 }
fn default_cool_step() -> i64 { 12 }
fn default_heat_limit_q2() -> i64 { 1400 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalPhase {
    WaitingScene,
    Warmup,
    Scoring,
    Tail,
    Done,
}

#[derive(Resource)]
pub struct EvalScenarioState {
    spec: EvalScenarioSpec,
    phase: EvalPhase,
    start_s: f64,
    target_entity: Option<Entity>,
    target_id: String,
    ego_entity: Option<Entity>,
    ego_id: String,
    occluder_entity: Option<Entity>,
    base_target_x: f32,
    base_target_z: f32,
    emitted_turn: bool,
    emitted_occlude: bool,
    emitted_reappear: bool,
    emitted_window_end: bool,
    last_sample_s: f64,
    // Exact integer-tenth RMUC 2027 heat/ammo state relative to exposure_start_ns
    exposure_start_ns: Option<u128>,
    ammo_used: u32,
    heat_tenths: i64,
    next_cool_rel_ns: u128,
    temp_locked: bool,
    perm_locked: bool,
    /// Last applied chassis yaw so gimbal counter-rotates and stays world-yaw stabilized
    /// whether locked onto a target or idle (no target detected).
    last_ego_yaw: f32,
    outpost_mode_active: bool,
    outpost_ego_origin: Vec3,
    outpost_world_pos: Vec3,
}

impl EvalScenarioState {
    fn from_spec(spec: EvalScenarioSpec) -> Self {
        let half_fov_v = (spec.fov_deg * 0.5).to_radians();
        let half_w = spec.distance_m * half_fov_v.tan() * spec.aspect;
        let base_target_x = match spec.edge.as_str() {
            "left_10pct" => -0.8 * half_w,
            "right_90pct" => 0.8 * half_w,
            _ => 0.0,
        };
        let base_target_z = -spec.distance_m;
        Self {
            spec,
            phase: EvalPhase::WaitingScene,
            start_s: 0.0,
            target_entity: None,
            target_id: String::new(),
            ego_entity: None,
            ego_id: String::new(),
            occluder_entity: None,
            base_target_x,
            base_target_z,
            emitted_turn: false,
            emitted_occlude: false,
            emitted_reappear: false,
            emitted_window_end: false,
            last_sample_s: -1.0,
            exposure_start_ns: None,
            ammo_used: 0,
            heat_tenths: 0,
            next_cool_rel_ns: 100_000_000,
            temp_locked: false,
            perm_locked: false,
            last_ego_yaw: 0.0,
            outpost_mode_active: false,
            outpost_ego_origin: Vec3::ZERO,
            outpost_world_pos: Vec3::ZERO,
        }
    }
}

pub fn spec_active() -> bool {
    std::env::var_os("DAEDALUS_EVAL_SCENARIO_SPEC").is_some()
}

fn advance_eval_cooling(state: &mut EvalScenarioState, rel_ns: u128) {
    while state.next_cool_rel_ns <= rel_ns {
        if state.heat_tenths > 0 {
            state.heat_tenths = (state.heat_tenths - state.spec.cool_step_tenths).max(0);
        }
        if state.temp_locked && !state.perm_locked && state.heat_tenths == 0 {
            state.temp_locked = false;
        }
        state.next_cool_rel_ns += 100_000_000;
    }
}

/// Gate launches during warmup, settlement tail, ammo exhaustion, and heat lock (§2.1, §3.1).
pub fn launch_gate_reason(world: &mut World) -> Option<&'static str> {
    let now_ns = world.get_resource::<Time<Virtual>>().map(|t| t.elapsed().as_nanos())?;
    let mut state = world.get_resource_mut::<EvalScenarioState>()?;
    match state.phase {
        EvalPhase::WaitingScene | EvalPhase::Warmup => return Some("eval_warmup_gate"),
        EvalPhase::Scoring => {}
        EvalPhase::Tail | EvalPhase::Done => return Some("eval_tail_gate"),
    }
    if let Some(t0) = state.exposure_start_ns {
        advance_eval_cooling(&mut state, now_ns.saturating_sub(t0));
    }
    if state.perm_locked {
        return Some("heat_permanent_lock");
    }
    if state.temp_locked {
        return Some("heat_temp_lock");
    }
    if state.ammo_used >= state.spec.ammo_budget {
        return Some("ammo_exhausted");
    }
    None
}

/// Commit ammo, heat, and lock state immediately after a projectile spawns.
pub fn commit_spawned_shot(world: &mut World) {
    let now_ns = world.get_resource::<Time<Virtual>>().map(|t| t.elapsed().as_nanos());
    let Some(mut state) = world.get_resource_mut::<EvalScenarioState>() else {
        return;
    };
    if let (Some(now), Some(t0)) = (now_ns, state.exposure_start_ns) {
        advance_eval_cooling(&mut state, now.saturating_sub(t0));
    }
    state.ammo_used += 1;
    state.heat_tenths += state.spec.heat_per_shot_tenths;
    let is_perm = if state.spec.permanent_lock_inclusive {
        state.heat_tenths >= state.spec.heat_limit_q2_tenths
    } else {
        state.heat_tenths > state.spec.heat_limit_q2_tenths
    };
    if is_perm {
        state.perm_locked = true;
        state.temp_locked = false;
    } else if state.heat_tenths > state.spec.heat_limit_q0_tenths {
        state.temp_locked = true;
    }
}

fn integrate_vel_with_turn(
    t: f32,
    v0: f32,
    turn_t: Option<f32>,
    action: Option<&str>,
    stop_or_rev_mode: &str,
) -> (f32, f32) {
    if v0.abs() < 1e-6 {
        return (0.0, 0.0);
    }
    let Some(tt) = turn_t else {
        return (v0 * t, v0);
    };
    if t <= tt {
        return (v0 * t, v0);
    }
    let dt = t - tt;
    let x0 = v0 * tt;
    let matches_action = action.map_or(false, |a| a == stop_or_rev_mode || (stop_or_rev_mode == "stop" && a == "stop"));
    if !matches_action {
        return (v0 * t, v0);
    }
    if stop_or_rev_mode == "stop" {
        if dt < RAMP_S {
            let v = v0 * (1.0 - dt / RAMP_S);
            (x0 + 0.5 * (v0 + v) * dt, v)
        } else {
            (x0 + 0.5 * v0 * RAMP_S, 0.0)
        }
    } else {
        // smooth reverse from +v0 to -v0 over 2*RAMP_S
        let rev_dur = 2.0 * RAMP_S;
        if dt < rev_dur {
            let frac = dt / rev_dur;
            let v = v0 * (1.0 - 2.0 * frac);
            (x0 + 0.5 * (v0 + v) * dt, v)
        } else {
            let rem = dt - rev_dur;
            (x0 - v0 * rem, -v0)
        }
    }
}

fn ping_pong_strafe(t: f32, v0: f32, half_range: f32) -> (f32, f32) {
    if v0.abs() < 1e-6 || half_range <= 0.0 {
        return (0.0, 0.0);
    }
    let period = 4.0 * half_range / v0.abs();
    let phase = t.rem_euclid(period);
    let q = period * 0.25;
    let sign = v0.signum();
    if phase < q {
        (sign * v0.abs() * phase, v0)
    } else if phase < 3.0 * q {
        (sign * (half_range - v0.abs() * (phase - q)), -v0)
    } else {
        (sign * (-half_range + v0.abs() * (phase - 3.0 * q)), v0)
    }
}

fn target_kinematics(spec: &EvalScenarioSpec, base_x: f32, base_z: f32, t_win: f32) -> (Vec3, f32, Vec3, f32) {
    let vs = spec.target_strafe_mps.unwrap_or(spec.strafe_mps);
    let action = spec.turn_action.as_deref();
    let strafe_mode = match action {
        Some("stop") => "stop",
        Some("reverse") | Some("reverse_strafe") => "reverse",
        _ => "",
    };
    let (dx, vx) = if strafe_mode.is_empty() && spec.turn_time_s.is_none() {
        // Long-window rounds oscillate smoothly within ±3 m so target stays observable & engaged
        ping_pong_strafe(t_win.max(0.0), vs, STRAFE_HALF_RANGE_M)
    } else {
        integrate_vel_with_turn(
            t_win.max(0.0),
            vs,
            spec.turn_time_s,
            if !strafe_mode.is_empty() { Some(strafe_mode) } else { None },
            strafe_mode,
        )
    };
    let dz = spec.radial_mps * t_win.max(0.0);
    let vz = spec.radial_mps;

    let (yaw, wyaw) = if spec.mode.as_deref() == Some("seam_dither") {
        // C03: hover around 45-degree seam where two adjacent armors face the camera equally
        let amp = spec.dither_deg.to_radians();
        let omega = 2.0 * PI * 0.5;
        let t = t_win.max(0.0);
        (PI * 0.25 + amp * (omega * t).sin(), amp * omega * (omega * t).cos())
    } else if let Some(dir) = spec.approach_dir.as_deref() {
        // C04: rotate from one side of the 45-degree seam to exact 0 rad and stop at turn_time_s
        let stop_t = spec.turn_time_s.unwrap_or(1.5).max(0.1);
        let sign = if dir == "cw" { -1.0 } else { 1.0 };
        let start_yaw = sign * 0.9;
        let t = t_win.max(0.0);
        if t < stop_t {
            let frac = t / stop_t;
            (start_yaw * (1.0 - frac), -start_yaw / stop_t)
        } else {
            (0.0, 0.0)
        }
    } else {
        let spin_mode = if action == Some("reverse_spin") { "reverse_spin" } else { "" };
        integrate_vel_with_turn(
            t_win.max(0.0),
            spec.spin_rad_s,
            spec.turn_time_s,
            if !spin_mode.is_empty() { Some("reverse_spin") } else { None },
            "reverse_spin",
        )
    };

    let y = spec.arena_y + ROBOT_BOTTOM_OFFSET_M + spec.dz_m;
    (Vec3::new(spec.arena_x + base_x + dx, y, base_z + dz), yaw, Vec3::new(vx, 0.0, vz), wyaw)
}

/// Realistic ego chassis kinematics:
/// - Smooth sinusoidal ping-pong translation keeping the robot inside the arena lane (`±2.5 m` lateral, `±1.0 m` radial).
/// - Suspension roll from lateral acceleration (`a_x`) and pitch squat/dive from longitudinal acceleration (`a_z`).
/// - Mecanum roller / floor-seam micro pitch/roll/heave disturbance scaled strictly by motion intensity.
/// - Bearing/torque-ripple yaw-rate wobble during chassis spin (`ego_spin_rad_s != 0`).
/// Completely zero-disturbance when ego is stationary so stationary baselines remain pure.
#[derive(Debug, Clone, Copy)]
pub struct EgoMotionState {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub lin_vel: Vec3,
    pub ang_vel: Vec3,
    pub heave_m: f32,
}

fn ego_kinematics(spec: &EvalScenarioSpec, t_win: f32) -> EgoMotionState {
    let t = t_win.max(0.0);
    let base_y = spec.arena_y + ROBOT_BOTTOM_OFFSET_M;
    let is_moving = spec.ego_strafe_mps.abs() > 1e-6
        || spec.ego_radial_mps.abs() > 1e-6
        || spec.ego_radial_cycle_m.unwrap_or(0.0).abs() > 1e-6
        || spec.ego_spin_rad_s.abs() > 1e-6;

    // 1. Smooth acceleration-limited lateral ping-pong within ±EGO_STRAFE_HALF_RANGE_M
    let (dx, vx, ax) = if spec.ego_strafe_mps.abs() > 1e-6 {
        let dir = spec.ego_strafe_mps.signum();
        let vmax = spec.ego_strafe_mps.abs();
        let omega = vmax / EGO_STRAFE_HALF_RANGE_M;
        let phase = omega * t;
        (
            dir * EGO_STRAFE_HALF_RANGE_M * phase.sin(),
            dir * vmax * phase.cos(),
            -dir * vmax * omega * phase.sin(),
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    // 2. Radial motion: explicit full cycle (e.g. 8m -> 2m -> 8m over duration_s) or ±1m oscillation
    let (dz, vz, az) = if let Some(cycle_m) = spec.ego_radial_cycle_m.filter(|v| v.abs() > 1e-6) {
        let period = spec.duration_s.max(1.0);
        let omega = 2.0 * PI / period;
        let phase = omega * t;
        // At t=0: z=0 (start distance, e.g. 8m); at t=T/2: z=-cycle_m (2m); at t=T: z=0 (8m)
        let half = 0.5 * cycle_m;
        (
            -half * (1.0 - phase.cos()),
            -half * omega * phase.sin(),
            -half * omega * omega * phase.cos(),
        )
    } else if spec.ego_radial_mps.abs() > 1e-6 {
        let dir = spec.ego_radial_mps.signum();
        let vmax = spec.ego_radial_mps.abs();
        let omega = vmax / EGO_RADIAL_HALF_RANGE_M;
        let phase = omega * t;
        (
            dir * EGO_RADIAL_HALF_RANGE_M * phase.sin(),
            dir * vmax * phase.cos(),
            -dir * vmax * omega * phase.sin(),
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    // 3. Chassis spin with optional bearing / torque-ripple angular velocity wobble
    let realistic = spec.ego_realistic_disturbance && is_moving;
    let (yaw, wyaw) = if spec.ego_spin_rad_s.abs() > 1e-6 {
        let w0 = spec.ego_spin_rad_s;
        if realistic {
            let f1 = 2.0 * PI * 1.3;
            let f2 = 2.0 * PI * 4.7;
            // Exact integral of 1 + 0.045*cos(f1*t) + 0.02*sin(f2*t) so pos/vel stay consistent
            let yaw_t = w0 * (t + 0.045 * (f1 * t).sin() / f1 + 0.02 * (1.0 - (f2 * t).cos()) / f2);
            let wy_t = w0 * (1.0 + 0.045 * (f1 * t).cos() + 0.02 * (f2 * t).sin());
            (yaw_t, wy_t)
        } else {
            (w0 * t, w0)
        }
    } else {
        (0.0, 0.0)
    };

    // 4. Suspension body roll/pitch squat & floor/mecanum micro-vibration
    let (heave_m, vy, pitch, roll, wpitch, wroll) = if realistic {
        let speed = vx.hypot(vz);
        let intensity = (speed / 1.5 + wyaw.abs() / 6.0).clamp(0.0, 1.5);
        // Body-frame acceleration components for roll/pitch squat/dive
        let (sy, cy) = yaw.sin_cos();
        let a_fwd = ax * (-sy) + az * (-cy);
        let a_lat = ax * cy + az * (-sy);
        let susp_pitch = (-a_fwd * 0.025).clamp(-0.045, 0.045);
        let susp_roll = (a_lat * 0.028).clamp(-0.055, 0.055);
        // Multi-harmonic floor-seam + mecanum roller vibration
        let w_h1 = 2.0 * PI * 2.3;
        let w_h2 = 2.0 * PI * 9.7;
        let w_p1 = 2.0 * PI * 1.9;
        let w_p2 = 2.0 * PI * 7.3;
        let w_r1 = 2.0 * PI * 1.6;
        let w_r2 = 2.0 * PI * 8.1;
        let heave = intensity * (0.0045 * (w_h1 * t).sin() + 0.0020 * (w_h2 * t).sin());
        let dvy = intensity * (0.0045 * w_h1 * (w_h1 * t).cos() + 0.0020 * w_h2 * (w_h2 * t).cos());
        let vib_pitch = intensity * (0.0080 * (w_p1 * t + 0.4).sin() + 0.0045 * (w_p2 * t).sin());
        let d_vib_p = intensity * (0.0080 * w_p1 * (w_p1 * t + 0.4).cos() + 0.0045 * w_p2 * (w_p2 * t).cos());
        let vib_roll = intensity * (0.0090 * (w_r1 * t + 1.1).sin() + 0.0040 * (w_r2 * t).sin());
        let d_vib_r = intensity * (0.0090 * w_r1 * (w_r1 * t + 1.1).cos() + 0.0040 * w_r2 * (w_r2 * t).cos());
        (heave, dvy, susp_pitch + vib_pitch, susp_roll + vib_roll, d_vib_p, d_vib_r)
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    EgoMotionState {
        pos: Vec3::new(spec.arena_x + dx, base_y + heave_m, dz),
        yaw,
        pitch,
        roll,
        lin_vel: Vec3::new(vx, vy, vz),
        ang_vel: Vec3::new(wpitch, wyaw, wroll),
        heave_m,
    }
}

fn make_robot_id(entity: Entity, infantry: &Infantry) -> String {
    format!("{:?}_{:?}_{}", infantry.team, infantry.config.armor.label(), entity.to_bits())
        .to_ascii_lowercase()
}

fn step_eval_scenario(
    mut commands: Commands,
    mut state: ResMut<EvalScenarioState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    virtual_time: Res<Time<Virtual>>,
    mut exit_writer: MessageWriter<AppExit>,
    mut vehicles: Query<
        (
            Entity,
            &Infantry,
            &mut Transform,
            &mut LinearVelocity,
            &mut AngularVelocity,
            Option<&Controlled>,
            Option<&SlapperInfantry>,
            Option<&ActiveSlapper>,
        ),
        Without<InfantryGimbal>,
    >,
    mut gimbals: Query<(&mut Transform, &mut InfantryGimbal), (With<Controlled>, Without<Infantry>)>,
    mut occluder_tf: Query<&mut Transform, (With<EvalOccluder>, Without<Infantry>, Without<InfantryGimbal>)>,
    outposts: Query<(Entity, &Outpost, &GlobalTransform)>,
    mut outpost_mode: ResMut<OutpostRotationMode>,
) {
    let now_s = virtual_time.elapsed_secs_f64();
    let sim_ns = virtual_time.elapsed().as_nanos().to_string();

    if state.phase == EvalPhase::WaitingScene {
        let mut ego_ent = None;
        let mut target_ent = None;
        let mut target_id = String::new();
        let mut ego_id = String::new();
        let mut other_ents = Vec::new();
        for (ent, inf, _, _, _, ctrl, slap, active) in &vehicles {
            if ctrl.is_some() {
                ego_ent = Some(ent);
                ego_id = make_robot_id(ent, inf);
            } else if slap.is_some() && active.is_none() && inf.team == Team::Blue && inf.config.armor.label() == ArmorLabel::Three {
                target_ent = Some(ent);
                target_id = make_robot_id(ent, inf);
            } else {
                other_ents.push(ent);
            }
        }
        let (Some(ego), Some(target)) = (ego_ent, target_ent) else {
            return;
        };

        // Outpost mode: place ego directly in front of the real Blue Outpost in the arena map.
        let is_outpost = state.spec.target_kind.eq_ignore_ascii_case("outpost");
        let blue_outpost = if is_outpost {
            let found = outposts
                .iter()
                .find(|(_, op, _)| op.team() == Team::Blue);
            let Some((op_ent, op, op_tf)) = found else {
                return;
            };
            let rot_mode = match state.spec.outpost_rotation.as_deref() {
                Some("stopped") => RotationMode::Stopped,
                Some("reverse") => RotationMode::Reverse,
                _ => RotationMode::Forward,
            };
            outpost_mode.0 = rot_mode;
            let op_pos = op_tf.translation();
            let op_id = format!("{:?}_outpost_{}", op.team(), op_ent.to_bits()).to_ascii_lowercase();
            Some((op_id, op_pos))
        } else {
            None
        };

        // Spawn clean flat arena slab away from main field (y=0 so z_chassis stays ~0), backdrop, and occluder.
        let arena_x = state.spec.arena_x;
        let arena_y = state.spec.arena_y;
        let floor_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.45, 0.45, 0.47),
            perceptual_roughness: 0.95,
            ..default()
        });
        let back_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.18, 0.19, 0.22),
            perceptual_roughness: 0.98,
            ..default()
        });
        let occ_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.25, 0.26, 0.28),
            perceptual_roughness: 0.95,
            ..default()
        });
        let layers = GameLayer::environment_collision_layers();
        let (floor_depth, floor_center_z, backdrop_z) = eval_arena_bounds(state.spec.distance_m);
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::new(30.0, 1.0, floor_depth))),
            MeshMaterial3d(floor_mat),
            Transform::from_xyz(arena_x, arena_y - 0.5, floor_center_z),
            RigidBody::Static,
            Collider::cuboid(30.0, 1.0, floor_depth),
            layers,
        ));
        commands.spawn((
            Mesh3d(meshes.add(Cuboid::new(30.0, 6.0, 0.4))),
            MeshMaterial3d(back_mat),
            Transform::from_xyz(arena_x, arena_y + 2.5, backdrop_z),
            RigidBody::Static,
            Collider::cuboid(30.0, 6.0, 0.4),
            layers,
        ));
        let occ_width = if state.spec.occlude_type.as_deref() == Some("partial") { 0.45 } else { 4.5 };
        let occ = commands
            .spawn((
                EvalOccluder,
                Mesh3d(meshes.add(Cuboid::new(occ_width, 2.5, 0.12))),
                MeshMaterial3d(occ_mat),
                Transform::from_xyz(arena_x, -50.0, -1.0),
                RigidBody::Static,
                Collider::cuboid(occ_width, 2.5, 0.12),
                layers,
            ))
            .id();

        // Hide extra robots (e.g. hero) far below the arena so single-target A-F cases stay pure.
        for ent in other_ents {
            commands.entity(ent).insert(GravityScale(0.0));
            if let Ok((_, _, mut tf, mut lin, mut ang, _, _, _)) = vehicles.get_mut(ent) {
                tf.translation = Vec3::new(arena_x, -40.0, 0.0);
                lin.0 = Vec3::ZERO;
                ang.0 = Vec3::ZERO;
            }
        }
        // Keep chassis heights deterministic without altering projectile gravity/physics.
        commands.entity(ego).insert(GravityScale(0.0));
        commands.entity(target).insert(GravityScale(0.0));

        // Aim player gimbal horizontally level straight forward (-Z).
        // Confirmed from live feedback: local pitch=0 yields gs_pitch=-0.437 rad, +0.437 yielded -0.874 rad,
        // so local pitch=-0.437 rad aligns the barrel/camera level at gs_pitch≈0.0 rad.
        let level_pitch = -0.437_f32;
        for (mut gtf, mut gimbal) in &mut gimbals {
            gimbal.local_yaw = 0.0;
            gimbal.pitch = level_pitch;
            gimbal.pitch_velocity = 0.0;
            gtf.rotation = Quat::from_euler(EulerRot::YXZ, 0.0, level_pitch, 0.0);
        }

        state.ego_entity = Some(ego);
        state.ego_id = ego_id.clone();
        if let Some((op_id, op_pos)) = blue_outpost {
            // Hide infantry target below the arena so vision locks exclusively on the Blue Outpost.
            if let Ok((_, _, mut tf, mut lin, mut ang, _, _, _)) = vehicles.get_mut(target) {
                tf.translation = Vec3::new(arena_x, -40.0, 0.0);
                lin.0 = Vec3::ZERO;
                ang.0 = Vec3::ZERO;
            }
            // Place ego `distance_m` along +Z facing -Z toward the Blue Outpost armor ring (~0.8m height).
            state.outpost_mode_active = true;
            state.outpost_world_pos = op_pos;
            state.outpost_ego_origin = Vec3::new(op_pos.x, op_pos.y + ROBOT_BOTTOM_OFFSET_M, op_pos.z + state.spec.distance_m);
            state.target_entity = None;
            state.target_id = op_id.clone();
            target_id = op_id;
        } else {
            state.outpost_mode_active = false;
            state.target_entity = Some(target);
            state.target_id = target_id.clone();
        }
        state.occluder_entity = Some(occ);
        state.start_s = now_s;
        state.phase = EvalPhase::Warmup;

        crate::fire_trace::emit_scenario(serde_json::json!({
            "event": "scenario_init",
            "session_id": state.spec.session_id,
            "template_id": state.spec.template_id,
            "subcase_id": state.spec.subcase_id,
            "allowed_targets": [target_id],
            "ego_id": ego_id,
            "arena_y": arena_y,
            "sim_ns": sim_ns,
        }));
        info!(
            "[eval-scenario] ready: template={} subcase={} target={} distance={:.2}m",
            state.spec.template_id, state.spec.subcase_id, target_id, state.spec.distance_m
        );
        return;
    }

    let t_scen = (now_s - state.start_s) as f32;
    let warmup = state.spec.warmup_s;
    let duration = state.spec.duration_s;
    let tail = state.spec.tail_s;
    let t_win = t_scen - warmup;

    // Phase transitions
    if state.phase == EvalPhase::Warmup && t_win >= 0.0 {
        state.phase = EvalPhase::Scoring;
        state.exposure_start_ns = Some(virtual_time.elapsed().as_nanos());
        crate::fire_trace::emit_scenario(serde_json::json!({
            "event": "exposure_start",
            "sim_ns": sim_ns,
            "t_s": 0.0,
            "target_id": state.target_id,
            "allowed_targets": [state.target_id],
        }));
    } else if state.phase == EvalPhase::Scoring && t_win >= duration {
        state.phase = EvalPhase::Tail;
        if !state.emitted_window_end {
            state.emitted_window_end = true;
            crate::fire_trace::emit_scenario(serde_json::json!({
                "event": "window_end",
                "sim_ns": sim_ns,
                "t_s": t_win,
            }));
        }
    } else if state.phase == EvalPhase::Tail && t_win >= duration + tail {
        state.phase = EvalPhase::Done;
        crate::fire_trace::emit_scenario(serde_json::json!({
            "event": "scenario_end",
            "sim_ns": sim_ns,
            "t_s": t_win,
        }));
        if state.spec.auto_exit {
            exit_writer.write(AppExit::Success);
        }
        return;
    }

    // Kinematics: when pretrack is enabled with spinning, spin smoothly in place during warmup
    // so the vision EKF completes spinning-target modeling before scoring opens seamlessly at t_win=0.
    let (t_pos, t_yaw, t_lin, t_wyaw) = if state.outpost_mode_active {
        let wy = match outpost_mode.0 {
            RotationMode::Stopped => 0.0,
            RotationMode::Forward => -0.8 * PI,
            RotationMode::Reverse => 0.8 * PI,
        };
        (state.outpost_world_pos, 0.0, Vec3::ZERO, wy)
    } else if state.phase == EvalPhase::Warmup {
        let (pos0, _, _, _) = target_kinematics(&state.spec, state.base_target_x, state.base_target_z, 0.0);
        if state.spec.pretrack && state.spec.spin_rad_s.abs() > 1e-6 {
            let w = state.spec.spin_rad_s;
            (pos0, w * t_win, Vec3::ZERO, w)
        } else {
            (pos0, 0.0, Vec3::ZERO, 0.0)
        }
    } else {
        target_kinematics(&state.spec, state.base_target_x, state.base_target_z, t_win.max(0.0))
    };
    let eval_t = if state.phase == EvalPhase::Warmup { 0.0 } else { t_win.max(0.0) };
    let ego_st = ego_kinematics(&state.spec, eval_t);

    if let Some(target_ent) = state.target_entity {
        if let Ok((_, _, mut tf, mut lin, mut ang, _, _, _)) = vehicles.get_mut(target_ent) {
            tf.translation = t_pos;
            tf.rotation = Quat::from_rotation_y(t_yaw);
            lin.0 = t_lin;
            ang.0 = Vec3::new(0.0, t_wyaw, 0.0);
        }
    }
    if let Some(ego_ent) = state.ego_entity {
        if let Ok((_, _, mut tf, mut lin, mut ang, _, _, _)) = vehicles.get_mut(ego_ent) {
            let e_pos = if state.outpost_mode_active {
                state.outpost_ego_origin + Vec3::new(ego_st.pos.x - state.spec.arena_x, ego_st.heave_m, ego_st.pos.z)
            } else {
                ego_st.pos
            };
            tf.translation = e_pos;
            tf.rotation = Quat::from_euler(EulerRot::YXZ, ego_st.yaw, ego_st.pitch, ego_st.roll);
            lin.0 = ego_st.lin_vel;
            ang.0 = ego_st.ang_vel;
        }
    }
    // World-yaw stabilization: when the chassis spins, counter-rotate the child gimbal by -Δyaw
    // so the gimbal NEVER rotates with the chassis — both when tracking a target and when idle.
    let delta_ego_yaw = ego_st.yaw - state.last_ego_yaw;
    state.last_ego_yaw = ego_st.yaw;
    if delta_ego_yaw.abs() > 1e-7 {
        for (mut gtf, mut gimbal) in &mut gimbals {
            let (cur_yaw, cur_pitch, _) = gtf.rotation.to_euler(EulerRot::YXZ);
            gimbal.local_yaw = cur_yaw - delta_ego_yaw;
            gimbal.pitch = cur_pitch;
            gtf.rotation = Quat::from_euler(EulerRot::YXZ, gimbal.local_yaw, gimbal.pitch, 0.0);
        }
    }

    // Turn event log
    if let Some(tt) = state.spec.turn_time_s {
        if state.phase == EvalPhase::Scoring && t_win >= tt && !state.emitted_turn {
            state.emitted_turn = true;
            crate::fire_trace::emit_scenario(serde_json::json!({
                "event": "turn_start",
                "t_s": t_win,
                "sim_ns": sim_ns,
                "action": state.spec.turn_action,
            }));
        }
    }

    // Physical occluder placement
    let mut occluded = false;
    let mut occ_x = t_pos.x;
    if state.phase == EvalPhase::Warmup && !state.spec.pretrack {
        occluded = true;
    } else if state.phase == EvalPhase::Scoring || state.phase == EvalPhase::Tail {
        if let Some(exp_d) = state.spec.expose_duration_s {
            if t_win >= exp_d {
                occluded = true;
                if !state.emitted_occlude {
                    state.emitted_occlude = true;
                    crate::fire_trace::emit_scenario(serde_json::json!({
                        "event": "occlude_start",
                        "t_s": t_win,
                        "sim_ns": sim_ns,
                        "type": "full_after_expose",
                    }));
                }
            }
        } else if let (Some(os), Some(oe)) = (state.spec.occlude_start_s, state.spec.occlude_end_s) {
            if t_win >= os && t_win < oe {
                occluded = true;
                if state.spec.occlude_type.as_deref() == Some("partial") {
                    occ_x = t_pos.x + 0.16;
                }
                if !state.emitted_occlude {
                    state.emitted_occlude = true;
                    crate::fire_trace::emit_scenario(serde_json::json!({
                        "event": "occlude_start",
                        "t_s": t_win,
                        "sim_ns": sim_ns,
                        "type": state.spec.occlude_type,
                    }));
                }
            } else if t_win >= oe && state.emitted_occlude && !state.emitted_reappear {
                state.emitted_reappear = true;
                crate::fire_trace::emit_scenario(serde_json::json!({
                    "event": "reappear",
                    "t_s": t_win,
                    "sim_ns": sim_ns,
                }));
            }
        }
    }

    if let Some(occ_ent) = state.occluder_entity {
        if let Ok(mut tf) = occluder_tf.get_mut(occ_ent) {
            if occluded {
                tf.translation = Vec3::new(occ_x, state.spec.arena_y + 1.0, t_pos.z + 0.55);
            } else {
                tf.translation = Vec3::new(state.spec.arena_x, -50.0, -1.0);
            }
        }
    }

    // 20 Hz trajectory sample log
    if now_s - state.last_sample_s >= 0.05 {
        state.last_sample_s = now_s;
        crate::fire_trace::emit_scenario(serde_json::json!({
            "event": "scenario_sample",
            "t_s": t_win,
            "sim_ns": sim_ns,
            "phase": format!("{:?}", state.phase),
            "occluded": occluded,
            "target_pos": [t_pos.x, t_pos.y, t_pos.z],
            "target_yaw": t_yaw,
            "target_vx": t_lin.x,
            "target_vyaw": t_wyaw,
            "ego_pos": [ego_st.pos.x, ego_st.pos.y, ego_st.pos.z],
            "ego_yaw": ego_st.yaw,
            "ego_pitch": ego_st.pitch,
            "ego_roll": ego_st.roll,
            "ego_heave_m": ego_st.heave_m,
            "ego_vx": ego_st.lin_vel.x,
            "ego_vz": ego_st.lin_vel.z,
            "ego_vyaw": ego_st.ang_vel.y,
        }));
    }
}

#[derive(Component)]
struct EvalOccluder;

pub struct EvalScenarioPlugin;

impl Plugin for EvalScenarioPlugin {
    fn build(&self, app: &mut App) {
        let Ok(path) = std::env::var("DAEDALUS_EVAL_SCENARIO_SPEC") else {
            return;
        };
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read DAEDALUS_EVAL_SCENARIO_SPEC={path}: {e}"));
        let spec: EvalScenarioSpec = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("invalid JSON in DAEDALUS_EVAL_SCENARIO_SPEC={path}: {e}"));
        info!(
            "[eval-scenario] loaded spec: {} / {} (warmup={}s duration={}s tail={}s)",
            spec.template_id, spec.subcase_id, spec.warmup_s, spec.duration_s, spec.tail_s
        );
        app.insert_resource(EvalScenarioState::from_spec(spec))
            .add_systems(FixedUpdate, step_eval_scenario);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_covers_short_and_dual_lens_distances_up_to_15m() {
        for &d in STANDARD_TEST_DISTANCES_M.iter().chain(LONG_FOCAL_TEST_DISTANCES_M.iter()) {
            let (floor_depth, floor_center_z, backdrop_z) = eval_arena_bounds(d);
            let floor_min_z = floor_center_z - floor_depth * 0.5;
            let floor_max_z = floor_center_z + floor_depth * 0.5;
            assert!(floor_max_z >= 0.0, "ego z=0 must be on floor");
            assert!(floor_min_z <= -MAX_STANDARD_DISTANCE_M - 4.0, "floor must cover 15m + margin");
            assert!(backdrop_z < -MAX_STANDARD_DISTANCE_M - 1.0, "backdrop must stay behind 15m target");
            assert!(-d > backdrop_z + 0.5, "target at {d}m must sit in front of backdrop");
        }
    }

    #[test]
    fn realistic_ego_kinematics_adds_disturbance_only_when_moving() {
        let still: EvalScenarioSpec = serde_json::from_str("{}").unwrap();
        let st0 = ego_kinematics(&still, 2.3);
        assert_eq!(st0.pitch, 0.0);
        assert_eq!(st0.roll, 0.0);
        assert_eq!(st0.heave_m, 0.0);
        assert_eq!(st0.lin_vel, Vec3::ZERO);
        assert_eq!(st0.ang_vel, Vec3::ZERO);

        let moving: EvalScenarioSpec = serde_json::from_str(
            r#"{"ego_strafe_mps": 1.2, "ego_radial_mps": 0.4, "ego_spin_rad_s": -4.0}"#,
        )
        .unwrap();
        let mut max_roll = 0.0_f32;
        let mut max_pitch = 0.0_f32;
        let mut max_heave = 0.0_f32;
        let mut max_dx = 0.0_f32;
        let mut min_wy = f32::INFINITY;
        let mut max_wy = f32::NEG_INFINITY;
        for i in 0..200 {
            let t = i as f32 * 0.075;
            let st = ego_kinematics(&moving, t);
            max_dx = max_dx.max((st.pos.x - moving.arena_x).abs());
            assert!(st.pos.z.abs() <= EGO_RADIAL_HALF_RANGE_M + 1e-4);
            max_roll = max_roll.max(st.roll.abs());
            max_pitch = max_pitch.max(st.pitch.abs());
            max_heave = max_heave.max(st.heave_m.abs());
            min_wy = min_wy.min(st.ang_vel.y);
            max_wy = max_wy.max(st.ang_vel.y);
        }
        assert!(max_dx <= EGO_STRAFE_HALF_RANGE_M + 1e-4);
        assert!(max_roll > 0.005, "expected real suspension/vibration roll");
        assert!(max_pitch > 0.005, "expected real suspension/vibration pitch");
        assert!(max_heave > 0.001, "expected real floor heave");
        assert!(max_wy - min_wy > 0.2, "expected real spin bearing yaw-rate ripple");
    }

    #[test]
    fn ego_radial_cycle_travels_8m_to_2m_and_back_to_8m() {
        let spec: EvalScenarioSpec = serde_json::from_str(
            r#"{"distance_m": 8.0, "duration_s": 15.0, "ego_radial_cycle_m": 6.0, "ego_spin_rad_s": 4.0}"#,
        )
        .unwrap();
        let st_start = ego_kinematics(&spec, 0.0);
        let st_mid = ego_kinematics(&spec, 7.5);
        let st_end = ego_kinematics(&spec, 15.0);
        assert!((st_start.pos.z - 0.0).abs() < 1e-4, "start distance should be 8m");
        assert!((st_mid.pos.z + 6.0).abs() < 1e-4, "mid distance should be 2m (z=-6)");
        assert!((st_end.pos.z - 0.0).abs() < 1e-4, "end distance should return to 8m");
        assert!(st_mid.pitch.abs() > 0.001 || st_start.pitch.abs() > 0.001);
    }

    #[test]
    fn gimbal_counter_yaw_preserves_world_yaw_during_chassis_spin() {
        let mut gimbal_local_yaw = 0.25_f32;
        let mut last_ego_yaw = 0.0_f32;
        let init_world_yaw = last_ego_yaw + gimbal_local_yaw;
        for step in 1..=120 {
            let ego_yaw = step as f32 * 0.05;
            let delta = ego_yaw - last_ego_yaw;
            last_ego_yaw = ego_yaw;
            gimbal_local_yaw -= delta;
            let world_yaw = ego_yaw + gimbal_local_yaw;
            assert!((world_yaw - init_world_yaw).abs() < 1e-5, "step={step} world_yaw={world_yaw}");
        }
    }

    #[test]
    fn target_kinematics_supports_translating_spin_together() {
        let spec: EvalScenarioSpec = serde_json::from_str(
            r#"{"distance_m": 6.0, "strafe_mps": -1.0, "spin_rad_s": -9.0}"#,
        )
        .unwrap();
        let (pos, yaw, lin, wyaw) = target_kinematics(&spec, 0.0, -spec.distance_m, 1.5);
        assert!((pos.x - (spec.arena_x - 1.5)).abs() < 1e-4);
        assert!((pos.z + 6.0).abs() < 1e-4);
        assert!((yaw + 13.5).abs() < 1e-4);
        assert!((lin.x + 1.0).abs() < 1e-4);
        assert!((wyaw + 9.0).abs() < 1e-4);
    }

    #[test]
    fn default_spec_covers_longer_round_duration_and_budget() {
        let spec: EvalScenarioSpec = serde_json::from_str("{}").unwrap();
        assert!(spec.warmup_s >= 3.0);
        assert!(spec.duration_s >= 15.0);
        assert!(spec.ammo_budget >= 40);
    }

    #[test]
    fn ping_pong_strafe_stays_within_arena_lane_on_long_rounds() {
        for i in 0..200 {
            let t = i as f32 * 0.1;
            let (dx, vx) = ping_pong_strafe(t, -1.0, STRAFE_HALF_RANGE_M);
            assert!(dx.abs() <= STRAFE_HALF_RANGE_M + 1e-4, "dx={dx} out of lane at t={t}");
            assert!((vx.abs() - 1.0).abs() < 1e-4);
        }
    }
}
