use bevy::prelude::*;

use crate::components::{Controlled, InfantryChassis, InfantryGimbal, InfantryLaunchOffset};
use crate::config::{GimbalAxisPidConfig, SimulationConfig};
use crate::systems::ControllerState;

const MANUAL_GIMBAL_OVERRIDE_SECONDS: f32 = 0.12;
const TARGET_FILTER_SECONDS: f32 = 0.015;

/// Absolute muzzle-frame aim target produced by an external auto-aim solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GimbalAimTarget {
    pub yaw: f32,
    pub pitch: f32,
}

impl GimbalAimTarget {
    /// Solver commands arrive in degrees with pitch measured from the vertical axis.
    pub fn from_solver_degrees(yaw_deg: f32, pitch_deg: f32) -> Self {
        Self {
            yaw: yaw_deg.to_radians(),
            pitch: (pitch_deg - 90.0).to_radians(),
        }
    }

    fn rotation(self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }
}

/// One independent single-axis PID loop.
#[derive(Clone, Copy, Debug, Default)]
struct AxisPid {
    integral: f32,
    previous_error: f32,
}

impl AxisPid {
    /// Angular rate command (rad/s) for this axis given the current error.
    fn step(&mut self, error: f32, config: &GimbalAxisPidConfig, dt: f32) -> f32 {
        self.integral =
            (self.integral + error * dt).clamp(-config.integral_limit, config.integral_limit);
        let derivative = (error - self.previous_error) / dt;
        self.previous_error = error;

        let rate = error * config.kp + self.integral * config.ki + derivative * config.kd;
        rate.clamp(-config.max_rate, config.max_rate)
    }
}

/// Closed-loop state for tracking a solver target. Its presence on the gimbal *is*
/// the "auto-aim has a target" state: no tracker means no target and no PID output,
/// and a freshly inserted tracker starts from clean integrator/derivative state.
#[derive(Component, Clone, Copy, Debug)]
pub struct GimbalAimTracker {
    target: GimbalAimTarget,
    filtered_target: GimbalAimTarget,
    yaw: AxisPid,
    pitch: AxisPid,
}

impl GimbalAimTracker {
    pub fn new(target: GimbalAimTarget) -> Self {
        Self {
            target,
            filtered_target: target,
            yaw: AxisPid::default(),
            pitch: AxisPid::default(),
        }
    }

    pub fn target(&self) -> GimbalAimTarget {
        self.target
    }

    /// Update the setpoint while keeping the loop state, so a stream of commands
    /// drives one continuous controller instead of restarting every message.
    pub fn retarget(&mut self, target: GimbalAimTarget) {
        self.target = target;
    }

    fn smoothed_target(&mut self, dt: f32) -> GimbalAimTarget {
        // Suppress frame-to-frame solver noise while leaving the motor loop fast enough
        // to follow the rotating rune. Wrap yaw to follow the shortest angular path.
        let alpha = 1.0 - (-dt / TARGET_FILTER_SECONDS).exp();
        self.filtered_target.yaw += wrap_angle(self.target.yaw - self.filtered_target.yaw) * alpha;
        self.filtered_target.pitch += (self.target.pitch - self.filtered_target.pitch) * alpha;
        self.filtered_target
    }
}

fn wrap_angle(angle: f32) -> f32 {
    let wrapped = (angle + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU);
    wrapped - std::f32::consts::PI
}

/// Compare the barrel direction in the gimbal parent's frame. An Euler decomposition of
/// the full muzzle orientation is ambiguous when its X angle crosses -90 degrees (a
/// downward shot): the equivalent rotation can acquire 180 degrees of yaw and roll.
/// The projectile only cares where muzzle +Y points, so ignore that arbitrary roll.
fn tracking_error(
    target_rotation: Quat,
    gimbal_local: Quat,
    gimbal_world: Quat,
    muzzle_world: Quat,
) -> Vec2 {
    let parent_world = gimbal_world * gimbal_local.inverse();
    let world_to_parent = parent_world.inverse();
    let desired = world_to_parent * (target_rotation * Vec3::Y);
    let current = world_to_parent * (muzzle_world * Vec3::Y);
    let angles = |direction: Vec3| {
        (
            (-direction.x).atan2(-direction.z),
            direction.y.atan2(direction.x.hypot(direction.z)),
        )
    };
    let (desired_yaw, desired_pitch) = angles(desired);
    let (current_yaw, current_pitch) = angles(current);

    Vec2::new(
        wrap_angle(desired_yaw - current_yaw),
        wrap_angle(desired_pitch - current_pitch),
    )
}

fn manual_gimbal_override_active(
    controller: &ControllerState,
    elapsed: f32,
    remaining: &mut f32,
) -> bool {
    if controller.controlled.has_gimbal_input() {
        *remaining = MANUAL_GIMBAL_OVERRIDE_SECONDS;
        return true;
    }
    if *remaining > 0.0 {
        *remaining = (*remaining - elapsed.max(0.0)).max(0.0);
        return true;
    }
    false
}

/// Replaces the direct pose snap that auto-aim used to apply: the solver target is
/// tracked by a rate-limited PID loop so the gimbal moves like an actuated axis.
pub fn gimbal_pid_controls(
    time: Res<Time>,
    config: Res<SimulationConfig>,
    controller: Res<ControllerState>,
    mut manual_override_remaining: Local<f32>,
    gimbal: Option<
        Single<
            (
                &mut Transform,
                &GlobalTransform,
                &mut InfantryGimbal,
                &mut GimbalAimTracker,
            ),
            (
                With<Controlled>,
                Without<InfantryChassis>,
                Without<InfantryLaunchOffset>,
            ),
        >,
    >,
    muzzle: Option<Single<&GlobalTransform, (With<InfantryLaunchOffset>, With<Controlled>)>>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }

    // Keep the subscription alive while giving live mouse/stick input priority. A short grace
    // period bridges the gaps between mouse reports when rendering faster than the mouse poll rate.
    if manual_gimbal_override_active(&controller, dt, &mut manual_override_remaining) {
        return;
    }

    let (Some(gimbal), Some(muzzle)) = (gimbal, muzzle) else {
        return;
    };

    let (mut gimbal_transform, gimbal_global, mut gimbal_data, mut tracker) = gimbal.into_inner();

    // Error is measured on the muzzle, so chassis motion shows up as tracking error
    // instead of being cancelled out by a one-shot correction.
    let error = tracking_error(
        // Calibration is already part of the external planner's runtime configuration.
        // Adding it here again would keep measured pose away from the fire-gate reference.
        tracker.smoothed_target(dt).rotation(),
        gimbal_transform.rotation,
        gimbal_global.rotation(),
        muzzle.rotation(),
    );
    let (yaw_error, pitch_error) = (error.x, error.y);
    let pid = &config.vehicle.gimbal_pid;
    let yaw_rate = tracker.yaw.step(yaw_error, &pid.yaw, dt);
    let pitch_rate = tracker.pitch.step(pitch_error, &pid.pitch, dt);

    (gimbal_data.local_yaw, gimbal_data.pitch, _) =
        gimbal_transform.rotation.to_euler(EulerRot::YXZ);
    let previous_pitch = gimbal_data.pitch;
    gimbal_data.local_yaw += yaw_rate * dt;
    gimbal_data.pitch = (gimbal_data.pitch + pitch_rate * dt).clamp(
        -config.vehicle.gimbal_pitch_limit,
        config.vehicle.gimbal_pitch_limit,
    );
    // Observe executed travel, rather than publishing the pre-limit PID request.
    gimbal_data.pitch_velocity = (gimbal_data.pitch - previous_pitch) / dt;

    gimbal_transform.rotation =
        Quat::from_euler(EulerRot::YXZ, gimbal_data.local_yaw, gimbal_data.pitch, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GimbalOffsetConfig;

    fn gimbal_app(target: GimbalAimTarget, parent: Quat) -> (App, Entity, Entity) {
        let mut app = App::new();
        let mut time = Time::<()>::default();
        time.advance_by(std::time::Duration::from_millis(10));
        let config: SimulationConfig = toml::from_str(include_str!("../../config.toml")).unwrap();
        app.insert_resource(time)
            .insert_resource(config)
            .init_resource::<ControllerState>()
            .add_systems(Update, gimbal_pid_controls);
        let gimbal = app
            .world_mut()
            .spawn((
                Controlled,
                InfantryGimbal::default(),
                GimbalAimTracker::new(target),
                Transform::IDENTITY,
                GlobalTransform::from(Transform::from_rotation(parent)),
            ))
            .id();
        let muzzle = app
            .world_mut()
            .spawn((Controlled, InfantryLaunchOffset, GlobalTransform::IDENTITY))
            .id();
        (app, gimbal, muzzle)
    }

    fn drive_gimbal(
        app: &mut App,
        gimbal: Entity,
        muzzle: Entity,
        parent: Quat,
        steps: usize,
    ) -> Vec3 {
        let mount = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        for _ in 0..steps {
            let local = app.world().get::<Transform>(gimbal).unwrap().rotation;
            app.world_mut()
                .entity_mut(gimbal)
                .insert(GlobalTransform::from(Transform::from_rotation(
                    parent * local,
                )));
            app.world_mut()
                .entity_mut(muzzle)
                .insert(GlobalTransform::from(Transform::from_rotation(
                    parent * local * mount,
                )));
            app.update();
        }
        parent * app.world().get::<Transform>(gimbal).unwrap().rotation * mount * Vec3::Y
    }

    #[test]
    fn feedback_pitch_rate_observes_executed_limit_and_clears_on_idle_ticks() {
        let raw = GimbalAimTarget::from_solver_degrees(0.0, 20.0);
        let (mut app, gimbal, muzzle) = gimbal_app(raw, Quat::IDENTITY);
        app.add_systems(
            Update,
            crate::systems::gimbal_controls.before(gimbal_pid_controls),
        );
        app.world_mut()
            .resource_mut::<SimulationConfig>()
            .vehicle
            .gimbal_pitch_limit = 0.001;
        drive_gimbal(&mut app, gimbal, muzzle, Quat::IDENTITY, 1);
        let state = app.world().get::<InfantryGimbal>(gimbal).unwrap();
        assert!((state.pitch_velocity - state.pitch / 0.01).abs() < 1e-6);
        assert!(state.pitch_velocity > 0.0);
        drive_gimbal(&mut app, gimbal, muzzle, Quat::IDENTITY, 1);
        assert_eq!(
            app.world().get::<InfantryGimbal>(gimbal).unwrap().pitch_velocity,
            0.0,
        );

        // A manually executed downward move owns the feedback during manual override.
        app.world_mut()
            .resource_mut::<ControllerState>()
            .controlled
            .gimbal_delta.y = -0.0005;
        drive_gimbal(&mut app, gimbal, muzzle, Quat::IDENTITY, 1);
        assert!(
            (app.world().get::<InfantryGimbal>(gimbal).unwrap().pitch_velocity + 0.05).abs() < 1e-5,
        );
        app.world_mut().resource_mut::<ControllerState>().reset_frame();
        app.world_mut().entity_mut(gimbal).remove::<GimbalAimTracker>();
        drive_gimbal(&mut app, gimbal, muzzle, Quat::IDENTITY, 1);
        assert_eq!(
            app.world().get::<InfantryGimbal>(gimbal).unwrap().pitch_velocity,
            0.0,
        );
    }

    #[test]
    fn production_pid_does_not_apply_runtime_calibration_twice() {
        for parent in [Quat::IDENTITY, Quat::from_rotation_y(2.8)] {
            let raw = GimbalAimTarget::from_solver_degrees(179.0, 0.0);
            let (mut app, gimbal, muzzle) = gimbal_app(raw, parent);
            for offset in [
                GimbalOffsetConfig {
                    yaw_deg: 2.0,
                    pitch_deg: 3.0,
                },
                GimbalOffsetConfig {
                    yaw_deg: -2.0,
                    pitch_deg: -3.0,
                },
                GimbalOffsetConfig::default(),
            ] {
                app.world_mut()
                    .resource_mut::<SimulationConfig>()
                    .vehicle
                    .gimbal_offset = offset;
                let actual = drive_gimbal(&mut app, gimbal, muzzle, parent, 300);
                // The generated vision config already applies calibration to the command.
                // A second actuator offset leaves a permanent error in the vision fire gate.
                let expected = raw.rotation() * Vec3::Y;
                assert!(
                    (actual - expected).length() < 1e-4,
                    "actual={actual:?} expected={expected:?}"
                );
                let tracker = app.world().get::<GimbalAimTracker>(gimbal).unwrap();
                assert_eq!(tracker.target(), raw);
                assert_eq!(tracker.filtered_target, raw);
            }
        }
    }

    #[test]
    fn production_pid_offsets_keep_pitch_limits_and_manual_priority() {
        let raw = GimbalAimTarget::from_solver_degrees(0.0, 20.0);
        let (mut app, gimbal, muzzle) = gimbal_app(raw, Quat::IDENTITY);
        {
            let mut config = app.world_mut().resource_mut::<SimulationConfig>();
            config.vehicle.gimbal_offset = GimbalOffsetConfig {
                yaw_deg: 2.0,
                pitch_deg: 20.0,
            };
            config.vehicle.gimbal_pitch_limit = 0.1;
        }
        drive_gimbal(&mut app, gimbal, muzzle, Quat::IDENTITY, 100);
        assert!((app.world().get::<InfantryGimbal>(gimbal).unwrap().pitch - 0.1).abs() < 1e-6);

        app.world_mut()
            .resource_mut::<ControllerState>()
            .controlled
            .gimbal_delta = Vec2::X;
        let before = *app.world().get::<Transform>(gimbal).unwrap();
        app.world_mut()
            .resource_mut::<SimulationConfig>()
            .vehicle
            .gimbal_offset
            .yaw_deg = -2.0;
        drive_gimbal(&mut app, gimbal, muzzle, Quat::IDENTITY, 5);
        assert_eq!(*app.world().get::<Transform>(gimbal).unwrap(), before);
        app.world_mut()
            .resource_mut::<ControllerState>()
            .reset_frame();
        app.world_mut()
            .entity_mut(gimbal)
            .remove::<GimbalAimTracker>();
        drive_gimbal(&mut app, gimbal, muzzle, Quat::IDENTITY, 20);
        assert_eq!(*app.world().get::<Transform>(gimbal).unwrap(), before);
    }

    fn axis(kp: f32, max_rate: f32) -> GimbalAxisPidConfig {
        GimbalAxisPidConfig {
            kp,
            ki: 0.0,
            kd: 0.0,
            integral_limit: 1.0,
            max_rate,
        }
    }

    #[test]
    fn proportional_rate_follows_error_sign_and_magnitude() {
        let mut pid = AxisPid::default();

        assert!((pid.step(0.2, &axis(10.0, 20.0), 0.01) - 2.0).abs() < 1e-5);
        assert!((pid.step(-0.1, &axis(10.0, 20.0), 0.01) + 1.0).abs() < 1e-5);
    }

    #[test]
    fn each_axis_uses_its_own_gains_and_rate_limit() {
        let mut tracker = GimbalAimTracker::new(GimbalAimTarget {
            yaw: 0.0,
            pitch: 0.0,
        });
        let yaw_config = axis(10.0, 20.0);
        let pitch_config = axis(4.0, 1.0);

        let yaw_rate = tracker.yaw.step(0.5, &yaw_config, 0.01);
        let pitch_rate = tracker.pitch.step(0.5, &pitch_config, 0.01);

        assert!((yaw_rate - 5.0).abs() < 1e-5);
        assert_eq!(pitch_rate, 1.0);
    }

    #[test]
    fn manual_gimbal_input_temporarily_overrides_auto_aim_pid() {
        let mut controller = ControllerState::default();
        let mut remaining = 0.0;
        assert!(!manual_gimbal_override_active(
            &controller,
            0.01,
            &mut remaining
        ));

        controller.controlled.gimbal_delta = Vec2::new(0.01, 0.0);
        assert!(manual_gimbal_override_active(
            &controller,
            0.01,
            &mut remaining
        ));
        assert_eq!(remaining, MANUAL_GIMBAL_OVERRIDE_SECONDS);

        controller.reset_frame();
        assert!(manual_gimbal_override_active(
            &controller,
            0.05,
            &mut remaining
        ));
        assert!(remaining > 0.0);

        assert!(manual_gimbal_override_active(
            &controller,
            MANUAL_GIMBAL_OVERRIDE_SECONDS,
            &mut remaining
        ));
        assert_eq!(remaining, 0.0);
        assert!(!manual_gimbal_override_active(
            &controller,
            0.01,
            &mut remaining
        ));
    }

    #[test]
    fn axis_loop_state_is_not_shared_between_yaw_and_pitch() {
        let mut tracker = GimbalAimTracker::new(GimbalAimTarget {
            yaw: 0.0,
            pitch: 0.0,
        });
        let config = axis(0.0, 20.0);

        tracker.yaw.step(1.0, &config, 0.5);

        assert_eq!(tracker.yaw.integral, 0.5);
        assert_eq!(tracker.pitch.integral, 0.0);
        assert_eq!(tracker.pitch.previous_error, 0.0);
    }

    #[test]
    fn integral_term_is_bounded_against_windup() {
        let mut config = axis(0.0, 20.0);
        config.ki = 1.0;
        let mut pid = AxisPid::default();

        for _ in 0..1000 {
            pid.step(1.0, &config, 0.01);
        }

        assert_eq!(pid.integral, config.integral_limit);
    }

    #[test]
    fn retarget_keeps_loop_state_so_command_stream_is_continuous() {
        let mut tracker = GimbalAimTracker::new(GimbalAimTarget {
            yaw: 0.0,
            pitch: 0.0,
        });
        tracker.yaw.step(0.1, &axis(10.0, 20.0), 0.01);
        let integral = tracker.yaw.integral;

        tracker.retarget(GimbalAimTarget {
            yaw: 0.5,
            pitch: 0.1,
        });

        assert_eq!(tracker.yaw.integral, integral);
        assert_eq!(tracker.target().yaw, 0.5);
    }

    #[test]
    fn target_filter_tracks_fast_without_turning_the_long_way_at_yaw_wrap() {
        let mut tracker = GimbalAimTracker::new(GimbalAimTarget {
            yaw: 179.0_f32.to_radians(),
            pitch: 0.0,
        });
        tracker.retarget(GimbalAimTarget {
            yaw: -179.0_f32.to_radians(),
            pitch: 0.2,
        });
        let first = tracker.smoothed_target(0.01);
        assert!(first.yaw > 179.0_f32.to_radians());
        assert!(first.pitch > 0.0 && first.pitch < 0.2);
        for _ in 0..30 {
            tracker.smoothed_target(0.01);
        }
        assert!(wrap_angle(tracker.filtered_target.yaw - tracker.target().yaw).abs() < 0.001);
        assert!((tracker.filtered_target.pitch - 0.2).abs() < 0.001);
    }

    #[test]
    fn error_points_the_same_way_as_the_local_angles_on_a_bare_gimbal() {
        let mount = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let target = Quat::from_euler(EulerRot::YXZ, 0.3, -0.2, 0.0) * mount;
        let error = tracking_error(target, Quat::IDENTITY, Quat::IDENTITY, mount);

        assert!((error.x - 0.3).abs() < 1e-5);
        assert!((error.y + 0.2).abs() < 1e-5);
    }

    /// A downward shot has a muzzle X angle below -90 degrees. The barrel direction
    /// must still yield the short yaw path and a negative local pitch correction.
    #[test]
    fn downward_target_does_not_flip_yaw() {
        let mount = Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let target = Quat::from_euler(EulerRot::YXZ, -0.3, -1.75, 0.0);
        let error = tracking_error(target, Quat::IDENTITY, Quat::IDENTITY, mount);

        assert!((error.x + 0.3).abs() < 1e-5, "yaw error was {}", error.x);
        assert!(
            (error.y + 0.17920367).abs() < 1e-5,
            "pitch error was {}",
            error.y
        );
    }

    #[test]
    fn closed_loop_converges_through_a_mount_offset_and_chassis_yaw() {
        let chassis = Quat::from_rotation_y(2.8);
        let mount = Quat::from_euler(EulerRot::YXZ, 0.04, -1.52, 0.015);
        let goal = Quat::from_euler(EulerRot::YXZ, 0.3, -0.2, 0.0);
        let target = chassis * goal * mount;

        let mut tracker = GimbalAimTracker::new(GimbalAimTarget {
            yaw: 0.0,
            pitch: 0.0,
        });
        let yaw_config = axis(10.0, 20.0);
        let pitch_config = axis(6.0, 20.0);
        let mut local = Quat::IDENTITY;
        let dt = 1.0 / 120.0;

        for _ in 0..600 {
            let gimbal_world = chassis * local;
            let error = tracking_error(target, local, gimbal_world, gimbal_world * mount);
            let (mut yaw, mut pitch, _) = local.to_euler(EulerRot::YXZ);
            yaw += tracker.yaw.step(error.x, &yaw_config, dt) * dt;
            pitch += tracker.pitch.step(error.y, &pitch_config, dt) * dt;
            local = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
        }

        let (yaw, pitch, _) = local.to_euler(EulerRot::YXZ);
        assert!((yaw - 0.3).abs() < 1e-3, "yaw settled at {yaw}");
        assert!((pitch + 0.2).abs() < 1e-3, "pitch settled at {pitch}");
    }

    #[test]
    fn wrap_angle_takes_the_short_way_around() {
        assert!((wrap_angle(std::f32::consts::TAU + 0.2) - 0.2).abs() < 1e-5);
        assert!((wrap_angle(std::f32::consts::PI + 0.1) + std::f32::consts::PI - 0.1).abs() < 1e-5);
    }
}
