//! Production ECS regressions for rotation across mechanism-state boundaries.
//!
//! Mount this file as a child module of `rune.rs` so the private production
//! system is exercised without adding test-only public entry points.

use super::{PowerRune, PowerRuneMechanism, rune_activation_tick};
use crate::robomaster::power_rune::common::{RuneHitOutcome, RuneMode};
use crate::robomaster::power_rune::consts::{
    ACTIVATION_PRIMARY_TIMEOUT, FAILURE_RECOVER, LARGE_SECONDARY_TIMEOUT, ROTATION_BASELINE_SMALL,
    ROUND_BLACKOUT,
};
use crate::robomaster::power_rune::rotation::PowerRuneRotation;
use crate::robomaster::power_rune::state::MechanismState;
use crate::robomaster::prelude::Team;
use crate::robomaster::visibility::Activation;
use bevy::prelude::*;
use std::time::Duration;

fn fixture(activating: bool) -> (App, Entity) {
    // Deliberately omit TimePlugin: its virtual-time maximum delta would hide
    // the long-frame regressions this suite needs to exercise.
    let mut app = App::new();
    app.insert_resource(Time::<()>::default());
    app.add_systems(Update, rune_activation_tick);
    let mut mechanism = PowerRuneMechanism::new(RuneMode::Large);
    let mut rotation = PowerRuneRotation::for_face(false, Team::Red, Quat::IDENTITY);
    if activating {
        let mut rng = rand::rng();
        *mechanism.state_mut() = MechanismState::start(RuneMode::Large, &mut rng);
        rotation.sync_activation(RuneMode::Large, true, &mut rng);
    }
    let entity = app
        .world_mut()
        .spawn((
            PowerRune::new(Team::Red, RuneMode::Large),
            mechanism,
            rotation,
            Transform::IDENTITY,
        ))
        .id();
    (app, entity)
}

fn advance(app: &mut App, seconds: f64) {
    app.world_mut()
        .resource_mut::<Time<()>>()
        .advance_by(Duration::from_secs_f64(seconds));
    app.update();
}

fn params(app: &App, entity: Entity) -> Option<(f32, f32, f32)> {
    app.world()
        .get::<PowerRuneRotation>(entity)
        .unwrap()
        .controller()
        .variable_params()
}

fn assert_phase(app: &App, entity: Entity, expected: f32) {
    let (_, _, actual) = params(app, entity).expect("large rune should use its sine profile");
    assert!(
        (actual - expected).abs() < 2.0e-5,
        "sine time must count only the current activation run: actual={actual}, expected={expected}"
    );
}

fn active_targets(app: &App, entity: Entity) -> Vec<usize> {
    app.world()
        .get::<PowerRuneMechanism>(entity)
        .unwrap()
        .state()
        .target_states()
        .iter()
        .enumerate()
        .filter_map(|(index, state)| (*state == Activation::Activating).then_some(index))
        .collect()
}

fn hit(app: &mut App, entity: Entity, target: usize) -> RuneHitOutcome {
    app.world_mut()
        .get_mut::<PowerRuneMechanism>(entity)
        .unwrap()
        .state_mut()
        .hit(target, &mut rand::rng())
}

fn sine_displacement((a, omega, t): (f32, f32, f32), seconds: f64) -> f32 {
    let a = f64::from(a);
    let omega = f64::from(omega);
    let t = f64::from(t);
    ((2.090 - a) * seconds + a / omega * ((omega * t).cos() - (omega * (t + seconds)).cos())) as f32
}

fn assert_displacement(app: &App, entity: Entity, before: Transform, radians: f32) {
    let controller = app
        .world()
        .get::<PowerRuneRotation>(entity)
        .unwrap()
        .controller();
    let mut expected = before;
    // The fixture uses counterclockwise motion, hence a positive local angle.
    assert!(!controller.is_clockwise());
    expected.rotate_local_axis(controller.axis(), radians);
    let actual = app.world().get::<Transform>(entity).unwrap();
    assert!(
        actual.rotation.abs_diff_eq(expected.rotation, 2.0e-5)
            || actual.rotation.abs_diff_eq(-expected.rotation, 2.0e-5),
        "rotation must integrate each side of the state boundary: actual={:?}, expected={:?}",
        actual.rotation,
        expected.rotation
    );
}

#[test]
fn inactive_boundary_starts_sine_time_at_the_actual_entry_in_a_split_frame() {
    let (mut app, entity) = fixture(false);
    advance(&mut app, 0.9);
    assert!(params(&app, entity).is_none());
    advance(&mut app, 0.2);
    assert_phase(&app, entity, 0.1);
}

#[test]
fn long_frame_counts_only_the_quarter_second_after_initial_activation_entry() {
    let (mut app, entity) = fixture(false);
    advance(&mut app, 1.25);
    assert_phase(&app, entity, 0.25);
    let profile = params(&app, entity).unwrap();
    assert_displacement(
        &app,
        entity,
        Transform::IDENTITY,
        ROTATION_BASELINE_SMALL + sine_displacement((profile.0, profile.1, 0.0), 0.25),
    );
}

#[test]
fn failure_recovery_resets_sine_time_at_its_boundary_inside_a_frame() {
    let (mut app, entity) = fixture(true);
    advance(&mut app, 2.45);
    advance(&mut app, 0.1);
    assert!(matches!(
        app.world()
            .get::<PowerRuneMechanism>(entity)
            .unwrap()
            .state(),
        MechanismState::Failed { .. }
    ));
    assert!(params(&app, entity).is_none());
    let before = *app.world().get::<Transform>(entity).unwrap();
    // The prior frame consumed 50 ms of the 200 ms failure recovery.
    advance(&mut app, 0.25);
    assert_phase(&app, entity, 0.1);
    let profile = params(&app, entity).unwrap();
    assert_displacement(
        &app,
        entity,
        before,
        ROTATION_BASELINE_SMALL * 0.15 + sine_displacement((profile.0, profile.1, 0.0), 0.1),
    );
}

#[test]
fn long_frame_resets_profile_when_it_leaves_and_reenters_the_same_state_kind() {
    let (mut app, entity) = fixture(true);
    let duration = ACTIVATION_PRIMARY_TIMEOUT + FAILURE_RECOVER + 0.1;
    advance(&mut app, f64::from(duration));
    assert!(
        app.world()
            .get::<PowerRuneMechanism>(entity)
            .unwrap()
            .state()
            .is_activating_large()
    );
    assert_phase(&app, entity, 0.1);
}

#[test]
fn success_boundary_integrates_sine_before_full_lighting_and_baseline_afterward() {
    let (mut app, entity) = fixture(true);
    for _ in 0..4 {
        let targets = active_targets(&app, entity);
        assert_eq!(
            hit(&mut app, entity, targets[0]),
            RuneHitOutcome::PrimaryHit
        );
        assert_eq!(
            hit(&mut app, entity, targets[1]),
            RuneHitOutcome::SecondaryHit
        );
        advance(
            &mut app,
            f64::from(LARGE_SECONDARY_TIMEOUT + ROUND_BLACKOUT),
        );
    }
    let targets = active_targets(&app, entity);
    assert_eq!(
        hit(&mut app, entity, targets[0]),
        RuneHitOutcome::PrimaryHit
    );
    advance(&mut app, 0.9);
    let profile = params(&app, entity).unwrap();
    let before = *app.world().get::<Transform>(entity).unwrap();
    advance(&mut app, 0.2);
    let state = app
        .world()
        .get::<PowerRuneMechanism>(entity)
        .unwrap()
        .state();
    assert!(matches!(state, MechanismState::Activated { .. }));
    assert_eq!(state.target_states(), [Activation::Completed; 5]);
    assert!(params(&app, entity).is_none());
    assert_displacement(
        &app,
        entity,
        before,
        sine_displacement(profile, 0.1) + ROTATION_BASELINE_SMALL * 0.1,
    );
}

#[test]
fn global_timeout_uses_baseline_until_the_next_window_then_resets_sine_time() {
    let (mut app, entity) = fixture(true);
    advance(&mut app, 19.9);
    let profile = params(&app, entity).unwrap();
    let before = *app.world().get::<Transform>(entity).unwrap();
    advance(&mut app, 0.2);
    assert!(matches!(
        app.world()
            .get::<PowerRuneMechanism>(entity)
            .unwrap()
            .state(),
        MechanismState::Inactive { .. }
    ));
    assert!(params(&app, entity).is_none());
    assert_displacement(
        &app,
        entity,
        before,
        sine_displacement(profile, 0.1) + ROTATION_BASELINE_SMALL * 0.1,
    );
    advance(&mut app, 1.0);
    assert_phase(&app, entity, 0.1);
}
