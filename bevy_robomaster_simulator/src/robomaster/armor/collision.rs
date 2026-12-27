use avian3d::prelude::{
    AngularVelocity, CollisionEnd, CollisionEventsEnabled, Collisions, LinearVelocity, Position,
};
use bevy::prelude::{
    App, ChildOf, Commands, Entity, FixedPostUpdate, FixedPreUpdate, GlobalTransform, On, Plugin,
    Query, Res, ResMut, Resource, Time, Vec3, Virtual, With,
};
use std::collections::{HashMap, HashSet};

use super::construct::{Armor, ArmorParts, ArmorRoot};
use crate::components::Infantry;
use crate::robomaster::armor::marker::MarkerData;
use crate::robomaster::outpost::update::Outpost;
use crate::robomaster::power_rune::prelude::Projectile;
use crate::statistic::ProjectileStatistics;

#[derive(Resource, Default)]
struct IncomingArmorProjectiles(HashMap<Entity, (Vec3, Vec3)>);

#[derive(Resource, Default)]
struct RecordedArmorContacts(HashSet<(Entity, usize)>);

fn snapshot_armor_projectiles(
    mut incoming: ResMut<IncomingArmorProjectiles>,
    mut recorded: ResMut<RecordedArmorContacts>,
    projectiles: Query<(Entity, &Position, &LinearVelocity), With<Projectile>>,
) {
    incoming.0.clear();
    for (entity, pos, vel) in &projectiles {
        incoming.0.insert(entity, (pos.0, vel.0));
    }
    recorded.0.retain(|(entity, _)| incoming.0.contains_key(entity));
}

fn target_robot_id(entity: Entity, infantry: &Infantry) -> String {
    format!(
        "{:?}_{:?}_{}",
        infantry.team,
        infantry.config.armor.label(),
        entity.to_bits()
    )
    .to_ascii_lowercase()
}

fn armor_local_coords_mm(
    contact_world: Vec3,
    marker_data: &MarkerData,
    marker_tf: &GlobalTransform,
) -> Option<(f32, f32, f32, f32)> {
    // Project 4 armor corners into world space and derive bottom-left origin axes.
    let pts: [Vec3; 4] = marker_data.0.map(|p| marker_tf.transform_point(p));
    let center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
    // Choose the horizontal pair with largest span along tangent orthogonal to world up.
    let mut best_u = Vec3::ZERO;
    let mut max_horiz = 0.0_f32;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let d = pts[j] - pts[i];
            let horiz = Vec3::new(d.x, 0.0, d.z).length();
            if horiz > max_horiz && d.y.abs() < 0.05 {
                max_horiz = horiz;
                best_u = d;
            }
        }
    }
    let u = best_u.normalize_or_zero();
    if u == Vec3::ZERO {
        return None;
    }
    let mut best_v = Vec3::ZERO;
    let mut max_vert = 0.0_f32;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let d = pts[j] - pts[i];
            if d.y.abs() > max_vert {
                max_vert = d.y.abs();
                best_v = if d.y >= 0.0 { d } else { -d };
            }
        }
    }
    let v = (best_v - u * best_v.dot(u)).normalize_or_zero();
    if v == Vec3::ZERO {
        return None;
    }
    let us: Vec<f32> = pts.iter().map(|p| (*p - center).dot(u)).collect();
    let vs: Vec<f32> = pts.iter().map(|p| (*p - center).dot(v)).collect();
    let (u_min, u_max) = (us.iter().copied().fold(f32::INFINITY, f32::min), us.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let (v_min, v_max) = (vs.iter().copied().fold(f32::INFINITY, f32::min), vs.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let x_mm = ((contact_world - center).dot(u) - u_min) * 1000.0;
    let y_mm = ((contact_world - center).dot(v) - v_min) * 1000.0;
    let w_mm = (u_max - u_min) * 1000.0;
    let h_mm = (v_max - v_min) * 1000.0;
    if [x_mm, y_mm, w_mm, h_mm].iter().all(|x| x.is_finite()) && w_mm > 1.0 && h_mm > 1.0 {
        Some((x_mm, y_mm, w_mm, h_mm))
    } else {
        None
    }
}

fn trace_armor_impacts(
    collisions: Collisions,
    incoming: Res<IncomingArmorProjectiles>,
    mut recorded: ResMut<RecordedArmorContacts>,
    projectiles: Query<(Entity, &Position, &LinearVelocity), With<Projectile>>,
    armors: Query<&Armor>,
    armor_roots: Query<(&ArmorRoot, Option<&ArmorParts>)>,
    markers: Query<(&MarkerData, &GlobalTransform)>,
    robots: Query<(Entity, &Infantry, &GlobalTransform, Option<&LinearVelocity>, Option<&AngularVelocity>)>,
    outposts: Query<(Entity, &Outpost)>,
    child_of: Query<&ChildOf>,
    time: Res<Time<Virtual>>,
) {
    for pair in collisions.graph().iter_active() {
        let p1 = pair.body1.and_then(|b| projectiles.get(b).ok());
        let p2 = pair.body2.and_then(|b| projectiles.get(b).ok());
        let (proj_entity, proj_pos, proj_vel, other_collider, flip_normal) = match (p1, p2) {
            (Some((e, p, v)), _) => (e, p.0, v.0, pair.collider2, false),
            (_, Some((e, p, v))) => (e, p.0, v.0, pair.collider1, true),
            _ => continue,
        };

        let chain: Vec<Entity> = std::iter::once(other_collider)
            .chain(child_of.iter_ancestors(other_collider))
            .collect();
        let Some(armor) = chain.iter().find_map(|e| armors.get(*e).ok()) else {
            continue;
        };
        let Some((armor_root, armor_parts)) = chain.iter().find_map(|e| armor_roots.get(*e).ok()) else {
            continue;
        };
        let armor_id = armor_root.id.as_usize();
        if !recorded.0.insert((proj_entity, armor_id)) {
            continue;
        }
        let robot = chain.iter().find_map(|e| robots.get(*e).ok());

        // Pre-contact projectile velocity (captured in FixedPreUpdate before solver impulse).
        let (pre_pos, pre_vel) = incoming.0.get(&proj_entity).copied().unwrap_or((proj_pos, proj_vel));

        let mut contact_normal = Vec3::ZERO;
        let mut contact_world = pre_pos;
        let mut has_manifold = false;
        for manifold in &pair.manifolds {
            let n = if flip_normal { -manifold.normal } else { manifold.normal };
            if n.length_squared() > 1e-6 {
                contact_normal = n.normalize();
                if let Some(pt) = manifold.points.first() {
                    let local_pt = if flip_normal { pt.anchor2 } else { pt.anchor1 };
                    contact_world = proj_pos + local_pt;
                }
                has_manifold = true;
                break;
            }
        }

        let (target_id, rel_vel) = if let Some((rob_ent, infantry, rob_tf, rob_lin, rob_ang)) = robot {
            let v_lin = rob_lin.map(|v| v.0).unwrap_or(Vec3::ZERO);
            let v_ang = rob_ang.map(|w| w.0).unwrap_or(Vec3::ZERO);
            let r = contact_world - rob_tf.translation();
            let target_vel_at_pt = v_lin + v_ang.cross(r);
            (target_robot_id(rob_ent, infantry), pre_vel - target_vel_at_pt)
        } else if let Some((out_ent, outpost)) = chain.iter().find_map(|e| outposts.get(*e).ok()) {
            (
                format!("{:?}_outpost_{}", outpost.team(), out_ent.to_bits()).to_ascii_lowercase(),
                pre_vel,
            )
        } else {
            (format!("unknown_armor_{armor_id}"), pre_vel)
        };

        // Fallback normal if broad-phase pair had no manifold yet.
        let normal_speed_mps = if has_manifold {
            rel_vel.dot(contact_normal).abs()
        } else {
            rel_vel.length()
        };

        let coords = armor_parts
            .and_then(|parts| markers.get(parts.marker()).ok())
            .and_then(|(marker, mtf)| armor_local_coords_mm(contact_world, marker, mtf));

        let mut row = serde_json::json!({
            "event": "armor_impact",
            "projectile": proj_entity.to_bits().to_string(),
            "target_id": target_id,
            "team": format!("{:?}", armor.team).to_ascii_lowercase(),
            "label": format!("{:?}", armor.label).to_ascii_lowercase(),
            "armor_id": armor_id.to_string(),
            "armor_name": armor.name,
            "is_armor_face": true,
            "has_manifold": has_manifold,
            "normal_speed_mps": normal_speed_mps,
            "impact_speed_mps": rel_vel.length(),
            "impact_world": [contact_world.x, contact_world.y, contact_world.z],
            "contact_normal": [contact_normal.x, contact_normal.y, contact_normal.z],
            "relative_velocity": [rel_vel.x, rel_vel.y, rel_vel.z],
            "sim_ns": time.elapsed().as_nanos().to_string(),
        });
        if let Some((x_mm, y_mm, w_mm, h_mm)) = coords {
            row["impact_x_mm"] = serde_json::json!(x_mm);
            row["impact_y_mm"] = serde_json::json!(y_mm);
            row["armor_width_mm"] = serde_json::json!(w_mm);
            row["armor_height_mm"] = serde_json::json!(h_mm);
        }
        crate::fire_trace::emit(row);
    }
}

fn handle_armor_collision(
    event: On<CollisionEnd>,
    mut commands: Commands,
    mut stats: ResMut<ProjectileStatistics>,
    projectiles: Query<Entity, With<Projectile>>,
    armors: Query<(), With<Armor>>,
    child_of: Query<&ChildOf>,
) {
    let projectile_body1 = event.body1.and_then(|body| projectiles.get(body).ok());
    let projectile_body2 = event.body2.and_then(|body| projectiles.get(body).ok());

    let projectile_entity = match (projectile_body1, projectile_body2) {
        (Some(e), _) => e,
        (_, Some(e)) => e,
        _ => return,
    };

    let other_collider = if projectile_body1.is_some() {
        event.collider2
    } else {
        event.collider1
    };

    if armors.contains(other_collider)
        || child_of
            .iter_ancestors(other_collider)
            .any(|ancestor| armors.contains(ancestor))
    {
        // Disable collision events for this projectile so it only counts once
        commands
            .entity(projectile_entity)
            .remove::<CollisionEventsEnabled>();
        stats.increase_accurate();
    }
}

#[derive(Default)]
pub(super) struct ArmorCollisionPlugin;

impl Plugin for ArmorCollisionPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<IncomingArmorProjectiles>()
            .init_resource::<RecordedArmorContacts>()
            .add_systems(FixedPreUpdate, snapshot_armor_projectiles)
            .add_systems(FixedPostUpdate, trace_armor_impacts)
            .add_observer(handle_armor_collision);
    }
}
