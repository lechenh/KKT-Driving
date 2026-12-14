"""Continuous short-horizon footprint collision risk for the 10 Hz cache."""

import math
import torch
import torch.nn.functional as F
from .costs import axes, worst, costs as braking_costs

OFFSETS = (0, 3, 6, 9)
STOPPED_SPEED = 0.005
MARGIN = 0.10
SIGMA = 0.20


def resample(poses):
    anchors = F.pad(poses, (0, 0, 1, 0))
    yaw = anchors[..., 2]
    step = torch.diff(yaw, dim=1)
    unwrapped = F.pad(torch.atan2(step.sin(), step.cos()).cumsum(1), (1, 0))
    seq = torch.cat((anchors[..., :2], unwrapped[..., None]), -1)
    return F.interpolate(
        seq.transpose(1, 2), size=41, mode="linear", align_corners=True
    ).transpose(1, 2)


def box_gap(relative, ego_heading, actor_heading, ego_extent, actor_extent):
    """Signed separating-axis clearance, identical geometry to the NC proxy."""
    forward = axes(ego_heading)
    actor = axes(actor_heading)
    delta = actor_heading - ego_heading
    cs, sn = delta.cos().abs(), delta.sin().abs()
    ex, ey = ego_extent.unbind(-1)
    ax, ay = actor_extent.unbind(-1)
    u = (relative * forward[..., 0, :]).sum(-1).abs()
    v = (relative * forward[..., 1, :]).sum(-1).abs()
    a = (relative * actor[..., 0, :]).sum(-1).abs()
    b = (relative * actor[..., 1, :]).sum(-1).abs()
    return torch.stack(
        (
            u - ex - ax * cs - ay * sn,
            v - ey - ax * sn - ay * cs,
            a - ax - ex * cs - ey * sn,
            b - ay - ex * sn - ey * cs,
        ),
        -1,
    ).amax(-1)


@torch.no_grad()
def ego_context(xy, basis, center, extent, data):
    offsets = xy.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    corners = center[:, :, None] + torch.einsum(
        "bva,btae->btve", offsets[None] * extent[:, None], basis
    )
    points = torch.cat((corners, xy[:, :, None]), dim=2)
    # Polygon parity groups all rings of a polygon, including holes.
    px, py = points.flatten(1, 2).unbind(-1)
    x0, y0, x1, y1 = data["map_edges"].unbind(-1)
    edge_ids = data["map_edge_poly"]
    denom = y1 - y0
    crossing = (y0[:, None] > py[..., None]) != (y1[:, None] > py[..., None])
    xi = (
        x0[:, None]
        + (py[..., None] - y0[:, None])
        * (x1 - x0)[:, None]
        / denom.masked_fill(denom == 0, 1)[:, None]
    )
    hit = (crossing & (px[..., None] < xi) & (edge_ids[:, None] >= 0)).int()
    shape = (*px.shape, data["map_poly_kind"].shape[-1])
    polygons = hit.new_zeros(shape)
    polygons.scatter_add_(-1, edge_ids.clamp_min(0)[:, None].expand_as(hit), hit)
    inside = (polygons % 2 == 1).reshape(xy.shape[0], xy.shape[1], 5, -1)
    kind = data["map_poly_kind"][:, None]
    intersection = (inside[:, :, 4] & (kind == 2)).any(-1)
    lanes = inside[:, :, :4].sum(2) * (kind == 1)
    multiple = ((lanes > 0).sum(-1) > 1) & ~(lanes == 4).any(-1)
    road = inside[:, :, :4] & (kind[:, :, None] >= 2)
    non_drivable = ~road.any(-1).all(-1)
    return intersection | multiple | non_drivable


def projected_gaps(poses, data):
    seq = resample(poses)
    # Central difference in the interior, forward difference at t=0.
    xy_all = seq[..., :2]
    count = seq.shape[1] - max(OFFSETS)
    xy, yaw = xy_all[:, :count], seq[:, :count, 2]
    velocity = torch.cat(
        (
            (xy_all[:, 1:2] - xy_all[:, :1]) * 10,
            (xy_all[:, 2 : count + 1] - xy_all[:, : count - 1]) * 5,
        ),
        dim=1,
    )
    speed = velocity.norm(dim=-1)
    basis = axes(yaw)
    width, front, rear = data["ego_vehicle"][:, :3].unbind(-1)
    extent = torch.stack(((front + rear) / 2, width / 2), -1)
    center = xy + (front - rear)[:, None, None] * basis[..., 0, :] / 2
    context = ego_context(xy, basis, center, extent, data)

    offsets = torch.tensor(OFFSETS, device=poses.device)
    frames = torch.arange(count, device=poses.device)[:, None] + offsets
    tracks = data["tracks"][:, frames]
    valid = data["track_valid"][:, frames] & ~data["initially_collided"][:, None, None]
    projected = (
        center[:, :, None]
        + (offsets / 10)[None, None, :, None]
        * (speed[..., None] * basis[..., 0, :])[:, :, None]
    )
    relative = tracks[..., :2] - projected[:, :, :, None]
    gap = box_gap(
        relative,
        yaw[:, :, None, None],
        tracks[..., 2],
        extent[:, None, None, None],
        data["track_dims"][:, None, None, :, :2] / 2,
    )
    from_rear = tracks[..., :2] - xy[:, :, None, None]
    heading_cos = (from_rear * basis[:, :, None, None, 0, :]).sum(-1) / from_rear.norm(
        dim=-1
    ).clamp_min(1e-6)
    ahead = heading_cos > math.cos(math.radians(30))
    behind = heading_cos < math.cos(math.radians(150))
    relevant = ahead | (context[:, :, None, None] & ~behind)
    moving = speed > STOPPED_SPEED
    eligible = valid & moving[:, :, None, None]
    # Evaluator skips a track on later checks after a non-relevant intersection.
    ignored = (eligible & ~relevant & (gap <= 0)).flatten(1, 2)
    past = F.pad(ignored[:, :-1].cummax(1).values, (0, 0, 1, 0))
    eligible = eligible & relevant & ~past.reshape_as(eligible)
    # Sentinel has zero effective contribution and keeps inactive gradients finite.
    return gap.masked_fill(~eligible, 1e3)


def projected_cost(poses, data):
    nearest = projected_gaps(poses, data).flatten(2).amin(-1)
    risk = F.softplus((MARGIN - nearest) / SIGMA)
    return worst(risk, -1), (nearest < MARGIN).any(-1)


def costs(poses, data, mode="projected-collision"):
    original, active = braking_costs(poses, data)
    if mode == "braking-distance":
        return original, active
    if mode != "projected-collision":
        raise ValueError(f"Unsupported TTC mode: {mode}")
    risk, trigger = projected_cost(poses, data)
    return torch.cat((original[:, :2], risk[:, None]), 1), torch.cat(
        (active[:, :2], trigger[:, None]), 1
    )
