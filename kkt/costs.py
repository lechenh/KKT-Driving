"""Differentiable road, collision and braking-clearance costs in ego coordinates."""

import math
import torch
import torch.nn.functional as F


def axes(heading):
    x = torch.stack((heading.cos(), heading.sin()), -1)
    return torch.stack((x, torch.stack((-x[..., 1], x[..., 0]), -1)), -2)


def worst(value, dim, temperature=0.1):
    weight = (value / temperature).softmax(dim)
    return (weight * value).sum(dim)


def costs(poses, data, *, return_ttc_terms=False):
    # The prediction gives rear-axle poses at 0.5 s. Interpolate yaw on the short arc.
    anchors = F.pad(poses, (0, 0, 1, 0))
    yaw = anchors[..., 2]
    dyaw = torch.diff(yaw, dim=1)
    unwrapped = F.pad(torch.atan2(dyaw.sin(), dyaw.cos()).cumsum(1), (1, 0))
    anchors = torch.cat((anchors[..., :2], unwrapped[..., None]), -1)
    samples = F.interpolate(
        anchors.transpose(1, 2), size=41, mode="linear", align_corners=True
    )
    samples = samples.transpose(1, 2)
    xy, heading = samples[..., :2], samples[..., 2]
    basis = axes(heading)
    width, front, rear = data["ego_vehicle"][:, :3].unbind(-1)
    center = xy + (front - rear)[:, None, None] * basis[..., 0, :] / 2
    extent = torch.stack(((front + rear) / 2, width / 2), -1)

    # Include edge midpoints, corners and vehicle center.
    lattice = poses.new_tensor(
        [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 0], [0, 1], [1, -1], [1, 0], [1, 1]]
    )
    corners = center[:, :, None] + torch.einsum(
        "bna,btae->btne", lattice[None] * extent[:, None], basis
    )
    sdf = data["sdf_cm"].float() * 0.01
    grid = data["sdf_grid"]
    uv = (corners - grid[:, None, None, :2]) / grid[:, None, None, 2:] - 0.5
    u, v = uv.unbind(-1)
    bounds = poses.new_tensor([sdf.shape[-1] - 1, sdf.shape[-2] - 1])
    uv = 2 * uv / bounds - 1
    distance = F.grid_sample(
        sdf[:, None], uv, align_corners=True, padding_mode="border"
    )[:, 0]
    # Beyond the local map patch, do not invent a drivable surface.
    valid_map = (u >= 0) & (u <= bounds[0]) & (v >= 0) & (v <= bounds[1])
    road = F.softplus((0.5 - distance) / 0.35).masked_fill(~valid_map, 0)
    dac = worst(worst(road, -1), -1)

    tracks = data["tracks"]
    actor_axes = axes(tracks[..., 2])
    ego_axes = basis[:, :, None].expand_as(actor_axes)
    normals = torch.cat((ego_axes, actor_axes), -2)
    relative = tracks[..., :2] - center[:, :, None]
    projection = torch.einsum("btiad,btid->btia", normals, relative).abs()
    er = torch.einsum("btiad,btijd->btiaj", normals, ego_axes).abs()
    ar = torch.einsum("btiad,btijd->btiaj", normals, actor_axes).abs()
    radius = (er * extent[:, None, None, None]).sum(-1)
    radius = radius + (ar * data["track_dims"][:, None, :, None, :2] / 2).sum(-1)
    gap = (projection - radius).amax(-1)  # SAT signed separation proxy in meters.
    valid = data["track_valid"] & ~data["initially_collided"][:, None]
    # Rear contacts do not receive the same weight as frontal or lateral contacts.
    ahead = (relative * basis[:, :, None, 0]).sum(-1)
    responsibility = torch.sigmoid((ahead + 0.75) / 0.5)
    collision = (responsibility * F.softplus((0.5 - gap) / 0.30)).masked_fill(~valid, 0)

    # Evaluate forward closing speed along the current line of sight; the
    # reaction + braking-distance term is a proxy, not the NAVSIM scorer.
    velocity = (
        torch.cat((torch.diff(center, dim=1)[:, :1], torch.diff(center, dim=1)), dim=1)
        * 10
    )
    ray = relative / relative.norm(dim=-1, keepdim=True).clamp_min(0.1)
    closing = ((velocity[:, :, None] - tracks[..., 3:5]) * ray).sum(-1).clamp_min(0)
    stopping = 0.5 * closing + closing.square() / 8
    near = (
        responsibility * (1 - torch.exp(-closing)) * F.softplus((stopping - gap) / 0.5)
    )
    near = near.masked_fill(~valid, 0)
    nc = worst(collision.flatten(1), -1)
    ttc = worst(near.flatten(1), -1)
    active_dac = ((distance < 0.5) & valid_map).flatten(1).any(-1)
    active_nc = ((gap < 0.75) & valid & (responsibility > 0.5)).flatten(1).any(-1)
    active_ttc = (
        ((gap < stopping + 0.5) & valid & (closing > 0.25) & (responsibility > 0.5))
        .flatten(1)
        .any(-1)
    )
    result = (
        torch.stack((dac, nc, ttc), -1),
        torch.stack((active_dac, active_nc, active_ttc), -1),
    )
    if return_ttc_terms:
        return (*result, near)
    return result
