import torch, numpy as np, shapely, json
from pathlib import Path
from functools import lru_cache
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer

LAYERS = {
    Layer.LANE.value: 1,
    Layer.LANE_CONNECTOR.value: 1,
    Layer.INTERSECTION.value: 2,
    Layer.ROADBLOCK.value: 3,
    Layer.DRIVABLE_AREA.value: 3,
    Layer.CARPARK_AREA.value: 3,
}
FIELDS = ("map_edges", "map_edge_poly", "map_poly_kind")


def map_edges(f):
    packed = f["poly_bytes"]
    indices = f["poly_offsets"]
    chunks, ids, kinds = [], [], []
    # Group split components with the same official polygon token and layer.
    keys = {}
    for i, (value, token) in enumerate(zip(f["poly_layer"], f["poly_ids"])):
        kind = LAYERS.get(int(value))
        if kind is None:
            continue
        geometry = shapely.from_wkb(packed[indices[i] : indices[i + 1]].tobytes())
        key = int(value), str(token)
        if key not in keys:
            keys[key] = len(kinds)
            kinds.append(kind)
        for ring in (geometry.exterior, *geometry.interiors):
            xy = np.asarray(ring.coords, dtype=np.float32)[:, :2]
            edges = np.concatenate((xy[:-1], xy[1:]), 1)
            chunks.append(edges)
            ids.extend([keys[key]] * len(edges))
    off = lambda a, dtype: torch.as_tensor(a, dtype=dtype)
    return dict(
        zip(
            FIELDS,
            (
                off(
                    np.concatenate(chunks) if chunks else np.empty((0, 4)),
                    torch.float32,
                ),
                off(ids, torch.long),
                off(kinds, torch.int32),
            ),
        )
    )


BASE_FIELDS = (
    "ego_vehicle",
    "sdf_cm",
    "sdf_grid",
    "tracks",
    "track_valid",
    "track_dims",
    "initially_collided",
)


def base_collate(rows):
    tokens, img, status, gt, maps = zip(*rows)
    scene = {}
    if maps[0]:
        n = max(1, max(m["track_dims"].shape[0] for m in maps))
        for k in BASE_FIELDS:
            if k in ("tracks", "track_valid", "track_dims", "initially_collided"):
                axis = 1 if k in ("tracks", "track_valid") else 0
                shape = list(maps[0][k].shape)
                shape[axis] = n
                padded = maps[0][k].new_zeros((len(rows), *shape))
                for i, m in enumerate(maps):
                    padded[i].narrow(axis, 0, m[k].shape[axis]).copy_(m[k])
                scene[k] = padded
            else:
                scene[k] = torch.stack([m[k] for m in maps])
    return tokens, torch.stack(img), torch.stack(status), torch.stack(gt), scene


def collate(rows):
    base = base_collate(
        [(*row[:4], {k: row[4][k] for k in BASE_FIELDS}) for row in rows]
    )
    for key, fill in zip(FIELDS, (0, -1, 0)):
        entries = [row[4][key] for row in rows]
        size = max(1, max(len(x) for x in entries))
        out = entries[0].new_full((len(entries), size, *entries[0].shape[1:]), fill)
        for i, x in enumerate(entries):
            out[i, : len(x)] = x
        base[-1][key] = out
    return base


@lru_cache(maxsize=3)
def shard(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


class Scenes(torch.utils.data.Dataset):
    def __init__(self, visual, physical, experts=None):
        self.visual = Path(visual)
        self.physical = Path(physical)
        with (self.physical / "index.jsonl").open() as stream:
            self.index = {r["token"]: r["path"] for r in map(json.loads, stream)}
        self.tokens = [
            t
            for path in sorted(self.visual.glob("[0-9]*.pt"))
            for t in shard(path)["tokens"]
        ]
        if (
            len(set(self.tokens)) != len(self.tokens)
            or not set(self.tokens) <= self.index.keys()
        ):
            raise ValueError("Duplicate tokens or missing physical cache")
        self.targets = {}
        if experts:
            with np.load(experts) as bank:
                tokens = bank["tokens"].astype(str)
                self.targets = dict(zip(tokens, torch.from_numpy(bank["trajectory"])))
                if (
                    not self.targets
                    or len(self.targets) != len(tokens)
                    or not self.targets.keys() <= set(self.tokens)
                ):
                    raise ValueError("Check expert token alignment")

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        block = shard(self.visual / f"{index//512*512:06d}.pt")
        j = index % 512
        token = self.tokens[index]
        assert token == block["tokens"][j]
        with np.load(self.physical / self.index[token]) as scene:
            geo = {k: torch.from_numpy(scene[k]) for k in BASE_FIELDS}
            geo.update(map_edges(scene))
        return (
            token,
            block["img_feat"][j],
            block["status_feature"][j],
            self.targets.get(token, block["trajectory"][j]),
            geo,
        )
