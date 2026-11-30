import numpy as np
from scipy.ndimage import distance_transform_edt, label
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def make_synthetic_clean_plan(size: int = 128, rng: np.random.Generator = None) -> np.ndarray:
    """
    Generate a clean 3-channel floor plan mask:
      Channel 0: exterior & interior walls
      Channel 1: rooms
      Channel 2: doors
    Values are in [0.0, 1.0].
    """
    if rng is None:
        rng = np.random.default_rng(42)

    plan = np.zeros((3, size, size), dtype=np.float32)

    t = 3
    plan[0, :t, :] = 1.0
    plan[0, -t:, :] = 1.0
    plan[0, :, :t] = 1.0
    plan[0, :, -t:] = 1.0

    split_x = int(rng.integers(size // 3, 2 * size // 3))
    plan[1, t:-t, t:split_x] = 1.0
    plan[1, t:-t, split_x + t : -t] = 1.0

    door_start = int(rng.integers(size // 4, size // 2))
    door_end = door_start + 14
    plan[0, t:door_start, split_x : split_x + t] = 1.0
    plan[0, door_end:-t, split_x : split_x + t] = 1.0
    plan[2, door_start:door_end, split_x : split_x + t] = 1.0

    return plan


class CleanFloorPlanDataset(Dataset):
    def __init__(self, num_samples: int = 400, size: int = 128, seed: int = 42, augment: bool = False):
        self.rng = np.random.default_rng(seed)
        self.augment = augment
        self.data = np.stack([make_synthetic_clean_plan(size, self.rng) for _ in range(num_samples)])

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        plan = self.data[idx].copy()

        if self.augment:
            # Random horizontal flip (flip width axis: axis=2)
            if self.rng.random() < 0.5:
                plan = np.flip(plan, axis=2)

            # Random vertical flip (flip height axis: axis=1)
            if self.rng.random() < 0.5:
                plan = np.flip(plan, axis=1)

            # Random 90-degree rotation (0, 90, 180, or 270 degrees)
            k = int(self.rng.integers(0, 4))
            if k > 0:
                plan = np.rot90(plan, k=k, axes=(1, 2))

        # .copy() ensures positive strides so torch.from_numpy doesn't throw a stride error
        return torch.from_numpy(plan.copy())


class FloorPlanAutoencoder(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_autoencoder(
    model: nn.Module,
    loader: DataLoader,
    epochs: int = 15,
    lr: float = 1e-3,
    device: str = "cpu",
):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()


def find_cramped_rooms(
    room_mask: np.ndarray,
    meters_per_pixel: float = 0.05,
    min_area_m2: float = 4.0,
    min_max_width_m: float = 1.5,
    min_pixels: int = 16,
):
    """
    Identify connected room regions that are too small in area or too narrow
    even at their widest inscribed circle (2 * max distance to boundary).
    """
    binary_rooms = room_mask > 0.5
    labeled, num_regions = label(binary_rooms)
    if num_regions == 0:
        return []

    # Distance from each room pixel to nearest non-room pixel (in pixels)
    dist_px = distance_transform_edt(binary_rooms)
    pixel_area_m2 = meters_per_pixel ** 2

    findings = []
    for region_id in range(1, num_regions + 1):
        region_bool = labeled == region_id
        px_count = int(np.sum(region_bool))
        if px_count < min_pixels:
            continue

        area_m2 = px_count * pixel_area_m2
        max_radius_px = float(np.max(dist_px[region_bool]))
        widest_clear_span_m = (2.0 * max_radius_px) * meters_per_pixel

        reasons = []
        if area_m2 < min_area_m2:
            reasons.append(f"small area ({area_m2:.2f} m^2 < {min_area_m2:.2f} m^2)")
        if widest_clear_span_m < min_max_width_m:
            reasons.append(f"narrow span ({widest_clear_span_m:.2f} m < {min_max_width_m:.2f} m)")

        if reasons:
            ys, xs = np.where(region_bool)
            findings.append({
                "type": "cramped_room",
                "region_id": region_id,
                "area_m2": round(area_m2, 2),
                "widest_span_m": round(widest_clear_span_m, 2),
                "bbox": (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())),
                "reasons": reasons,
            })

    return findings


def find_narrow_passages(
    wall_mask: np.ndarray,
    room_mask: np.ndarray,
    meters_per_pixel: float = 0.05,
    min_clearance_m: float = 0.9,
):
    """
    Detect tight pinch points inside walkable/room space where distance to a wall
    is narrower than min_clearance_m / 2.
    """
    walkable = (room_mask > 0.5) & (wall_mask <= 0.5)
    if not np.any(walkable):
        return []

    dist_to_wall_px = distance_transform_edt(walkable)
    min_radius_px = (min_clearance_m / 2.0) / meters_per_pixel

    # Pinch mask: walkable pixels whose clearance is tighter than allowed,
    # excluding isolated 1-2 px spikes via a small morphological opening
    pinch_mask = walkable & (dist_to_wall_px < min_radius_px)
    labeled, num_regions = label(pinch_mask)

    findings = []
    for region_id in range(1, num_regions + 1):
        region_bool = labeled == region_id
        px_count = int(np.sum(region_bool))
        if px_count < 9:
            continue

        tightest_clearance_m = float(np.min(dist_to_wall_px[region_bool])) * 2.0 * meters_per_pixel
        ys, xs = np.where(region_bool)
        findings.append({
            "type": "narrow_passage",
            "region_id": region_id,
            "clearance_m": round(tightest_clearance_m, 2),
            "pixel_count": px_count,
            "bbox": (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())),
        })

    return findings


def inspect_floorplan(
    model: nn.Module,
    plan: np.ndarray,
    threshold: float,
    meters_per_pixel: float = 0.05,
    device: str = "cpu",
):
    model.eval()
    x = torch.from_numpy(plan).unsqueeze(0).to(device)
    with torch.no_grad():
        recon = model(x).squeeze(0).cpu().numpy()

    overall_mse = float(np.mean((recon - plan) ** 2))
    cramped_rooms = find_cramped_rooms(plan[1], meters_per_pixel=meters_per_pixel)
    narrow_passages = find_narrow_passages(plan[0], plan[1], meters_per_pixel=meters_per_pixel)

    return {
        "reconstruction_mse": round(overall_mse, 5),
        "reconstruction_flagged": overall_mse > threshold,
        "cramped_rooms": cramped_rooms,
        "narrow_passages": narrow_passages,
    }


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

# Augmented dataset (applies random flips & 90° rotations every epoch)
aug_dataset = CleanFloorPlanDataset(num_samples=300, size=128, augment=True)
aug_loader = DataLoader(aug_dataset, batch_size=32, shuffle=True)

    model = FloorPlanAutoencoder(in_channels=3)
    train_autoencoder(model, loader, epochs=12, lr=1e-3, device=device)

    val_rng = np.random.default_rng(999)
    clean_mses = [
        float(np.mean((model(torch.from_numpy(make_synthetic_clean_plan(128, val_rng)).unsqueeze(0).to(device)).squeeze(0).cpu().numpy() - make_synthetic_clean_plan(128, val_rng)) ** 2))
        for _ in range(30)
    ]
    threshold = float(np.percentile(clean_mses, 95))

    # Create a plan with a cramped/pinched hallway & small room
    cramped_plan = make_synthetic_clean_plan(128, np.random.default_rng(77))
    # Pinch the right room down to a narrow strip (columns 90..124)
    cramped_plan[1, :, :90] = 0.0
    cramped_plan[0, :, 90:93] = 1.0

    # At 0.05 m/px, 31 px wide = 1.55 m; set min_max_width_m=2.0 or narrow further to 12 px (0.60 m)
    cramped_plan[1, :, :112] = 0.0
    cramped_plan[0, :, 112:115] = 1.0

    result = inspect_floorplan(
        model=model,
        plan=cramped_plan,
        threshold=threshold,
        meters_per_pixel=0.05,
        device=device,
    )
    print(result)
