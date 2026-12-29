import nibabel as nib
from pathlib import Path
from functools import partial
import random
import numpy as np
from typing import List, Tuple, Dict, Optional
from torch.utils.data import Dataset, DataLoader
import torch


def strip_nii_suffix(name: str) -> str:
    """
    Remove .nii or .nii.gz from a filename.
    """
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def normalize_image(slice_2d: np.ndarray) -> np.ndarray:
    """
    Simple min-max normalization per slice/patch -> values in [0, 1].
    """
    slice_2d = slice_2d.astype(np.float32)
    vmin = slice_2d.min()
    vmax = slice_2d.max()
    if vmax > vmin:
        slice_2d = (slice_2d - vmin) / (vmax - vmin)
    else:
        slice_2d = np.zeros_like(slice_2d, dtype=np.float32)
    return slice_2d


def load_nifti_image(file_path: Path, is_mask: bool = False) -> np.ndarray:
    """
    Memory-friendlier NIfTI loading.
    - images -> float32
    - masks  -> uint8
    """
    nii = nib.load(str(file_path))
    data = np.asanyarray(nii.dataobj)

    if is_mask:
        return data.astype(np.uint8)
    return data.astype(np.float32)


def patch_starts(dim: int, patch_size: int = 256, step: int = 256) -> List[int]:
    """
    Start positions along one axis so that the WHOLE axis is covered.

    Regular grid 0, step, 2*step, ... plus one extra patch aligned to the end
    of the axis if the grid does not reach it. The extra patch overlaps its
    neighbour instead of running past the image border, so every patch is a
    full patch of real image content (no padding).

    Examples (patch 256, step 256):
        480 -> [0, 224]
        512 -> [0, 256]
        640 -> [0, 256, 384]
        200 -> [0]            (smaller than a patch: padded in __getitem__)
    """
    if dim <= patch_size:
        return [0]
    starts = list(range(0, dim - patch_size + 1, step))
    if starts[-1] + patch_size < dim:
        starts.append(dim - patch_size)
    return starts


def build_patch_index_for_volume(
    shape: Tuple[int, int, int],
    patch_size: int = 256,
    step: int = 256
) -> List[Tuple[int, int, int]]:
    """
    Build a list of (z, x, y) patch coordinates for one volume that covers
    every voxel of every slice. Assumes slice axis is axis=2 (z).
    """
    x_dim, y_dim, z_dim = shape
    xs = patch_starts(x_dim, patch_size, step)
    ys = patch_starts(y_dim, patch_size, step)

    return [(z, x, y) for z in range(z_dim) for x in xs for y in ys]


def pad_to_size(arr: np.ndarray, size: int) -> np.ndarray:
    """Zero-pad a 2D patch at the bottom/right to (size, size). Only used if an image axis < patch size."""
    h, w = arr.shape[:2]
    if h == size and w == size:
        return arr
    return np.pad(arr, ((0, size - h), (0, size - w)), mode="constant")


def find_data_mask_pairs(data_dir: str) -> List[Tuple[Path, Path]]:
    """
    Find .nii.gz data files and .nii mask files and match them by basename.
    """
    root = Path(data_dir)

    data_files = sorted(root.rglob("*.nii.gz"))
    mask_files = sorted([f for f in root.rglob("*.nii") if not str(f).endswith(".nii.gz")])

    data_map: Dict[str, Path] = {strip_nii_suffix(f.name): f for f in data_files}
    mask_map: Dict[str, Path] = {strip_nii_suffix(f.name): f for f in mask_files}

    common_keys = sorted(set(data_map.keys()) & set(mask_map.keys()))
    pairs = [(data_map[k], mask_map[k]) for k in common_keys]

    print(f"Found {len(data_files)} data files")
    print(f"Found {len(mask_files)} mask files")
    print(f"Matched {len(pairs)} data-mask pairs")

    missing_data = sorted(set(mask_map.keys()) - set(data_map.keys()))
    missing_masks = sorted(set(data_map.keys()) - set(mask_map.keys()))

    if missing_data:
        print(f"Warning: {len(missing_data)} masks without matching data")
    if missing_masks:
        print(f"Warning: {len(missing_masks)} data files without matching masks")

    return pairs


def split_train_val(
    pairs: List[Tuple[Path, Path]],
    val_ratio: float = 0.2,
    seed: int = 42
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """
    Split at volume level.
    """
    pairs = pairs.copy()
    rng = random.Random(seed)
    rng.shuffle(pairs)

    split_idx = int(len(pairs) * (1.0 - val_ratio))
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]

    return train_pairs, val_pairs


def get_bounding_box(ground_truth_map, perturb=True):
    """
    Bounding-box prompt [x_min, y_min, x_max, y_max] from a 2D mask.

    perturb=True  -> randomly enlarge the box by 0-19 px per side (training augmentation)
    perturb=False -> tight, deterministic box (validation / test)
    """
    y_indices, x_indices = np.where(ground_truth_map > 0)

    # handle empty mask
    if len(x_indices) == 0:
        H, W = ground_truth_map.shape
        return [0, 0, W - 1, H - 1]

    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)

    if perturb:
        H, W = ground_truth_map.shape
        x_min = max(0, x_min - np.random.randint(0, 20))
        x_max = min(W - 1, x_max + np.random.randint(0, 20))
        y_min = max(0, y_min - np.random.randint(0, 20))
        y_max = min(H - 1, y_max + np.random.randint(0, 20))

    return [int(x_min), int(y_min), int(x_max), int(y_max)]


class PatchDataset(Dataset):
    """
    Dataset that:
    - reads NIfTI image/mask pairs
    - extracts 2D patches on the fly
    - computes bounding box prompt from the mask
    - applies a SAM processor
    - returns inputs + ground truth mask
    """

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        processor,
        get_bounding_box_fn,
        patch_size: int = 256,
        step: int = 256,
        normalize: bool = True,
        positive_only: bool = False,
        min_mask_sum: int = 1,
        preload: bool = True,
        image_normalize: Optional[bool] = None,
    ):
        """
        Args:
            pairs: list of (image_path, mask_path)
            get_bounding_box_fn: function(mask) -> box, or None for prompt-free
                (use partial(get_bounding_box, perturb=False) for val/test)
            patch_size: 2D patch size
            step: stride between patches
            normalize: whether to min-max normalize each image patch
            positive_only: if True, keep only patches with some mask foreground
            min_mask_sum: minimum number of positive pixels to keep a mask patch
            image_normalize: ImageNet mean/std normalisation in the processor.
                None = use the processor's own setting from the model's
                preprocessor_config.json (SAM: on, MedSAM: off).
                True / False = force it on / off.
            preload: if True, keep all volumes in RAM (fast with shuffle=True).
                     If False, fall back to caching one volume at a time
                     (low RAM, but slow with shuffling).
        """
        self.pairs = pairs
        self.processor = processor
        self.get_bounding_box_fn = get_bounding_box_fn
        self.patch_size = patch_size
        self.step = step
        self.normalize = normalize
        self.positive_only = positive_only
        self.min_mask_sum = min_mask_sum
        self.preload = preload
        # extra processor arguments; empty = the model's own preprocessing settings
        self.processor_kwargs = {} if image_normalize is None else {"do_normalize": bool(image_normalize)}

        # stores (volume_idx, z, x, y)
        self.patch_index: List[Tuple[int, int, int, int]] = []
        self._n_vessel: List[int] = []   # vessel pixels per indexed patch (for statistics)

        # all volumes in RAM (used when preload=True)
        self.images: List[np.ndarray] = []
        self.masks: List[np.ndarray] = []

        # single-volume cache (used when preload=False)
        self._cached_volume_idx: Optional[int] = None
        self._cached_image: Optional[np.ndarray] = None
        self._cached_mask: Optional[np.ndarray] = None

        self._build_index()

    def _build_index(self):
        """
        Load every volume once, build the patch index, and (if preload=True)
        keep the volumes in RAM so __getitem__ never has to read from disk.
        """
        for volume_idx, (img_path, mask_path) in enumerate(self.pairs):
            img = load_nifti_image(img_path, is_mask=False)
            mask = load_nifti_image(mask_path, is_mask=True)

            if img.shape != mask.shape:
                raise ValueError(
                    f"Shape mismatch for {img_path.name} and {mask_path.name}: "
                    f"{img.shape} vs {mask.shape}"
                )

            coords = build_patch_index_for_volume(
                img.shape,
                patch_size=self.patch_size,
                step=self.step
            )

            for z, x, y in coords:
                n_vessel = int(np.sum(mask[x:x+self.patch_size, y:y+self.patch_size, z]))
                if self.positive_only and n_vessel < self.min_mask_sum:
                    continue
                self.patch_index.append((volume_idx, z, x, y))
                self._n_vessel.append(n_vessel)

            if self.preload:
                self.images.append(img)
                self.masks.append(mask)
            else:
                del img
                del mask

        n_empty = sum(1 for e in self._n_vessel if e == 0)
        print(f"Total patches indexed: {len(self.patch_index)} "
              f"({n_empty} without any vessel pixel, {100 * n_empty / max(len(self.patch_index), 1):.1f}%)")
        if self.preload:
            gb = sum(a.nbytes for a in self.images + self.masks) / 1e9
            print(f"Volumes kept in RAM: {len(self.images)} ({gb:.2f} GB)")

    def __len__(self):
        return len(self.patch_index)

    def _load_volume_if_needed(self, volume_idx: int):
        """
        Only used when preload=False: cache one volume pair at a time.
        """
        if self._cached_volume_idx == volume_idx:
            return

        img_path, mask_path = self.pairs[volume_idx]
        self._cached_image = load_nifti_image(img_path, is_mask=False)
        self._cached_mask = load_nifti_image(mask_path, is_mask=True)
        self._cached_volume_idx = volume_idx

    def __getitem__(self, idx: int):
        volume_idx, z, x, y = self.patch_index[idx]

        if self.preload:
            image = self.images[volume_idx]
            mask = self.masks[volume_idx]
        else:
            self._load_volume_if_needed(volume_idx)
            image = self._cached_image
            mask = self._cached_mask

        # extract 2D patch from slice z
        img_patch = image[x:x+self.patch_size, y:y+self.patch_size, z]
        mask_patch = mask[x:x+self.patch_size, y:y+self.patch_size, z]

        # only needed if an image axis is smaller than the patch size
        img_patch = pad_to_size(img_patch, self.patch_size)
        mask_patch = pad_to_size(mask_patch, self.patch_size)

        if self.normalize:
            img_patch = normalize_image(img_patch)          # -> [0, 1]
        else:
            img_patch = img_patch.astype(np.float32)

        mask_patch = mask_patch.astype(np.uint8)

        # grayscale -> 3 identical channels (H, W, 3) for SAM
        image_for_processor = img_patch
        if image_for_processor.ndim == 2:
            image_for_processor = np.stack([image_for_processor] * 3, axis=-1)

        ground_truth_mask = np.array(mask_patch)

        # prepare image (and, only in "gt_box" mode, the box prompt) for the model
        # do_rescale=False: the image is already in [0, 1]; without this the
        # processor divides by 255 again and SAM sees an almost blank image.
        if self.get_bounding_box_fn is None:
            # prompt-free: no box, no points -> the model only gets the image
            inputs = self.processor(image_for_processor, do_rescale=False,
                                    return_tensors="pt", **self.processor_kwargs)
        else:
            prompt = self.get_bounding_box_fn(ground_truth_mask)   # box from the GT mask
            inputs = self.processor(
                image_for_processor,
                input_boxes=[[prompt]],
                do_rescale=False,
                return_tensors="pt",
                **self.processor_kwargs,
            )

        # remove batch dimension added by processor, and convert float64 -> float32.
        # SamProcessor returns input_boxes as float64; Apple GPUs (MPS) cannot use
        # float64, and CUDA/SAM compute in float32 anyway, so this is safe everywhere.
        inputs = {
            k: (v.float() if v.is_floating_point() else v).squeeze(0)
            for k, v in inputs.items()
        }

        # add ground truth segmentation
        inputs["ground_truth_mask"] = torch.from_numpy(ground_truth_mask).float()

        return inputs


def box_functions(prompt_mode: str):
    """
    Returns (train_box_fn, eval_box_fn) for the chosen prompt mode.

    "none"   -> (None, None): prompt-free, the model only gets the image.
                Nothing from the ground truth is given to the model.
    "gt_box" -> box from the GT mask (training: randomly enlarged by 0-19 px,
                validation/test: tight). Only an upper bound - needs the GT.
    """
    if prompt_mode == "none":
        return None, None
    if prompt_mode == "gt_box":
        return get_bounding_box, partial(get_bounding_box, perturb=False)
    raise ValueError(f"Unknown prompt_mode: {prompt_mode!r} (use 'none' or 'gt_box')")


def create_datasets_and_loaders(
    data_dir: str,
    processor,
    val_ratio: float = 0.2,
    seed: int = 42,
    patch_size: int = 256,
    step: int = 256,
    batch_size: int = 8,
    num_workers: int = 0,
    positive_only: bool = True,
    min_mask_sum: int = 1,
    preload: bool = True,
    prompt_mode: str = "gt_box",
    image_normalize: Optional[bool] = None,
):
    """
    Full pipeline:
    1. find pairs
    2. split train/validation
    3. create datasets
    4. create dataloaders
    """
    pairs = find_data_mask_pairs(data_dir)
    train_pairs, val_pairs = split_train_val(pairs, val_ratio=val_ratio, seed=seed)

    print(f"Train volumes: {len(train_pairs)}")
    print(f"Val volumes:   {len(val_pairs)}", [strip_nii_suffix(img.name) for img, _ in val_pairs])

    train_box_fn, val_box_fn = box_functions(prompt_mode)

    train_dataset = PatchDataset(
        pairs=train_pairs,
        processor=processor,
        get_bounding_box_fn=train_box_fn,
        patch_size=patch_size,
        step=step,
        normalize=True,
        positive_only=positive_only,
        min_mask_sum=min_mask_sum,
        preload=preload,
        image_normalize=image_normalize,
    )

    val_dataset = PatchDataset(
        pairs=val_pairs,
        processor=processor,
        get_bounding_box_fn=val_box_fn,
        patch_size=patch_size,
        step=step,
        normalize=True,
        positive_only=positive_only,
        min_mask_sum=min_mask_sum,
        preload=preload,
        image_normalize=image_normalize,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),   # pinning only helps (and is only supported) on NVIDIA GPUs
        persistent_workers=num_workers > 0,   # create workers ONCE, not at every epoch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),   # pinning only helps (and is only supported) on NVIDIA GPUs
        persistent_workers=num_workers > 0,   # create workers ONCE, not at every epoch
    )

    return train_dataset, val_dataset, train_loader, val_loader


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    ### Test the dataset
    nii = nib.load('sub004.nii.gz')  # or .nii
    # Get image data as a NumPy array
    data = nii.get_fdata()
    print("Shape:", data.shape)
    print("Data type:", data.dtype)
    print("Orientation:", nib.aff2axcodes(nii.affine))

    # Show a middle slice
    slice_idx = data.shape[2] // 2
    plt.imshow(data[:, :, slice_idx], cmap='gray')
    plt.title(f"Slice {slice_idx}")
    plt.axis('off')
    plt.show()
