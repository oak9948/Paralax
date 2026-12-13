"""Frames for SAM 2 read from disk as they are needed, instead of all up front.

SAM 2's loader holds every frame of a view as a 1024x1024 float32 tensor: about
12 MB a frame, 10 GB for one view of a match at 5 fps. With unified memory (Apple
Silicon) that competes with the GPU and pushes a 16 GB Mac deep into swap.
Propagation visits frames in order and reads each one once per object batch, so a
small cache loses almost nothing: a JPEG decode is ~10 ms against hundreds for the
image encoder. Values are identical to SAM 2's own loader."""
from __future__ import annotations

import os
from collections import OrderedDict


class LazyFrames:
    """Indexable like SAM 2's frame tensor: ``frames[i]`` is a normalized CPU
    (3, size, size) float32 tensor."""

    def __init__(self, folder: str, image_size: int, mean, std, keep: int = 8):
        import torch
        names = [p for p in os.listdir(folder)
                 if os.path.splitext(p)[-1].lower() in (".jpg", ".jpeg")]
        names.sort(key=lambda p: int(os.path.splitext(p)[0]))
        if not names:
            raise RuntimeError(f"no images found in {folder}")
        self.paths = [os.path.join(folder, n) for n in names]
        self.image_size, self.keep = image_size, keep
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.cache: OrderedDict = OrderedDict()
        self.video_height = self.video_width = None
        self[0]                                       # fills the video size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from sam2.utils.misc import _load_img_as_tensor
        i = int(i)
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        img, self.video_height, self.video_width = _load_img_as_tensor(self.paths[i], self.image_size)
        img = ((img - self.mean) / self.std).float()
        self.cache[i] = img
        while len(self.cache) > self.keep:
            self.cache.popitem(last=False)
        return img


def install_lazy_frames() -> None:
    """Make SAM 2's video predictor read JPEG folders through LazyFrames.
    Anything else (a video file) still goes to SAM 2's own loader."""
    import sam2.sam2_video_predictor as svp
    if getattr(svp.load_video_frames, "_frc_lazy", False):
        return
    original = svp.load_video_frames

    def load(video_path, image_size, offload_video_to_cpu, img_mean=(0.485, 0.456, 0.406),
             img_std=(0.229, 0.224, 0.225), **kw):
        if isinstance(video_path, str) and os.path.isdir(video_path):
            f = LazyFrames(video_path, image_size, img_mean, img_std)
            return f, f.video_height, f.video_width
        return original(video_path=video_path, image_size=image_size,
                        offload_video_to_cpu=offload_video_to_cpu,
                        img_mean=img_mean, img_std=img_std, **kw)

    load._frc_lazy = True
    svp.load_video_frames = load
