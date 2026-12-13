"""SAM 2 on a Mac: lazy frames and the MPS memory attention match SAM 2's own."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sam2")


def test_lazy_frames_match_sam2_loader(tmp_path):
    import cv2
    import numpy as np
    from sam2.utils.misc import load_video_frames
    from web.field.sam2_frames import LazyFrames
    rng = np.random.default_rng(0)
    for i in range(4):
        cv2.imwrite(str(tmp_path / f"{i:05d}.jpg"), rng.integers(0, 255, (60, 90, 3), dtype="uint8"))
    ref, h, w = load_video_frames(str(tmp_path), 64, True, compute_device=torch.device("cpu"))
    lazy = LazyFrames(str(tmp_path), 64, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), keep=2)
    assert (len(lazy), lazy.video_height, lazy.video_width) == (4, h, w)
    for i in (3, 0, 2, 1, 3):
        assert torch.allclose(lazy[i], ref[i], atol=1e-5)
    assert len(lazy.cache) == 2


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_attention_matches_sam2():
    from sam2.modeling.sam import transformer as T
    from web.field.sam2_mps import install_mps_attention
    original = T.RoPEAttention.forward
    torch.manual_seed(0)
    m = T.RoPEAttention(embedding_dim=256, num_heads=1, dropout=0.0, kv_in_dim=64, rope_k_repeat=True,
                        feat_sizes=(16, 16)).to("mps").eval()
    q = torch.randn(3, 256, 256, device="mps")
    k = torch.randn(3, 256 * 4 + 12, 64, device="mps")
    v = torch.randn(3, 256 * 4 + 12, 64, device="mps")
    try:
        with torch.inference_mode():
            want = original(m, q, k, v, num_k_exclude_rope=12)
            assert install_mps_attention()
            got = m(q, k, v, num_k_exclude_rope=12)
    finally:
        T.RoPEAttention.forward = original
    assert torch.allclose(got, want, atol=1e-4)
