import pytest

from KernelGenerate.tiling import TileConfig, choose_tile_config, fixed_tile_config, wave_efficiency


def test_small_shapes_use_small_tiles():
    cfg = choose_tile_config(16, 16, 16)
    assert cfg.block_m == 16
    assert cfg.block_n == 16
    assert cfg.block_k == 16
    assert cfg.num_warps == 2


def test_large_square_shape_uses_larger_tiles():
    cfg = choose_tile_config(1024, 1024, 1024)
    assert cfg.block_m == 128
    assert cfg.block_n == 128
    assert cfg.block_k == 32
    assert cfg.num_warps == 8
    assert cfg.num_stages == 3


def test_skinny_output_keeps_narrow_tile():
    cfg = choose_tile_config(2048, 16, 512)
    assert cfg.block_m == 128
    assert cfg.block_n == 16


def test_medium_dimensions_use_matching_tile_sizes():
    cfg = choose_tile_config(64, 64, 64)
    assert cfg.block_m == 32
    assert cfg.block_n == 32


def test_deep_reduction_uses_wider_k_block_within_shared_memory():
    assert choose_tile_config(64, 64, 512).block_k == 64
    assert choose_tile_config(64, 64, 128).block_k == 32
    large = choose_tile_config(1024, 1024, 1024)
    used = (large.block_m * large.block_k + large.block_k * large.block_n) * 4 * large.num_stages
    assert used <= 96 * 1024


def test_fixed_config_is_valid_baseline():
    assert fixed_tile_config() == TileConfig(128, 128, 32, 8, 3)


def test_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        choose_tile_config(0, 16, 16)
    with pytest.raises(ValueError):
        TileConfig(17, 16, 16, 4, 2).validate()


def test_tile_config_reports_shared_memory_and_grid():
    config = TileConfig(128, 128, 32, 8, 3).validate()
    assert config.shared_memory_bytes == 96 * 1024
    assert config.grid_size(129, 257) == (2, 3)


def test_matrix_shape_classification_and_aspect_ratio():
    from KernelGenerate.tiling import MatrixShape, TilePolicy, wave_efficiency

    assert MatrixShape(2048, 128, 256).classification == "tall"
    assert MatrixShape(128, 2048, 256).classification == "wide"
    assert MatrixShape(16, 1024, 512).classification == "skinny"
    assert MatrixShape(128, 128, 128).classification == "square"
    assert MatrixShape(256, 128, 64).aspect_ratio == 2
    assert TilePolicy.SHAPE_AWARE.value == "shape_aware"


def test_wave_efficiency_reflects_tail_wave_utilization():
    config = TileConfig(128, 128, 32, 8, 3)
    assert wave_efficiency(128, 128, config, num_sms=1) == 1.0
    assert wave_efficiency(129, 128, config, num_sms=80) < 0.1
    assert wave_efficiency(1024, 1024, config, num_sms=8) == 1.0


def test_transformer_ffn_lookup_and_generic_fallback():
    cfg = choose_tile_config(512, 3072, 768)
    assert (cfg.block_m, cfg.block_n, cfg.block_k) == (128, 128, 32)
    fallback = choose_tile_config(511, 3072, 768)
    assert fallback is not cfg
