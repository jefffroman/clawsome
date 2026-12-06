"""music: config parsing and the validations that catch a bad block early.

PUBLIC MIRROR: neutral placeholders only — no real device, path, or agent name.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from claw.config import MusicConfig, _parse_music, _validate_music


def _out(**over):
    d = dict(id="room-a", name="Room A", mpv_device="coreaudio/DeviceA")
    d.update(over)
    return d


def test_absent_block_disables_without_configuring_anything():
    cfg = _parse_music(None)
    assert cfg.enabled is False
    assert cfg.outputs == ()


def test_scalars_are_coerced_to_their_declared_types():
    cfg = _parse_music({
        "enabled": True,
        "library_root": "/tmp/library",
        "mpv_socket": "/tmp/mpv.sock",
        "exposed_to": ["agent-a"],
        "connect_timeout_s": 9,
    })
    assert isinstance(cfg.library_root, Path)
    assert isinstance(cfg.mpv_socket, Path)
    assert cfg.exposed_to == ("agent-a",)
    assert cfg.connect_timeout_s == 9.0


def test_a_misspelled_scalar_key_fails_the_load():
    # The whole point of the strict splat: this block is rendered from one
    # ansible variable into two files, and a silently-dropped key is how the
    # two renders drift apart.
    with pytest.raises(TypeError):
        _parse_music({"enabled": True, "conect_timeout_s": 5})


def test_a_misspelled_output_key_fails_the_load():
    with pytest.raises(TypeError):
        _parse_music({"enabled": True, "outputs": [_out(mpv_devise="x")]})


def test_absent_bluetooth_address_means_no_connect_step():
    cfg = _parse_music({"enabled": True, "outputs": [_out()]})
    assert cfg.outputs[0].bluetooth_address is None
    assert cfg.outputs[0].default is False


def test_by_id_and_default_output():
    cfg = _parse_music({
        "enabled": True,
        "outputs": [_out(), _out(id="room-b", name="Room B", default=True)],
    })
    assert cfg.by_id("room-b").name == "Room B"
    assert cfg.by_id("nope") is None
    assert cfg.default_output.id == "room-b"


def test_no_default_output_is_allowed_at_parse_time():
    cfg = _parse_music({"enabled": True, "outputs": [_out()]})
    assert cfg.default_output is None


# --- validation ---------------------------------------------------------


def _cfg_with(make_cfg, tmp_path, music):
    return make_cfg(tmp_path, music=music)


def test_exposed_to_must_name_a_real_agent(make_cfg, tmp_path):
    music = _parse_music({"enabled": True, "exposed_to": ["ghost"], "outputs": [_out()]})
    with pytest.raises(ValueError, match="unknown agent"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_enabled_with_no_outputs_is_a_config_error(make_cfg, tmp_path):
    music = _parse_music({"enabled": True})
    with pytest.raises(ValueError, match="no outputs"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_duplicate_output_ids_are_refused(make_cfg, tmp_path):
    # Otherwise which speaker answers depends on list order.
    music = _parse_music({"enabled": True, "outputs": [_out(), _out(name="Room A again")]})
    with pytest.raises(ValueError, match="duplicate output id"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_two_defaults_are_refused(make_cfg, tmp_path):
    music = _parse_music({
        "enabled": True,
        "outputs": [_out(default=True), _out(id="room-b", name="Room B", default=True)],
    })
    with pytest.raises(ValueError, match="more than one output marked default"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_a_disabled_block_is_not_validated(make_cfg, tmp_path):
    # A deployment that turned music off should not have to keep its outputs
    # coherent to boot.
    music = MusicConfig(enabled=False, exposed_to=("ghost",))
    _validate_music(_cfg_with(make_cfg, tmp_path, music))


# --- the dj block ------------------------------------------------------

def test_dj_defaults_to_absent_and_off():
    from claw.config import MusicConfig
    assert MusicConfig().dj.enabled is False


def _dj(**over):
    from claw import config as c
    base = dict(enabled=True, tts_uri="tcp://127.0.0.1:10201", voice="house",
                voices={"house": "the house voice"})
    base.update(over)
    return c.DjConfig(**base)


def test_dj_rejects_a_drive_below_unity():
    from claw import config as c
    with pytest.raises(ValueError, match="drive must be >= 1.0"):
        c._validate_dj(_dj(drive=0.8))


def test_dj_rejects_a_positive_peak_ceiling():
    # It is headroom below full scale, not a target to reach for.
    from claw import config as c
    with pytest.raises(ValueError, match="headroom below full"):
        c._validate_dj(_dj(max_true_peak_dbfs=1.0))


@pytest.mark.parametrize("over, message", [
    ({"tts_uri": None}, "tts_uri is required"),
    ({"voices": {}}, "at least one voice"),
    ({"voice": "nobody"}, "must be one of"),
])
def test_an_enabled_dj_needs_a_server_and_a_voice_it_offers(over, message):
    from claw import config as c
    with pytest.raises(ValueError, match=message):
        c._validate_dj(_dj(**over))


def test_a_valid_dj_passes_and_a_disabled_one_is_not_checked():
    from claw import config as c
    c._validate_dj(_dj())
    c._validate_dj(c.DjConfig(enabled=False))


def test_dj_voices_parse_as_a_menu():
    from claw import config as c
    dj = c._parse_dj({"voices": {"house": "the house voice", "guest": None}, "voice": "house"})
    assert dj.voices == {"house": "the house voice", "guest": ""}


def test_dj_block_splats_strictly():
    from claw import config as c
    with pytest.raises(TypeError):
        c._parse_dj({"drve": 2.0})


def test_dj_block_parses_paths_and_numbers():
    from claw import config as c
    dj = c._parse_dj({"enabled": True, "drive": "1.75", "render_dir": "/tmp/x",
                      "pad_ms": "300", "max_true_peak_dbfs": "-2"})
    assert dj.enabled and dj.drive == 1.75 and dj.pad_ms == 300
    assert dj.render_dir == Path("/tmp/x") and dj.max_true_peak_dbfs == -2.0


# --- the loudness block ------------------------------------------------

def test_loudness_defaults_to_unity():
    assert MusicConfig().loudness.normalize is False
    assert _parse_music({"enabled": True}).loudness.normalize is False


def test_loudness_block_parses_numbers():
    ld = _parse_music({"loudness": {
        "normalize": True, "target_lufs": "-13", "boost_ceiling_dbtp": 0,
        "assumed_lufs": -8, "furniture_below_album_lu": 8, "furniture_max_s": 120,
    }}).loudness
    assert ld.normalize is True
    assert ld.target_lufs == -13.0 and isinstance(ld.target_lufs, float)
    assert ld.boost_ceiling_dbtp == 0.0 and ld.furniture_max_s == 120.0


def test_loudness_block_splats_strictly():
    with pytest.raises(TypeError):
        _parse_music({"loudness": {"target_lusf": -13}})


@pytest.mark.parametrize("stale", ["normalize", "target_lufs"])
def test_the_old_top_level_loudness_keys_fail_the_load(stale):
    # They moved under `loudness:`. A stale render must fail rather than play
    # at a level nobody chose.
    with pytest.raises(TypeError):
        _parse_music({"enabled": True, stale: -13 if stale == "target_lufs" else True})


def _enabled_with(loudness):
    return _parse_music({"enabled": True, "outputs": [_out()], "loudness": loudness})


@pytest.mark.parametrize("loudness,message", [
    ({"boost_ceiling_dbtp": 0.5}, "boost itself would clip"),
    ({"target_lufs": 3}, "target_lufs is in LUFS"),
    ({"assumed_lufs": 0}, "assumed_lufs is in LUFS"),
    ({"furniture_max_s": 0}, "furniture_max_s must be > 0"),
    ({"furniture_below_album_lu": -8}, "furniture_below_album_lu must be > 0"),
])
def test_loudness_values_that_cannot_mean_what_they_say_are_refused(
    make_cfg, tmp_path, loudness, message
):
    with pytest.raises(ValueError, match=message):
        _validate_music(_cfg_with(make_cfg, tmp_path, _enabled_with(loudness)))


def test_loudness_is_validated_even_while_normalisation_is_off(make_cfg, tmp_path):
    # The furniture thresholds apply to every shuffle, and a bad target found
    # on the day someone switches normalisation on is the worst time.
    music = _enabled_with({"normalize": False, "boost_ceiling_dbtp": 2})
    with pytest.raises(ValueError, match="boost itself would clip"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))



# --- the candidates block ----------------------------------------------

def test_candidates_block_parses_and_splats_strictly():
    c = _parse_music({"candidates": {"fresh_hours": "48", "exclude_genres": ["Speech"],
                                     "pool_factor": 2, "max_tracks": "40"}}).candidates
    assert c.fresh_hours == 48.0 and c.exclude_genres == ("Speech",) and c.max_tracks == 40
    with pytest.raises(TypeError):
        _parse_music({"candidates": {"fresh_hour": 48}})


@pytest.mark.parametrize("candidates,message", [
    ({"pool_factor": 0.5}, "pool_factor must be >= 1"),
    ({"fresh_hours": -1}, "fresh_hours must be >= 0"),
    ({"max_tracks": 0}, "max_tracks must be >= 1"),
])
def test_candidates_values_that_cannot_work_are_refused(make_cfg, tmp_path, candidates, message):
    music = _parse_music({"enabled": True, "outputs": [_out()], "candidates": candidates})
    with pytest.raises(ValueError, match=message):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_device_volume_is_absent_unless_configured():
    cfg = _parse_music({"enabled": True, "outputs": [_out(), _out(id="room-b", device_volume=100)]})
    assert cfg.outputs[0].device_volume is None
    assert cfg.outputs[1].device_volume == 100


@pytest.mark.parametrize("bad", [101, -1, 50.5, True, "100"])
def test_a_device_volume_outside_0_to_100_fails_the_load(make_cfg, tmp_path, bad):
    music = _parse_music({"enabled": True, "outputs": [_out(device_volume=bad)]})
    with pytest.raises(ValueError, match="device_volume"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


# --- the hls output -------------------------------------------------------

def _hls_out(**over):
    d = dict(id="remote", name="Remote", kind="hls")
    d.update(over)
    return d


def _hls_music(outputs=None, **hls):
    block = {"enabled": True, "base_url": "http://host.example:1234", **hls}
    return _parse_music({
        "enabled": True,
        "outputs": outputs if outputs is not None else [_out(default=True), _hls_out()],
        "hls": block,
    })


def test_hls_block_defaults_off_and_parses_types():
    assert MusicConfig().hls.enabled is False
    m = _hls_music(segment_s=4, dir="/x/hls", title="My Radio")
    assert m.hls.segment_s == 4.0 and isinstance(m.hls.segment_s, float)
    assert m.hls.dir == Path("/x/hls") and m.hls.title == "My Radio"
    assert [o.id for o in m.speakers] == ["room-a"]
    assert m.hls_output.id == "remote"


def test_hls_block_splats_strictly():
    with pytest.raises(TypeError):
        _parse_music({"hls": {"enabled": True, "segmnet_s": 6}})


def _served(make_cfg, tmp_path, music):
    from claw.config import HttpApiConfig
    return make_cfg(tmp_path, music=music, http_api=HttpApiConfig(enabled=True))


def test_a_valid_hls_setup_passes(make_cfg, tmp_path):
    _validate_music(_served(make_cfg, tmp_path, _hls_music()))


def test_hls_needs_the_ingress_that_serves_it(make_cfg, tmp_path):
    with pytest.raises(ValueError, match="http_api is not"):
        _validate_music(_cfg_with(make_cfg, tmp_path, _hls_music()))


def test_a_speaker_still_needs_an_mpv_device(make_cfg, tmp_path):
    music = _parse_music({"enabled": True, "outputs": [_out(mpv_device="")]})
    with pytest.raises(ValueError, match="needs an mpv_device"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_an_unknown_kind_is_refused(make_cfg, tmp_path):
    music = _parse_music({"enabled": True, "outputs": [_out(kind="bluetooth")]})
    with pytest.raises(ValueError, match="kind must be"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


@pytest.mark.parametrize("extra", [
    {"mpv_device": "coreaudio/X"}, {"device_volume": 80},
    {"bluetooth_address": "00-11-22-33-44-55"}, {"coreaudio_name": "X"},
])
def test_an_hls_output_has_no_device_properties(make_cfg, tmp_path, extra):
    music = _hls_music([_out(default=True), _hls_out(**extra)])
    with pytest.raises(ValueError, match="an hls output has no"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_an_hls_output_cannot_be_the_default(make_cfg, tmp_path):
    music = _hls_music([_out(), _hls_out(default=True)])
    with pytest.raises(ValueError, match="cannot be the default"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_two_hls_outputs_are_refused(make_cfg, tmp_path):
    music = _hls_music([_out(default=True), _hls_out(), _hls_out(id="remote-2")])
    with pytest.raises(ValueError, match="more than one hls output"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


def test_an_hls_output_needs_hls_enabled(make_cfg, tmp_path):
    music = _parse_music({"enabled": True, "outputs": [_out(default=True), _hls_out()]})
    with pytest.raises(ValueError, match="hls.enabled is false"):
        _validate_music(_cfg_with(make_cfg, tmp_path, music))


@pytest.mark.parametrize("over,message", [
    ({"base_url": "host:1234"}, "base_url"),
    ({"title": "  "}, "title"),
    ({"segment_s": 0}, "segment_s"),
    ({"idle_close_s": -1}, "idle_close_s"),
])
def test_hls_values_that_cannot_work_are_refused(make_cfg, tmp_path, over, message):
    with pytest.raises(ValueError, match=message):
        _validate_music(_cfg_with(make_cfg, tmp_path, _hls_music(**over)))


def test_hls_enabled_without_an_hls_output_is_refused(make_cfg, tmp_path):
    with pytest.raises(ValueError, match="no output has kind: hls"):
        _validate_music(_cfg_with(make_cfg, tmp_path, _hls_music([_out(default=True)])))
