import pytest
from conftest import DATA, write_video

from app.vision import media as M


def test_sniff_formats():
    assert M.sniff_format(b"\xff\xd8\xff\xe0" + b"0" * 60) == ("image", "jpeg")
    assert M.sniff_format(b"\x89PNG\r\n\x1a\n" + b"0" * 56) == ("image", "png")
    assert M.sniff_format(b"\x00\x00\x00\x18ftypisom" + b"0" * 52) == ("video", "mp4")
    assert M.sniff_format(b"\x1a\x45\xdf\xa3" + b"\x00" * 20 + b"webm" + b"\x00" * 36) == ("video", "webm")
    assert M.sniff_format(b"GIF89a" + b"0" * 58) is None


def test_valid_image_and_video(tmp_path):
    info = M.validate_upload(DATA / "victory.jpg", "image/jpeg", 10**7)
    assert info.kind == "image"
    frames = M.decode_image(DATA / "victory.jpg", info, 4096)
    assert len(frames) == 1 and info.width > 0
    v = write_video(tmp_path / "v.mp4", frames=20)
    vi = M.validate_upload(v, "video/mp4", 10**7)
    frames = M.decode_video(v, vi, 8.0, 6)
    assert vi.frame_count == 20 and len(frames) == 20 and vi.duration_s > 1.0


@pytest.mark.parametrize("mime,code", [("application/pdf", "unsupported_type"), ("video/mp4", "type_mismatch")])
def test_rejects_wrong_types(mime, code):
    with pytest.raises(M.MediaValidationError) as e:
        M.validate_upload(DATA / "victory.jpg", mime, 10**7)
    assert e.value.code == code


def test_rejects_disguised_file(tmp_path):
    p = tmp_path / "fake.mp4"
    p.write_bytes(b"this is not a video at all" * 10)
    with pytest.raises(M.MediaValidationError) as e:
        M.validate_upload(p, "video/mp4", 10**7)
    assert e.value.code == "unrecognized_format"


def test_rejects_empty_and_large(tmp_path):
    p = tmp_path / "empty.jpg"
    p.write_bytes(b"")
    with pytest.raises(M.MediaValidationError, match="empty"):
        M.validate_upload(p, "image/jpeg", 10)
    with pytest.raises(M.MediaValidationError) as e:
        M.validate_upload(DATA / "victory.jpg", "image/jpeg", 100)
    assert e.value.code == "file_too_large"


def test_rejects_too_long_and_too_short(tmp_path):
    long = write_video(tmp_path / "long.mp4", frames=200, fps=15)
    info = M.validate_upload(long, "video/mp4", 10**8)
    with pytest.raises(M.MediaValidationError) as e:
        M.decode_video(long, info, max_seconds=5.0, min_frames=6)
    assert e.value.code == "video_too_long"
    short = write_video(tmp_path / "short.mp4", frames=3)
    info = M.validate_upload(short, "video/mp4", 10**8)
    with pytest.raises(M.MediaValidationError) as e:
        M.decode_video(short, info, max_seconds=5.0, min_frames=6)
    assert e.value.code == "video_too_short"
