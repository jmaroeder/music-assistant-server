"""Tests for the PCM format a stream url declares to the player that decodes it."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

import numpy as np
import pytest
from aioslimproto.client import SlimClient
from music_assistant_models.enums import ContentType, MediaType
from music_assistant_models.media_items import AudioFormat
from music_assistant_models.player import PlayerMedia

from music_assistant.controllers.streams.audio import StreamsAudio, parse_declared_pcm_format
from music_assistant.helpers.audio import (
    create_streaming_wave_header,
    get_ffmpeg_stream,
    get_mime_type,
)
from tests.controllers.streams.route_rig import (
    BASE_URL,
    ITEM_ID,
    PCM_16,
    PLAYER_ID,
    QUEUE_ID,
    SESSION_ID,
    SingleItemRig,
    make_tone,
)

WAV_16 = AudioFormat(content_type=ContentType.WAV, sample_rate=44100, bit_depth=16)
PCM_24 = AudioFormat(content_type=ContentType.PCM_S24LE, sample_rate=44100, bit_depth=24)
WAV_24 = AudioFormat(content_type=ContentType.WAV, sample_rate=44100, bit_depth=24)
CODEC_24 = "codec=pcm;rate=44100;bitrate=24;channels=2"
# the codec details a slimproto player gets: format, sample size, rate, channels, endianness
CODEC_DETAILS_24 = b"p2321"
CODEC_DETAILS_16 = b"p1321"
WAVE_HEADER_SIZE = 44


def _codec_details(url: str) -> bytes:
    """Return the codec details a slimproto player is told for the stream at the given url."""
    format_str = url.rsplit(".", maxsplit=1)[-1].split("?", maxsplit=1)[0]
    return SlimClient._parse_codc(MagicMock(), get_mime_type(format_str))


def _media() -> PlayerMedia:
    """Return the media of the track the rig's player is asked to play."""
    return PlayerMedia(
        uri="library://track/1",
        media_type=MediaType.TRACK,
        queue_item_id=ITEM_ID,
        queue_session_id=SESSION_ID,
        source_id=QUEUE_ID,
    )


def _streams_audio() -> StreamsAudio:
    """Return a StreamsAudio with everything but its config mocked out."""
    audio = StreamsAudio(MagicMock())
    audio.mass.config.get_protocol_value.return_value = "stereo"
    return audio


def _hi_res_player() -> MagicMock:
    """Return a player that takes wav in 16 and 24 bit at 44.1 kHz, like a SqueezeESP32."""
    player = MagicMock()
    player.get_supported_sample_rates.return_value = [(44100, 16), (44100, 24)]
    return player


def _pcm_samples(pcm: bytes, bit_depth: int) -> np.ndarray:
    """
    Return the samples of a little-endian pcm stream as numbers.

    :param pcm: The samples of one channel, packed little-endian.
    :param bit_depth: The number of bits every sample is stored in.
    """
    if bit_depth == 16:
        return np.frombuffer(pcm, dtype="<i2").astype(np.int64)
    packed = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3).astype(np.int64)
    values = packed[:, 0] + (packed[:, 1] << 8) + (packed[:, 2] << 16)
    return np.where(values >= 1 << 23, values - (1 << 24), values)


async def _chunks(audio_input: AsyncGenerator[bytes]) -> bytes:
    """Return all the audio of an encode."""
    return b"".join([chunk async for chunk in audio_input])


async def test_a_pcm_stream_url_declares_the_format_its_player_decodes() -> None:
    """A player that reads its pcm format from the url is handed the format it gets."""
    rig = SingleItemRig(make_tone(2, PCM_24), duration=2, pcm_format=PCM_24, output_format=WAV_24)
    rig.player.flow_mode = False
    rig.player.declares_pcm_format_in_stream_url = True
    rig.player.output_codec_for.return_value = ContentType.WAV

    url = await rig.ctrl.resolve_stream_url(PLAYER_ID, _media())

    assert url == f"{BASE_URL}/single/{SESSION_ID}/{QUEUE_ID}/{ITEM_ID}/{PLAYER_ID}.wav;{CODEC_24}"
    assert _codec_details(url) == CODEC_DETAILS_24


async def test_a_pcm_url_is_left_plain_for_a_player_that_does_not_read_it() -> None:
    """A player that is not sensitive to this keeps the plain codec url it always had."""
    rig = SingleItemRig(make_tone(2, PCM_24), duration=2, pcm_format=PCM_24, output_format=WAV_24)
    rig.player.flow_mode = False
    rig.player.declares_pcm_format_in_stream_url = False
    rig.player.output_codec_for.return_value = ContentType.WAV

    url = await rig.ctrl.resolve_stream_url(PLAYER_ID, _media())

    assert url == f"{BASE_URL}/single/{SESSION_ID}/{QUEUE_ID}/{ITEM_ID}/{PLAYER_ID}.wav"


async def test_a_16_bit_pcm_stream_url_declares_16_bit() -> None:
    """The url declares the format the player gets, not the deepest one it could take."""
    rig = SingleItemRig(make_tone(2), duration=2, pcm_format=PCM_16, output_format=WAV_16)
    rig.player.flow_mode = False
    rig.player.declares_pcm_format_in_stream_url = True
    rig.player.output_codec_for.return_value = ContentType.WAV

    url = await rig.ctrl.resolve_stream_url(PLAYER_ID, _media())

    assert url.endswith(".wav;codec=pcm;rate=44100;bitrate=16;channels=2")
    assert _codec_details(url) == CODEC_DETAILS_16


@pytest.mark.parametrize(
    ("format_str", "expected"),
    [
        (f"wav;{CODEC_24}", (44100, 24, 2)),
        ("wav", (None, None, None)),
        ("s24le", (None, None, None)),
        ("flac", (None, None, None)),
        ("wav;codec=pcm;rate=abc;bitrate=;", (None, None, None)),
    ],
)
def test_parse_declared_pcm_format(format_str: str, expected: tuple[int | None, ...]) -> None:
    """The pcm parameters of a format string are read, and garbage is left alone."""
    assert parse_declared_pcm_format(format_str) == expected


@pytest.mark.parametrize("source_bit_depth", [16, 24, 32])
async def test_the_encode_follows_the_pcm_format_the_url_declared(source_bit_depth: int) -> None:
    """Audio behind a url that declares 24 bit comes out as 24 bit, header and samples alike."""
    output_format = await _streams_audio().get_output_format(
        f"wav;{CODEC_24}", _hi_res_player(), 44100, 32, MediaType.TRACK, source_bit_depth
    )
    assert output_format.bit_depth == 24

    header = create_streaming_wave_header(output_format)
    source_pcm = make_tone(1, PCM_16)

    async def source_chunks() -> AsyncGenerator[bytes]:
        for start in range(0, len(source_pcm), 4096):
            yield source_pcm[start : start + 4096]

    body = await _chunks(get_ffmpeg_stream(source_chunks(), PCM_16, output_format))

    assert body.startswith(header)
    assert int.from_bytes(header[34:36], "little") == 24
    payload = body[len(header) :]
    assert len(payload) == 44100 * 2 * 3
    source = np.frombuffer(make_tone(1, PCM_16), dtype="<i2")
    # framing the payload at the width the url declares gives back the audio that went in
    assert np.allclose(_pcm_samples(payload, 24) / 256, source, atol=8)


async def test_a_url_without_pcm_parameters_is_not_narrowed_by_the_source() -> None:
    """Without a declaration the source depth still decides, as it always did."""
    output_format = await _streams_audio().get_output_format(
        "wav", _hi_res_player(), 44100, 32, MediaType.TRACK, 16
    )

    assert output_format.bit_depth == 16


def test_a_pcm_stream_framed_at_the_wrong_width_is_no_longer_music() -> None:
    """What a firmware does to 24 bit samples when it is told they are 16 bit."""
    payload = make_tone(1, PCM_24)
    true_samples = _pcm_samples(payload, 24)
    # a firmware told the samples are 16 bit frames the stream four bytes wide
    heard = np.frombuffer(payload[: len(payload) // 4 * 4], dtype="<i2").astype(np.int64)

    assert len(heard) * 2 == len(true_samples) * 3
    assert abs(np.corrcoef(heard[: len(true_samples)], true_samples)[0, 1]) < 0.2


async def test_the_pcm_a_player_fetches_is_framed_as_its_url_declares() -> None:
    """The header and the samples of a stream match the pcm parameters in its url."""
    rig = SingleItemRig(make_tone(2, PCM_24), duration=2, pcm_format=PCM_24, output_format=WAV_24)
    rig.player.declares_pcm_format_in_stream_url = True
    rig.player.output_codec_for.return_value = ContentType.WAV
    rig.fmt = (await rig.ctrl.resolve_stream_url(PLAYER_ID, _media())).rsplit(".", maxsplit=1)[-1]
    await rig.decode()

    _, body = await rig.fetch()

    sample_bytes = (_codec_details(BASE_URL + "/" + rig.fmt)[1] - ord("0")) + 1
    assert int.from_bytes(body[34:36], "little") == sample_bytes * 8
    assert (len(body) - WAVE_HEADER_SIZE) % (sample_bytes * 2) == 0
