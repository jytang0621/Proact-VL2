"""Cut standard-format records into per-second SFT clips.

``build_finals`` runs three JSONL -> JSONL steps on each source:

1. ``split_speakers_user_query``: one record per speaker in ``speakers``, with
   ``active_speaker: {"name", "persona": [...]}`` and ``peer_timing``. That
   speaker's annotations get ``role: "assistant"``; every other speaker's get
   ``role: "user"`` and are shifted one second later (prompt-visible peer
   timing). An annotation ``query`` becomes a separate one-second
   ``{"query", "speaker": "user", "role": "user", "start", "end"}`` entry.
2. ``split_text_into_seconds``: each text annotation is split into one-second
   annotations with its words divided evenly.
3. ``split_clips``: windows of ``clip_duration`` seconds every
   ``clip_duration - clip_overlap`` seconds (shorter than ``min_duration`` are
   skipped), written grouped by active-rate band (``ACTIVE_RATE_BANDS``,
   lowest band first; input order within a band). ``build_subset`` keeps the
   first clip per window, so this order decides which speaker it keeps.

A clip record::

    {
        "video_path": str,
        "video_begin": int,
        "video_end": int,
        "video_duration": int,            # video_end - video_begin
        "active_speaker": {"name": str, "persona": str},  # one persona variant
        "metadata": {"tag": str, "dataset_name": str, ...},
        "peer_timing": dict,              # PROMPT_VISIBLE_TIMING
        "annotations": [                  # sorted by (start, end, role)
            {"role": "assistant", "speaker": str, "start": int, "end": int, "text": str},
            {"role": "user", "speaker": str, "start": int, "end": int, "text": str},
            {"role": "user", "speaker": "user", "start": int, "end": int, "query": str},
        ],
        "history": str,                   # only when nonempty
    }

Every second of the clip has an assistant annotation; silent seconds carry
``DEFAULT_SILENCE_TEXT``. ``history`` holds the up to ``history_duration``
seconds before the clip as ``[ASSISTANT]: ...``, ``[<speaker>]: ...``, and
``[USER]: ...`` lines.
"""
import copy
import hashlib
import math
import re

from data_pipeline.common.files import iter_jsonl, write_jsonl
from data_pipeline.common.numbers import require_finite
from proactvl.eval.peer_timing import PROMPT_VISIBLE_TIMING as PEER_TIMING
from proactvl.utils.constants import DEFAULT_SILENCE_TEXT


# SFT text cleaning replaces only these tags with a space and collapses all
# whitespace; the RL and eval builders use ``common.text.strip_prosody``.
SPECIAL_TOKENS_TO_STRIP = (
    "<|laugh|>",
    "<|elongated|>",
    "<|short_break|>",
    "<|long_break|>",
)
# Clips are written grouped by active-rate band, in this order. A rate equal
# to both bounds selects the band; otherwise the band is (low, high].
ACTIVE_RATE_BANDS = ((0.0, 0.0), (0.0, 0.3), (0.3, 0.7), (0.7, 1.0))


def normalize_standard_record_timing(record):
    """Return a deep copy of a standard record on an integer timeline.

    ``video_begin`` is rounded up and ``video_end`` (or ``video_duration``)
    down, and ``video_duration`` is set to their difference. Annotations
    marked ``active: false`` or outside the record are dropped; the rest get
    integer ``start``/``end`` (start rounded up, at least one second long)
    clipped to the record.
    Non-finite or reversed timing raises ``ValueError``.
    """

    if not isinstance(record, dict):
        raise ValueError('record must be an object')
    normalized = copy.deepcopy(record)
    raw_begin = require_finite(record.get('video_begin', 0), 'video_begin', numbers_only=True)
    raw_end = require_finite(
        record.get('video_end', record.get('video_duration')),
        'video_end',
        numbers_only=True,
    )
    record_begin = math.ceil(raw_begin)
    record_end = math.floor(raw_end)
    if record_end <= record_begin:
        raise ValueError('normalized video_end must be greater than video_begin')

    annotations = record.get('annotations')
    if not isinstance(annotations, list):
        raise ValueError('annotations must be a list')
    normalized_annotations = []
    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, dict):
            raise ValueError(f'annotation {index} must be an object')
        if annotation.get('active', True) is False:
            continue
        raw_start = require_finite(annotation.get('start'), f'annotation {index}.start', numbers_only=True)
        raw_stop = require_finite(annotation.get('end'), f'annotation {index}.end', numbers_only=True)
        if raw_stop <= raw_start:
            raise ValueError(f'annotation {index}.end must be greater than start')
        if raw_stop <= raw_begin or raw_start >= raw_end:
            continue
        start = max(record_begin, math.ceil(raw_start))
        stop = min(record_end, max(start + 1, math.ceil(raw_stop)))
        if stop <= start:
            continue
        item = copy.deepcopy(annotation)
        item['start'] = start
        item['end'] = stop
        normalized_annotations.append(item)

    normalized['video_begin'] = record_begin
    normalized['video_end'] = record_end
    normalized['video_duration'] = record_end - record_begin
    normalized['annotations'] = normalized_annotations
    return normalized


def clean_annotation_text(text):
    """Replace ``SPECIAL_TOKENS_TO_STRIP`` with spaces, collapse whitespace, and strip."""
    if text is None:
        return ""
    cleaned = text
    for token in SPECIAL_TOKENS_TO_STRIP:
        cleaned = cleaned.replace(token, " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def clean_persona_field(persona):
    if isinstance(persona, list):
        return [clean_annotation_text(item) for item in persona if clean_annotation_text(item)]
    if isinstance(persona, str):
        return clean_annotation_text(persona)
    return persona


def clean_ann_record(ann):
    ann = ann.copy()
    if 'history' in ann:
        ann['history'] = clean_annotation_text(ann['history'])
    if 'active_speaker' in ann and isinstance(ann['active_speaker'], dict) and 'persona' in ann['active_speaker']:
        ann['active_speaker'] = ann['active_speaker'].copy()
        ann['active_speaker']['persona'] = clean_persona_field(ann['active_speaker']['persona'])
    if 'speakers' in ann and isinstance(ann['speakers'], dict):
        cleaned_speakers = {}
        for speaker_name, speaker_info in ann['speakers'].items():
            cleaned_info = speaker_info.copy()
            if 'persona' in cleaned_info:
                cleaned_info['persona'] = clean_persona_field(cleaned_info['persona'])
            cleaned_speakers[speaker_name] = cleaned_info
        ann['speakers'] = cleaned_speakers
    return ann


def split_speakers_user_query(input_file, output_file):
    write_jsonl(output_file, _split_speakers_records(input_file))


def _split_speakers_records(input_file):
    for source_record in iter_jsonl(input_file):
        ann = clean_ann_record(source_record)
        speakers = ann['speakers']
        for speaker_name, speaker_info in speakers.items():
            new_ann = {
                'video_path': ann['video_path'],
                'video_begin': ann['video_begin'],
                'video_end': ann['video_end'],
                'video_duration': ann['video_duration'],
                'active_speaker': {
                    'name': speaker_name,
                    'persona': speaker_info['persona'],
                },
                'metadata': ann['metadata'],
                'peer_timing': PEER_TIMING.copy(),
                'annotations': []
            }
            for source_segment in ann['annotations']:
                segment = source_segment.copy()
                if 'query' in segment:
                    query_start = max(ann['video_begin'], segment['start'])
                    query_end = min(ann['video_end'], query_start + 1)
                    if query_end > query_start:
                        new_ann['annotations'].append({
                            'query': segment['query'],
                            'speaker': 'user',
                            'role': 'user',
                            'start': query_start,
                            'end': query_end,
                        })
                    segment.pop('query')
                if segment['speaker'] == speaker_name:
                    new_segment = segment.copy()
                    new_segment['role'] = 'assistant'
                else:
                    new_segment = segment.copy()
                    new_segment['role'] = 'user'
                    new_segment['start'] += 1
                    new_segment['end'] += 1
                    new_segment['start'] = max(ann['video_begin'], new_segment['start'])
                    new_segment['end'] = min(ann['video_end'], new_segment['end'])
                if new_segment['end'] > new_segment['start']:
                    new_ann['annotations'].append(new_segment)
            yield new_ann


def split_text_into_segments(text, n_segments):
    """Split the words of ``text`` into at most ``n_segments`` near-equal groups."""
    words = text.split()
    total_words = len(words)
    if total_words == 0:
        return []
    if n_segments <= 0:
        raise ValueError("n_segments must be greater than 0")
    if n_segments > total_words:
        n_segments = total_words
    base_size = total_words // n_segments
    remainder = total_words % n_segments
    segments = []
    start = 0
    for i in range(n_segments):
        end = start + base_size + (1 if i < remainder else 0)

        segments.append(' '.join(words[start:end]))
        start = end
    return segments


def sentence_to_seconds(item):
    new_annotations = []
    if item['role'] == 'user' and item['speaker'] == 'user' and 'query' in item:
        item = item.copy()
        item['query'] = clean_annotation_text(item['query'])
        if not item['query']:
            return new_annotations
        new_annotations.append(item)
        return new_annotations
    item = item.copy()
    item['text'] = clean_annotation_text(item.get('text', ''))
    text = item['text']
    if not text.strip():
        return new_annotations
    duration = int(item['end'] - item['start'])
    if duration <= 0:
        return new_annotations
    text_chunks = split_text_into_segments(text, duration)
    for i, chunk in enumerate(text_chunks):
        start_time = item['start'] + i
        end_time = start_time + 1
        new_item = {
            'speaker': item['speaker'],
            'role': item['role'],
            'start': start_time,
            'end': end_time,
            'text': chunk,
        }
        new_annotations.append(new_item)
    return new_annotations


def split_text_into_seconds(input_file, output_file):
    write_jsonl(output_file, _split_text_records(input_file))


def _split_text_records(input_file):
    for source_record in iter_jsonl(input_file):
        ann = clean_ann_record(source_record)
        new_annotations = []
        for item in ann['annotations']:
            new_annotations.extend(sentence_to_seconds(item))
        ann['annotations'] = sorted(
            new_annotations,
            key=lambda item: (
                item['start'],
                item['end'],
                1 if item.get('role') == 'assistant' else 0,
            ),
        )
        yield ann


def choose_persona(personas, video_path, video_begin, speaker_name):
    """Pick one persona variant, deterministically per (video, clip start, speaker)."""
    if not personas:
        return ""
    if isinstance(personas, str):
        return personas
    key = f"{video_path}|{video_begin}|{speaker_name}".encode("utf-8")
    return personas[int(hashlib.md5(key).hexdigest(), 16) % len(personas)]


def extract_ann_clip(ann, video_begin, video_end, history_begin):
    """Return ``(clip record, active rate)`` for ``[video_begin, video_end)``.

    The active rate is the fraction of seconds with non-silent assistant text.
    """
    clip_duration = video_end - video_begin
    speaker_name = ann['active_speaker']['name']
    chosen_persona = choose_persona(
        ann['active_speaker']['persona'], ann['video_path'], video_begin, speaker_name
    )
    res = {
        'video_path': ann['video_path'],
        'video_begin': video_begin,
        'video_end': video_end,
        'video_duration': clip_duration,
        'active_speaker': {
            'name': speaker_name,
            'persona': chosen_persona,
        },
        'metadata': ann['metadata'],
        'peer_timing': ann.get('peer_timing', PEER_TIMING.copy()),
        'annotations': []
    }
    active_seconds = set()
    assistant_seconds_present = set()
    clip_annotations = []
    history_texts = []
    for segment in ann['annotations']:
        seg_start = segment['start']
        seg_end = segment['end']
        if seg_start >= history_begin and seg_end <=video_begin:
            if segment['role'] == 'user' and segment['speaker'] == 'user' and 'query' in segment:
                cleaned_query = clean_annotation_text(segment['query'])
                if cleaned_query:
                    history_texts.append({'USER': cleaned_query})
            elif segment['role'] == 'assistant' and segment['speaker'] == speaker_name:
                cleaned_text = clean_annotation_text(segment['text'])
                if cleaned_text:
                    history_texts.append({'ASSISTANT': cleaned_text})
            elif segment['role'] == 'user' and segment['speaker'] != 'user' and segment['speaker'] != speaker_name:
                cleaned_text = clean_annotation_text(segment['text'])
                if cleaned_text:
                    history_texts.append({segment['speaker']: cleaned_text})
            else:
                raise ValueError(f'Unexpected segment: {segment}')
        elif seg_start >=video_begin and seg_end <= video_end:
            normalized_segment = segment.copy()
            if 'text' in normalized_segment:
                normalized_segment['text'] = clean_annotation_text(normalized_segment['text'])
            if normalized_segment['role'] == 'assistant' and not normalized_segment.get('text', ''):
                normalized_segment['text'] = DEFAULT_SILENCE_TEXT
            elif normalized_segment['role'] == 'user' and normalized_segment.get('speaker') == 'user' and 'query' in normalized_segment:
                normalized_segment['query'] = clean_annotation_text(normalized_segment['query'])
                if not normalized_segment['query']:
                    continue
            elif normalized_segment['role'] == 'user' and not normalized_segment.get('text', '').strip():
                continue
            role_priority = 1 if normalized_segment['role'] == 'assistant' else 0
            clip_annotations.append((
                normalized_segment['start'],
                normalized_segment['end'],
                role_priority,
                len(clip_annotations),
                normalized_segment,
            ))
            if normalized_segment['role'] == 'assistant' and normalized_segment.get('speaker') == speaker_name:
                assistant_seconds_present.add(normalized_segment['start'])
                if normalized_segment.get('text') != DEFAULT_SILENCE_TEXT:
                    active_seconds.add(normalized_segment['start'])
        elif seg_start >= video_end:
            break

    for second in range(video_begin, video_end):
        if second in assistant_seconds_present:
            continue
        clip_annotations.append((
            second,
            second + 1,
            1,
            len(clip_annotations),
            {
                'role': 'assistant',
                'speaker': speaker_name,
                'start': second,
                'end': second + 1,
                'text': DEFAULT_SILENCE_TEXT,
            },
        ))

    clip_annotations.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    res['annotations'] = [item[-1] for item in clip_annotations]

    if history_texts:
        new_history = ''
        pre_speaker = None
        for ht in history_texts:
            for speaker, text in ht.items():
                if speaker == pre_speaker:
                    new_history += ' ' + text
                else:
                    new_history += '\n' + f'[{speaker}]: ' + text
                    pre_speaker = speaker
        new_history = new_history.strip()
        res['history'] = new_history
    return res, len(active_seconds) / clip_duration


def active_rate_band(active_rate):
    """Index in ``ACTIVE_RATE_BANDS`` of a rate in ``[0, 1]``."""
    return next(
        index
        for index, (low, high) in enumerate(ACTIVE_RATE_BANDS)
        if active_rate == low == high or low < active_rate <= high
    )


def split_clips(input_file, output_file, clip_duration, clip_overlap, min_duration, history_duration):
    clips_by_band = [[] for _ in ACTIVE_RATE_BANDS]
    for source_record in iter_jsonl(input_file):
        ann = clean_ann_record(source_record)
        video_begins = range(
            ann['video_begin'],
            ann['video_end'],
            clip_duration - clip_overlap,
        )
        for video_begin in video_begins:
            video_end = min(video_begin + clip_duration, ann['video_end'])
            if video_end - video_begin < min_duration:
                continue
            history_begin = max(ann['video_begin'], video_begin - history_duration)
            res, active_rate = extract_ann_clip(ann, video_begin, video_end, history_begin)
            clips_by_band[active_rate_band(active_rate)].append(res)
    write_jsonl(output_file, (clip for clips in clips_by_band for clip in clips))
