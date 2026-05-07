#!/usr/bin/env python3
"""
CLI test program for pywhispercpp, modeled after the whisper.cpp full-featured example.
Supports processing of one or more audio files and exporting in multiple formats:
  - Plain text (.txt)
  - WebVTT (.vtt)
  - SubRip (.srt)
  - CSV (.csv)
  - JSON (.json)
  - LRC karaoke (.lrc)
  - Token-level scores (.score.txt)

Usage:
  python whisper_cli.py [options] file1.wav file2.wav ...
# 1. Default: print transcript (with timestamps) to stdout
python cli.py samples/jfk_moon.wav

# 2. Plain-text transcript (.txt)
python cli.py --output-txt samples/jfk_moon.wav
# → generates samples/jfk_moon.txt

# 3. WebVTT captions (.vtt)
python cli.py --output-vtt samples/jfk_moon.wav
# → generates samples/jfk_moon.vtt

# 4. SubRip subtitles (.srt)
python cli.py --output-srt samples/jfk_moon.wav
# → generates samples/jfk_moon.srt

# 5. Timestamp CSV (.csv)
python cli.py --output-csv samples/jfk_moon.wav
# → generates samples/jfk_moon.csv

# 6. JSON dump (.json)
python cli.py --output-json samples/jfk_moon.wav
# → generates samples/jfk_moon.json

# 7. Karaoke LRC (.lrc)
python cli.py --output-lrc samples/jfk_moon.wav
# → generates samples/jfk_moon.lrc

# 8. Segment analysis report (.score.txt)
python cli.py --output-score samples/jfk_moon.wav
# → generates samples/jfk_moon.score.txt

# 9. All outputs at once
python cli.py \
  --output-txt \
  --output-vtt \
  --output-srt \
  --output-csv \
  --output-json \
  --output-lrc \
  --output-score \
  samples/jfk_moon.wav

# 10. Translate to English (if model supports it) and suppress timestamps:
python cli.py --translate --no-timestamps samples/jfk_moon.wav



Dependencies:
  pip install pywhispercpp soundfile numpy
"""
import argparse
import os
import sys
import json
import numpy as np
import soundfile as sf
from pywhispercpp.model import Model
from pywhispercpp.utils import to_timestamp
from pywhispercpp.constants import WHISPER_SAMPLE_RATE


def load_audio(path: str) -> np.ndarray:
    data, sr = sf.read(path, dtype='float32')
    if sr != WHISPER_SAMPLE_RATE:
        raise RuntimeError(f"Unsupported sample rate {sr}, expected {WHISPER_SAMPLE_RATE}")
    # mono
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


def output_txt(segs, out_path):
    with open(out_path, 'w', encoding='utf-8') as f:
        for s in segs:
            f.write(s.text + "\n")


def output_vtt(segs, out_path):
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("WEBVTT\n\n")
        for s in segs:
            f.write(f"{to_timestamp(s.t0)} --> {to_timestamp(s.t1)}\n")
            f.write(s.text + "\n\n")


def output_srt(segs, out_path):
    with open(out_path, 'w', encoding='utf-8') as f:
        for i, s in enumerate(segs, start=1):
            f.write(f"{i}\n")
            f.write(f"{to_timestamp(s.t0)} --> {to_timestamp(s.t1)}\n")
            f.write(s.text + "\n\n")


def output_csv(segs, out_path):
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("start,end,text\n")
        for s in segs:
            f.write(f"{s.t0},{s.t1}," + json.dumps(s.text) + "\n")


def output_json(segs, out_path):
    obj = [{
        't0': s.t0,
        't1': s.t1,
        'text': s.text
    } for s in segs]
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


def output_lrc(segs, out_path):
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("[by:pywhispercpp]\n")
        for s in segs:
            msec = s.t0 * 10
            mm = msec // 60000
            msec -= mm * 60000
            ss = msec // 1000
            cs = (msec % 1000) // 10
            f.write(f"[{mm:02d}:{ss:02d}.{cs:02d}]{s.text}\n")


def output_score(segs, out_path):
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("# Token-level scores not available in current pywhispercpp version\n")
        f.write("# Segment-level information available:\n")
        for i, s in enumerate(segs):
            f.write(f"# Segment {i+1}: [{s.t0}ms - {s.t1}ms] {s.text}\n")


def main():
    p = argparse.ArgumentParser(description='PyWhisperCpp CLI Test (Performance Optimized)')
    p.add_argument('-t', '--threads',    type=int,   default=4,  help='number of compute threads (default: 4)')
    p.add_argument('-l', '--language',   type=str,   default='en',help='language code or "auto" (default: en)')
    p.add_argument('-tr','--translate',  action='store_true',    help='translate to English')
    p.add_argument('--no-fallback',      action='store_true',    help='disable temperature fallback')
    p.add_argument('--no-timestamps',    action='store_true',    help='suppress timestamps in output')
    p.add_argument('--diarize',          action='store_true',    help='enable stereo diarization (requires stereo input)')
    p.add_argument('--model',            type=str,   default='tiny.en',help='model name or path (default: tiny.en)')
    p.add_argument('--output-txt',       action='store_true',    help='save .txt transcript')
    p.add_argument('--output-vtt',       action='store_true',    help='save .vtt captions')
    p.add_argument('--output-srt',       action='store_true',    help='save .srt subtitles')
    p.add_argument('--output-csv',       action='store_true',    help='save .csv with timestamps')
    p.add_argument('--output-json',      action='store_true',    help='save .json dump')
    p.add_argument('--output-lrc',       action='store_true',    help='save .lrc karaoke')
    p.add_argument('--output-score',     action='store_true',    help='save segment analysis report')
    p.add_argument('--output-dir',       type=str,   default=None, help='directory to save output files (default: input file directory)')
    p.add_argument('files',              nargs='+',              help='audio files (wav, flac, mp3, ogg)')
    args = p.parse_args()

    # initialize model once
    try:
        # Separate model initialization parameters from transcription parameters
        model_init_params = {
            'n_threads': args.threads
        }
        
        # Remove None values
        model_init_params = {k: v for k, v in model_init_params.items() if v is not None}
        
        model = Model(args.model, **model_init_params)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}", file=sys.stderr)
        sys.exit(1)

    total_files = len(args.files)
    for idx, path in enumerate(args.files, 1):
        print(f"[{idx}/{total_files}] 🔊 Processing '{path}'...")
        try:
            audio = load_audio(path)
        except Exception as e:
            print(f"  [ERROR] Failed to load audio: {e}", file=sys.stderr)
            continue
        try:
            # Prepare transcription parameters
            transcribe_params = {}
            if args.language and args.language != 'auto':
                transcribe_params['language'] = args.language
            if args.translate:
                transcribe_params['translate'] = True
            if args.no_fallback:
                transcribe_params['temperature'] = 0.0
            
            segs = model.transcribe(audio, **transcribe_params)
        except Exception as e:
            print(f"  [ERROR] Transcription failed: {e}", file=sys.stderr)
            continue
        base = os.path.splitext(os.path.basename(path))[0]
        out_dir = args.output_dir or os.path.dirname(path) or '.'
        os.makedirs(out_dir, exist_ok=True)
        def out_path(ext):
            return os.path.join(out_dir, base + ext)

        # dispatch outputs (buffered I/O)
        if args.output_txt:
            output_txt(segs, out_path('.txt')); print(f"  -> {out_path('.txt')}")
        if args.output_vtt:
            output_vtt(segs, out_path('.vtt')); print(f"  -> {out_path('.vtt')}")
        if args.output_srt:
            output_srt(segs, out_path('.srt')); print(f"  -> {out_path('.srt')}")
        if args.output_csv:
            output_csv(segs, out_path('.csv')); print(f"  -> {out_path('.csv')}")
        if args.output_json:
            output_json(segs, out_path('.json')); print(f"  -> {out_path('.json')}")
        if args.output_lrc:
            output_lrc(segs, out_path('.lrc')); print(f"  -> {out_path('.lrc')}")
        if args.output_score:
            output_score(segs, out_path('.score.txt')); print(f"  -> {out_path('.score.txt')}")

        # default: print to stdout
        if not any([args.output_txt, args.output_vtt, args.output_srt,
                    args.output_csv, args.output_json,
                    args.output_lrc, args.output_score]):
            for s in segs:
                if args.no_timestamps:
                    print(s.text)
                else:
                    print(f"[{to_timestamp(s.t0)} --> {to_timestamp(s.t1)}] {s.text}")

if __name__ == '__main__':
    main()
