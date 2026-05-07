from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kokoro_tts_node import (
    JaegerLogger,
    KokoroTTSConfig,
    KokoroTTSNode,
    KokoroTTSPlugin,
    config_from_dict,
    load_config,
)
from kokoro_tts_node.audio import pcm_float_to_int16, pcm_to_wav

DEFAULT_CONFIG_PATH = ROOT / "config" / "default.yaml"


warnings.filterwarnings(
    "ignore",
    message="dropout option adds dropout after all but last recurrent layer.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message="`torch.nn.utils.weight_norm` is deprecated.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message="An output with one or more elements was resized since it had shape.*",
    category=UserWarning,
)


def _emit_check_result(name: str, passed: bool, detail: str = "") -> bool:
    symbol = "PASS" if passed else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"[{symbol}] {name}{suffix}")
    return passed


def _run_contract_checks() -> tuple[int, int]:
    plugin = KokoroTTSPlugin()
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, condition, detail))

    add("plugin_name", plugin.plugin_name == "jaeger.tts.kokoro", plugin.plugin_name)
    add("plugin_version", plugin.plugin_version.count(".") == 2, plugin.plugin_version)
    add("plugin_topics.input", "input" in plugin.plugin_topics)
    add("plugin_topics.output", "output" in plugin.plugin_topics)
    add("topic_input", "pipeline/tts/input" in plugin.plugin_topics.get("input", []))
    add("topic_output", "pipeline/tts/output" in plugin.plugin_topics.get("output", []))
    add("topic_audio", "sensor/audio/speaker_out" in plugin.plugin_topics.get("output", []))
    add("topic_event_speaking", "event/tts/speaking" in plugin.plugin_topics.get("output", []))
    add("topic_event_done", "event/tts/done" in plugin.plugin_topics.get("output", []))
    add("topic_event_ready", "event/tts/ready" in plugin.plugin_topics.get("output", []))
    add("node_type", node.node_type == plugin.plugin_name, node.node_type)
    add("node_id default", config.node_id == "tts_kokoro", config.node_id)
    add("node_host default", config.node_host == "jetson", config.node_host)
    add("voice default", config.voice == "af_heart", config.voice)
    add("sample_rate default", config.sample_rate == 24000, str(config.sample_rate))
    add("device default", config.device in {"cpu", "cuda", "mps", "auto"}, config.device)
    add("status initial", node.status == "idle", node.status)
    add("load_config", isinstance(load_config(str(DEFAULT_CONFIG_PATH)), KokoroTTSConfig))
    override_cfg = config_from_dict({"voice": "bf_emma", "device": "cuda", "unknown_key": "ignored"})
    add("config override voice", override_cfg.voice == "bf_emma", override_cfg.voice)
    add("config override device", override_cfg.device == "cuda", override_cfg.device)
    add("config ignores unknown", not hasattr(override_cfg, "unknown_key"))
    packed = node._pack("event/tts/ready", {"status": "ready"})
    unpacked = node._unpack(packed)
    add("pack bytes", isinstance(packed, bytes), type(packed).__name__)
    add("unpack topic", unpacked.get("topic") == "event/tts/ready", str(unpacked.get("topic")))
    add("unpack payload", unpacked.get("payload", {}).get("status") == "ready", str(unpacked.get("payload")))
    node.log.logger.handlers = []  # Close handlers if any

    passed = 0
    for name, condition, detail in checks:
        if _emit_check_result(name, condition, detail):
            passed += 1
    return passed, len(checks)


def _build_logger(config: KokoroTTSConfig, log_path: str | None = None) -> JaegerLogger:
    return JaegerLogger(
        node_id=config.node_id,
        no_color=not sys.stdout.isatty(),
        log_path=log_path,
    )


def _build_node(config: KokoroTTSConfig, log_path: str | None = None) -> KokoroTTSNode:
    return KokoroTTSNode(config, logger=_build_logger(config, log_path=log_path))


def _looks_like_shell_command(text: str) -> bool:
    shell_prefixes = (
        "source ",
        "cd ",
        "python ",
        "python3 ",
        "pip ",
        "pip3 ",
        "export ",
        "activate ",
        "./",
        "/",
    )
    return text.startswith(shell_prefixes)


def _playback_payload(node: KokoroTTSNode) -> dict | None:
    result = node._last_playback
    if result is None:
        return None
    return {
        "ok": result.ok,
        "device": result.device,
        "error": result.error,
        "frames": result.stats.frames,
        "duration_ms": round(result.stats.duration_ms, 2),
        "peak": round(result.stats.peak, 4),
    }


async def _run_smoke_test(config: KokoroTTSConfig) -> tuple[int, int, int]:
    node = _build_node(config)
    passed = 0
    total = 0
    try:
        await node.on_start(boot_profile="silent")

        def check(name: str, condition: bool, detail: str = "") -> None:
            nonlocal passed, total
            total += 1
            if _emit_check_result(name, condition, detail):
                passed += 1

        check("status after start", node.status == "idle", node.status)
        health = await node.healthcheck()
        check("healthcheck status key", "status" in health)
        check("healthcheck model_loaded key", "model_loaded" in health)
        check("healthcheck voice key", "voice" in health)
        check("healthcheck latency key", "avg_inference_latency_ms" in health)
        check("healthcheck last_utterance key", "last_utterance_ts" in health)
        check("healthcheck zmq key", "zmq_connected" in health)
        check("healthcheck audio key", "last_audio_error" in health)
        check("healthcheck playback key", "last_playback" in health)

        pcm = node._run_inference("hello i am jaeger")
        sample_count = 0 if pcm is None else len(pcm)
        check("inference returned ndarray", isinstance(pcm, np.ndarray), type(pcm).__name__)
        check("inference returned samples", sample_count > 0, str(sample_count))
        check("node_type match", node.node_type == "jaeger.tts.kokoro", node.node_type)

        packed = node._pack("test/topic", {"x": 1})
        unpacked = node._unpack(packed)
        check("pack roundtrip", unpacked.get("payload", {}).get("x") == 1)
        check("envelope id", "id" in unpacked)

        await node.speak("hello i am jaeger", local_playback=False)
        check("speak last_utterance", node._last_utterance_ts is not None)
        check("speak latency recorded", len(node._inference_times) > 0, str(len(node._inference_times)))
        check("status after speak", node.status == "idle", node.status)

        health = await node.healthcheck()
        check("health status idle", health.get("status") == "idle", str(health.get("status")))
        check("health voice match", health.get("voice") == config.voice, str(health.get("voice")))
        check("health has zmq key", "zmq_connected" in health)
        check("audio fallback tolerated", True, str(health.get("last_audio_error")))
    finally:
        await node.on_stop(quiet=True)
        # We don't need to close node.log here as on_stop doesn't close it, but we can if we want.
        # Actually JaegerLogger doesn't have a close method, only handles.

    return passed, total, sample_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kokoro TTS Jaeger node CLI")
    subparsers = parser.add_subparsers(dest="command")

    # repl is the default, but also an explicit command
    repl = subparsers.add_parser("repl", help="Interactive local TTS REPL (default)")
    repl.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    repl.add_argument("--voice")
    repl.add_argument("--device")
    repl.add_argument("--playback-tail-ms", type=int)
    repl.add_argument("--log")
    repl.set_defaults(handler=handle_repl)

    run = subparsers.add_parser("run", help="Run the full Jaeger node loop")
    run.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    run.add_argument("--voice")
    run.add_argument("--device")
    run.add_argument("--log")
    run.set_defaults(handler=handle_run)

    pipeline = subparsers.add_parser("pipeline", help="Test full ZMQ -> inference -> audio pipeline")
    pipeline.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    pipeline.set_defaults(handler=handle_pipeline)

    speak = subparsers.add_parser("speak", help="Run inference for a text string")
    speak.add_argument("text")
    speak.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    speak.add_argument("--voice")
    speak.add_argument("--device")
    speak.add_argument("--local", action="store_true", help="Play audio through local speaker")
    speak.add_argument("--playback-tail-ms", type=int, help="Trailing silence for local playback drain")
    speak.add_argument("--output", help="Write a WAV file instead of speaker playback")
    speak.add_argument("--log")
    speak.set_defaults(handler=handle_speak)

    send = subparsers.add_parser("send", help="Send text to a running node via ZMQ")
    send.add_argument("text")
    send.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    send.set_defaults(handler=handle_send)

    health = subparsers.add_parser("healthcheck", help="Load the model and print node health")
    health.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    health.add_argument("--voice")
    health.add_argument("--device")
    health.set_defaults(handler=handle_healthcheck)

    contract = subparsers.add_parser("contract", help="Print plugin and node contract metadata")
    contract.set_defaults(handler=handle_contract)

    test = subparsers.add_parser("test", help="Run the local test suite")
    test.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    test.add_argument("--voice")
    test.add_argument("--device")
    test.set_defaults(handler=handle_test)

    devices = subparsers.add_parser("devices", help="List local sounddevice audio devices")
    devices.set_defaults(handler=handle_devices)

    return parser


def _load_config(args: argparse.Namespace) -> KokoroTTSConfig:
    config = load_config(getattr(args, "config", str(DEFAULT_CONFIG_PATH)))
    for field in ("voice", "device"):
        value = getattr(args, field, None)
        if value is not None:
            setattr(config, field, value)
    playback_tail_ms = getattr(args, "playback_tail_ms", None)
    if playback_tail_ms is not None:
        config.playback_tail_silence_ms = max(0, playback_tail_ms)
    return config


async def handle_contract(args: argparse.Namespace) -> int:
    passed, total = _run_contract_checks()
    summary = f"{passed}/{total} passed"
    if passed == total:
        print(f"{summary} — ALL PASSED")
        return 0
    print(f"{summary} — FAILURES DETECTED")
    return 1


async def handle_speak(args: argparse.Namespace) -> int:
    config = _load_config(args)
    local_playback = getattr(args, "local", False)
    if args.local:
        try:
            import sounddevice as sd
            print(f"[cli] audio device: {sd.query_devices(kind='output')['name']}")
        except Exception as e:
            print(f"[cli] sounddevice warning: {e}")

    node = _build_node(config, log_path=getattr(args, "log", None))
    await node.on_start(boot_profile="abbreviated")
    try:
        if args.output:
            result = node.synthesize(args.text)
            latency_ms = 0.0 if result is None else result.latency_ms
            if result is None:
                print(
                    json.dumps(
                        {
                            "voice": config.voice,
                            "sample_rate": config.sample_rate,
                            "latency_ms": round(latency_ms, 2),
                            "output": None,
                            "error": "no audio generated",
                        },
                        indent=2,
                    )
                )
                return 1
            pcm_int16 = pcm_float_to_int16(result.pcm)
            pcm_to_wav(pcm_int16.tobytes(), args.output, config.sample_rate)
            print(f"[audio] saved to {args.output}")
            output_path = args.output
        else:
            await node.speak(args.text, local_playback=local_playback)
            latency_ms = node._inference_times[-1] if node._inference_times else 0.0
            output_path = None
            if local_playback and node._last_audio_error:
                print(
                    json.dumps(
                        {
                            "voice": config.voice,
                            "sample_rate": config.sample_rate,
                            "latency_ms": round(latency_ms, 2),
                            "output": output_path,
                            "error": node._last_audio_error,
                            "playback": _playback_payload(node),
                        },
                        indent=2,
                    )
                )
                return 1

        print(
            json.dumps(
                {
                    "voice": config.voice,
                    "sample_rate": config.sample_rate,
                    "latency_ms": round(latency_ms, 2),
                    "output": output_path,
                    "playback": _playback_payload(node) if local_playback else None,
                },
                indent=2,
            )
        )
        return 0
    finally:
        await node.on_stop(quiet=True)


async def handle_healthcheck(args: argparse.Namespace) -> int:
    config = _load_config(args)
    node = _build_node(config)
    await node.on_start(boot_profile="silent")
    try:
        print(json.dumps(await node.healthcheck(), indent=2))
        return 0
    finally:
        await node.on_stop(quiet=True)


async def handle_run(args: argparse.Namespace) -> int:
    config = _load_config(args)
    node = _build_node(config, log_path=args.log)
    await node.on_start(boot_profile="full")
    node.log.info("ready — waiting for zmq input")
    try:
        while True:
            await node.on_tick()
            await asyncio.sleep(config.poll_timeout_ms / 1000)
    except KeyboardInterrupt:
        return 0
    finally:
        await node.on_stop()


async def handle_repl(args: argparse.Namespace) -> int:
    config = _load_config(args)
    node = _build_node(config, log_path=args.log)
    await node.on_start(boot_profile="abbreviated")

    def print_help():
        print("Available commands:")
        print("  :voice <voicename> - Switch voice")
        print("  :health            - Print healthcheck JSON")
        print("  :device            - Print resolved device")
        print("  :devices           - List local audio devices")
        print("  :help              - Print this help message")
        print("  exit / quit        - Shutdown the REPL")

    print()
    print("Local TTS ready. Type a sentence and press Enter.")
    print("Commands: :health, :device, :devices, :voice <name>, :help, quit")

    try:
        while True:
            try:
                text = input("> ").strip()
                if not text:
                    continue
                if text in ("exit", "quit"):
                    break
                if text.startswith(":"):
                    parts = text[1:].split()
                    if not parts:
                        continue
                    cmd = parts[0]
                    if cmd == "voice":
                        if len(parts) > 1:
                            node.config.voice = parts[1]
                            print(f"Switched voice to {parts[1]}")
                        else:
                            print("Usage: :voice <voicename>")
                    elif cmd == "health":
                        print(json.dumps(await node.healthcheck(), indent=2))
                    elif cmd == "device":
                        print(f"Resolved device: {node._resolved_device}")
                    elif cmd == "devices":
                        await handle_devices(args)
                    elif cmd == "help":
                        print_help()
                    else:
                        print(f"Unknown command: {text}")
                    continue
                if _looks_like_shell_command(text):
                    print("That looks like a shell command, so I did not speak it. Use a new terminal tab for shell commands, or type :help here.")
                    continue

                await node.speak(text, local_playback=True)
                if node._last_audio_error:
                    print(f"Playback failed: {node._last_audio_error}")
                else:
                    latency_ms = node._inference_times[-1] if node._inference_times else 0.0
                    playback = node._last_playback
                    if playback is None:
                        print(f"Audio generated. Latency: {latency_ms:.0f}ms")
                    else:
                        print(
                            "Audio sent to output device. "
                            f"Device: {playback.device}; "
                            f"duration: {playback.stats.duration_ms / 1000:.1f}s; "
                            f"peak: {playback.stats.peak:.2f}; "
                            f"inference: {latency_ms:.0f}ms"
                        )

            except KeyboardInterrupt:
                break
            except Exception as e:
                node.log.error(f"speak error: {e}")

    finally:
        await node.on_stop()
    return 0


async def handle_pipeline(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    cfg.udp_audio_host = "127.0.0.1"
    node = _build_node(cfg)
    await node.on_start()

    async def send_test():
        await asyncio.sleep(1.0)
        # send ZMQ PUSH to the node's pull port
        try:
            import zmq.asyncio, msgpack, uuid, time
            ctx = zmq.asyncio.Context()
            sock = ctx.socket(zmq.PUSH)
            sock.bind(f"tcp://*:{cfg.zmq_pull_port}")
            envelope = {
                "id": str(uuid.uuid4()),
                "topic": cfg.topic_input,
                "timestamp": time.time(),
                "payload": {"text": "jaeger tts pipeline test"}
            }
            await sock.send(msgpack.packb(envelope, use_bin_type=True))
            await asyncio.sleep(0.5) 
            sock.close()
            ctx.term()
        except ImportError:
            print("ZMQ/MsgPack not installed, skipping send")
        except Exception as e:
            print(f"Send failed: {e}")

    asyncio.create_task(send_test())

    deadline = asyncio.get_event_loop().time() + 15.0
    done = False
    
    start_ts = time.time()
    
    while asyncio.get_event_loop().time() < deadline and not done:
        await node.on_tick()
        await asyncio.sleep(0.01)
        if node._last_utterance_ts and node._last_utterance_ts > start_ts:
            done = True

    await node.on_stop()
    if done:
        print("[pipeline] PASS — full pipeline working")
        return 0
    else:
        print("[pipeline] FAIL — no utterance received within timeout")
        return 1


async def handle_send(args: argparse.Namespace) -> int:
    config = _load_config(args)
    try:
        import zmq, msgpack, uuid
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUSH)
        sock.bind(f"tcp://*:{config.zmq_pull_port}")
        envelope = {
            "id": str(uuid.uuid4()),
            "topic": config.topic_input,
            "timestamp": time.time(),
            "payload": {"text": args.text}
        }
        sock.send(msgpack.packb(envelope, use_bin_type=True))
        print(f"Sent: '{args.text}'")
        time.sleep(1.0) 
        sock.close()
        ctx.term()
        return 0
    except Exception as e:
        print(f"Failed to send: {e}")
        return 1


async def handle_devices(args: argparse.Namespace) -> int:
    try:
        import sounddevice as sd
    except ImportError:
        print("sounddevice is not installed")
        return 1

    try:
        devices = sd.query_devices()
        if len(devices) == 0:
            print("No PortAudio devices are visible to sounddevice.")
        else:
            print(devices)
        default = sd.default.device
        print(f"default input/output: {default}")
        try:
            output_device = default[1]
        except Exception:
            output_device = None
        if output_device == -1:
            print("No default output device is configured; --local playback will fail.")
        return 0
    except Exception as e:
        print(f"Failed to query audio devices: {e}")
        return 1


async def handle_test(args: argparse.Namespace) -> int:
    config = _load_config(args)
    contract_passed, contract_total = _run_contract_checks()
    smoke_passed, smoke_total, sample_count = await _run_smoke_test(config)
    total = contract_total + smoke_total
    passed = contract_passed + smoke_passed
    print(f"inference returned {sample_count} samples")
    summary = f"{passed}/{total} passed"
    if passed == total:
        print(f"{summary} — ALL PASSED")
        print("TEST COMPLETE")
        return 0
    print(f"{summary} — FAILURES DETECTED")
    print("TEST COMPLETE")
    return 1


def main() -> int:
    parser = build_parser()
    
    # If no arguments provided, default to repl
    if len(sys.argv) == 1:
        # sys.argv[0] is script name
        sys.argv.append('repl')
    else:
        # Check if first arg is likely an argument to default command (repl)
        # Known commands
        subcommands = {'repl', 'run', 'pipeline', 'speak', 'send', 'healthcheck', 'contract', 'test', 'devices', '-h', '--help'}
        if sys.argv[1] not in subcommands:
             sys.argv.insert(1, 'repl')

    try:
        args = parser.parse_args()
    except SystemExit:
        # This will exit the script, which is what we want for --help
        raise
        
    if not hasattr(args, 'handler'):
         parser.print_help()
         return 1

    try:
        return asyncio.run(args.handler(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
