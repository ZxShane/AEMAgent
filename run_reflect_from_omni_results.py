#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import requests

from agent_base.llm import SemanticGraphAgent


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(CURRENT_DIR, "output", "dino_event_omni_results.jsonl")
DEFAULT_OUTPUT_DIR = os.path.join(CURRENT_DIR, "output", "reflect_from_omni")
DEFAULT_API_URL = os.environ.get("AEM_LLM_API_URL", "http://127.0.0.1:8004/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("AEM_LLM_MODEL", "vlm-model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run clip-level reflection and day-level daily_deep_reflection from "
            "precomputed dino_event_omni_results.jsonl."
        )
    )
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to dino_event_omni_results.jsonl")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for graphs, logs, and resume state")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="OpenAI-compatible chat completions endpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name for local vLLM/OpenAI-compatible endpoint")
    parser.add_argument("--ego", action="append", help="Only process this ego_name. Can be passed multiple times")
    parser.add_argument("--day", action="append", help="Only process this day, e.g. DAY1. Can be passed multiple times")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of events to process, 0 means all")
    parser.add_argument("--resume", action="store_true", help="Skip events/days already recorded in progress file")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing graph and progress state")
    parser.add_argument("--daily-reflection", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-every", type=int, default=50, help="Save graph and progress every N processed events")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout seconds for each LLM call")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Parallel workers for the clip-level surprise-detection calls. "
            "Graph updates and daily reflection are still applied serially in event order."
        ),
    )
    return parser.parse_args()


class ReflectSemanticGraphAgent(SemanticGraphAgent):
    def __init__(self, *args: Any, model_name: Optional[str] = None, timeout: int = 180, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.model_name = model_name
        self.timeout = timeout

    def _call_llm_api(self, prompt_text: str) -> str:
        messages = [{"role": "user", "content": prompt_text}]
        data: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": self.api_params["max_tokens"],
            "temperature": self.api_params["temperature"],
        }
        if self.model_name:
            data["model"] = self.model_name
        try:
            response = requests.post(
                self.api_url,
                headers=self.api_headers,
                json=data,
                timeout=self.timeout,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if "</think>" in content:
                content = content.split("</think>", 1)[1]
            return content.strip()
        except Exception as exc:
            print(f"❌ API Request Failed: {exc}")
            return ""


def iter_jsonl(path: str) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"⚠️ Skip invalid JSON on line {line_no}: {exc}")


def natural_day_key(day: str) -> Tuple[int, str]:
    match = re.search(r"(\d+)", day or "")
    return (int(match.group(1)) if match else 10**9, day or "")


def time_key(value: Any) -> Tuple[int, str]:
    text = str(value or "")
    digits = re.sub(r"\D", "", text)
    return (int(digits) if digits else 0, text)


def event_key(event: Dict[str, Any]) -> str:
    return "|".join(
        [
            str(event.get("ego_name", "Unknown")),
            str(event.get("day", "Unknown")),
            str(event.get("event_id", "")),
            str(event.get("start_time_absolute", "")),
            str(event.get("end_time_absolute", "")),
        ]
    )


def day_key(ego_name: str, day: str) -> str:
    return f"{ego_name}|{day}"


def payload_to_text(payload: Any) -> str:
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        preferred = []
        for key in ("overall caption", "overall_caption", "visual", "audio"):
            value = payload.get(key)
            if value:
                preferred.append(f"{key}: {value}")
        if preferred:
            return "\n".join(preferred)
    return json.dumps(payload, ensure_ascii=False)


def prediction_to_text(event: Dict[str, Any]) -> str:
    prediction = event.get("predict")
    if prediction in (None, ""):
        prediction = event.get("prediction")
    if isinstance(prediction, dict):
        prediction = (
            prediction.get("predicted_event")
            or prediction.get("future_prediction")
            or prediction.get("prediction")
            or prediction
        )
    return payload_to_text(prediction)


def prepare_event_payload(event: Dict[str, Any], ego_name: str) -> Dict[str, Any]:
    timestamp = event.get("event_time_label") or f"{event.get('start_time_absolute')} to {event.get('end_time_absolute')}"
    fact_text = payload_to_text(event.get("caption"))
    prediction_text = prediction_to_text(event)
    transcript_context = event.get("transcript_context") or ""
    detected_persons_info = [
        {
            "name": ego_name,
            "image_rgb": None,
            "relations": transcript_context,
            "crop_b64": None,
            "image_path": event.get("event_video_path", ""),
        }
    ]
    return {
        "timestamp": timestamp,
        "fact_text": fact_text,
        "prediction_text": prediction_text,
        "detected_persons_info": detected_persons_info,
    }


def detect_surprise_worker(
    api_url: str,
    model: str,
    timeout: int,
    ego_name: str,
    current_fact_text: str,
    last_prediction: str,
) -> Optional[Dict[str, Any]]:
    agent = ReflectSemanticGraphAgent(api=api_url, model_name=model, timeout=timeout, ego_name=ego_name)
    return agent._detect_surprise(current_fact_text, last_prediction)


def load_progress(path: str, fresh: bool) -> Dict[str, Any]:
    if fresh or not os.path.exists(path):
        return {"processed_events": [], "reflected_days": []}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("processed_events", [])
    data.setdefault("reflected_days", [])
    return data


def save_progress(path: str, processed_events: set, reflected_days: set) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "processed_events": sorted(processed_events),
                "reflected_days": sorted(reflected_days),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    os.replace(tmp_path, path)


def load_events(path: str, egos: Optional[List[str]], days: Optional[List[str]]) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    ego_filter = set(egos or [])
    day_filter = set(days or [])
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for line_no, event in iter_jsonl(path):
        ego_name = str(event.get("ego_name") or "Unknown")
        day = str(event.get("day") or "Unknown")
        if ego_filter and ego_name not in ego_filter:
            continue
        if day_filter and day not in day_filter:
            continue
        event["_source_line"] = line_no
        grouped[ego_name][day].append(event)

    for day_map in grouped.values():
        for items in day_map.values():
            items.sort(key=lambda item: (time_key(item.get("start_time_absolute")), time_key(item.get("end_time_absolute")), item.get("event_id", 0)))
    return grouped


def run() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    progress_path = os.path.join(args.output_dir, "progress.json")
    progress = load_progress(progress_path, fresh=args.fresh)
    processed_events = set(progress["processed_events"]) if args.resume and not args.fresh else set()
    reflected_days = set(progress["reflected_days"]) if args.resume and not args.fresh else set()

    grouped = load_events(args.input, args.ego, args.day)
    total_events = sum(len(items) for day_map in grouped.values() for items in day_map.values())
    print(f"Loaded {total_events} events from {args.input}")
    if args.limit:
        print(f"Limit enabled: process at most {args.limit} new events")

    total_processed = 0
    total_skipped = 0

    for ego_name in sorted(grouped):
        graph_path = os.path.join(args.output_dir, f"semantic_{ego_name}.pkl")
        agent = ReflectSemanticGraphAgent(
            api=args.api_url,
            model_name=args.model,
            timeout=args.timeout,
            ego_name=ego_name,
            save_path=graph_path,
        )
        if not args.fresh:
            agent.load_graph()

        for day in sorted(grouped[ego_name], key=natural_day_key):
            print("\n" + "=" * 80)
            print(f"Reflecting ego={ego_name} day={day} events={len(grouped[ego_name][day])}")
            print("=" * 80)

            new_events_in_day = 0
            if args.workers <= 1:
                for event in grouped[ego_name][day]:
                    key = event_key(event)
                    if key in processed_events:
                        total_skipped += 1
                        continue
                    if args.limit and total_processed >= args.limit:
                        save_progress(progress_path, processed_events, reflected_days)
                        agent.save_graph()
                        print(f"Reached limit={args.limit}. Progress saved to {progress_path}")
                        return

                    payload = prepare_event_payload(event, ego_name)
                    timestamp = payload["timestamp"]
                    fact_text = payload["fact_text"]
                    prediction_text = payload["prediction_text"]
                    detected_persons_info = payload["detected_persons_info"]

                    if not fact_text:
                        print(f"⚠️ Skip event with empty caption: {key}")
                        processed_events.add(key)
                        continue

                    print(f"[Event] {key} line={event.get('_source_line')} timestamp={timestamp}")
                    agent.process_surprise_event(
                        current_fact_text=fact_text,
                        current_prediction_text=prediction_text,
                        detected_persons_info=detected_persons_info,
                        timestamp=timestamp,
                        current_day=day,
                    )
                    processed_events.add(key)
                    total_processed += 1
                    new_events_in_day += 1

                    if args.save_every > 0 and total_processed % args.save_every == 0:
                        agent.save_graph()
                        save_progress(progress_path, processed_events, reflected_days)
                        print(f"[Progress] processed_new={total_processed} skipped={total_skipped}")
            else:
                pending: List[Tuple[Dict[str, Any], str, Dict[str, Any], Optional[concurrent.futures.Future]]] = []
                last_fact_for_detect = agent.last_fact
                last_prediction_for_detect = agent.last_prediction
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
                    for event in grouped[ego_name][day]:
                        key = event_key(event)
                        if key in processed_events:
                            total_skipped += 1
                            continue
                        if args.limit and total_processed + len(pending) >= args.limit:
                            break

                        payload = prepare_event_payload(event, ego_name)
                        fact_text = payload["fact_text"]
                        if not fact_text:
                            pending.append((event, key, payload, None))
                            continue

                        future = None
                        if last_prediction_for_detect is not None and last_fact_for_detect is not None:
                            future = executor.submit(
                                detect_surprise_worker,
                                args.api_url,
                                args.model,
                                args.timeout,
                                ego_name,
                                fact_text,
                                last_prediction_for_detect,
                            )
                        pending.append((event, key, payload, future))
                        last_fact_for_detect = fact_text
                        last_prediction_for_detect = payload["prediction_text"]

                    for event, key, payload, future in pending:
                        if args.limit and total_processed >= args.limit:
                            save_progress(progress_path, processed_events, reflected_days)
                            agent.save_graph()
                            print(f"Reached limit={args.limit}. Progress saved to {progress_path}")
                            return

                        timestamp = payload["timestamp"]
                        fact_text = payload["fact_text"]
                        prediction_text = payload["prediction_text"]
                        detected_persons_info = payload["detected_persons_info"]

                        if not fact_text:
                            print(f"⚠️ Skip event with empty caption: {key}")
                            processed_events.add(key)
                            continue

                        global_timestamp = f"{day} - {timestamp}"
                        print(f"[Event] {key} line={event.get('_source_line')} timestamp={timestamp}")
                        print(f"\n[{global_timestamp}] --- Processing Event ---")
                        initial_node_count = agent.graph.number_of_nodes()

                        active_person_ids = []
                        for person_info in detected_persons_info:
                            pid = agent._resolve_person_entity(
                                person_image_rgb=person_info.get("image_rgb"),
                                known_name=person_info.get("name"),
                                relations=person_info.get("relations"),
                            )
                            if pid:
                                active_person_ids.append(pid)

                        if agent.ego_node_name not in active_person_ids:
                            active_person_ids.append(agent.ego_node_name)
                            if not agent.graph.has_node(agent.ego_node_name):
                                agent.graph.add_node(agent.ego_node_name, type="person")

                        if future is None:
                            print("ℹ️ Initial stage, no historical expectation available. Saving as seed memory.")
                        else:
                            print(f"[Action] Applying precomputed surprise detection for {global_timestamp}...")
                            try:
                                surprise_result = future.result()
                            except Exception as exc:
                                print(f"❌ Surprise detection worker failed: {exc}")
                                surprise_result = None

                            if surprise_result and surprise_result.get("is_surprise") is True:
                                mismatch_reason = surprise_result.get("mismatch_reason") or surprise_result.get("reason") or ""
                                print(f"⚠️ [Surprise Triggered] Reality deviated from expectation! Reason: {mismatch_reason}")
                                extracted_entities = surprise_result.get("extracted_entities", [])
                                query_entities = [ids for ids in active_person_ids]
                                for ex_en in extracted_entities:
                                    if ex_en != agent.ego_name and ex_en not in active_person_ids:
                                        query_entities.append(ex_en)
                                query_entities = set(query_entities)

                                print(f"[Action] Retrieving graph for relevant semantic memories (Keywords: {list(query_entities)})...")
                                knowledge_context = agent._get_entity_knowledge_context(list(query_entities))
                                explain_result = agent._check_existing_knowledge(fact_text, agent.last_prediction, knowledge_context)

                                if explain_result and explain_result.get("can_explain") is True:
                                    print("💡 [Cognitive Closure] Existing global graph already explains this. No update needed.")
                                else:
                                    print("[Action] Existing knowledge cannot explain. Performing high-level semantic reflection...")
                                    high_level_semantics = agent._generate_high_level_semantics(
                                        agent.last_fact,
                                        agent.last_prediction,
                                        fact_text,
                                        active_person_ids,
                                        knowledge_context,
                                    )
                                    high_level_semantics = agent._ground_semantics(
                                        high_level_semantics, fact_text
                                    )
                                    if high_level_semantics:
                                        agent._update_graph_with_semantics(high_level_semantics, global_timestamp)
                            else:
                                print("✅ [Expected] Reality aligns with expectation. Skipping global semantic update.")

                        agent.last_fact = fact_text
                        agent.last_prediction = prediction_text
                        agent.last_timestamp = global_timestamp

                        if agent.graph.number_of_nodes() > initial_node_count:
                            print("   -> 👤 New entity discovered. Global graph nodes updated, triggering archive.")
                            agent.save_graph()

                        processed_events.add(key)
                        total_processed += 1
                        new_events_in_day += 1

                        if args.save_every > 0 and total_processed % args.save_every == 0:
                            agent.save_graph()
                            save_progress(progress_path, processed_events, reflected_days)
                            print(f"[Progress] processed_new={total_processed} skipped={total_skipped}")

            dk = day_key(ego_name, day)
            if args.daily_reflection and dk not in reflected_days:
                if new_events_in_day > 0 or not args.resume:
                    agent.daily_deep_reflection(current_day=day)
                reflected_days.add(dk)
                agent.save_graph()
                save_progress(progress_path, processed_events, reflected_days)

        agent.save_graph()

    save_progress(progress_path, processed_events, reflected_days)
    print("\nDone.")
    print(f"Processed new events: {total_processed}")
    print(f"Skipped resumed events: {total_skipped}")
    print(f"Progress: {progress_path}")
    print(f"Graphs: {args.output_dir}")


if __name__ == "__main__":
    run()
