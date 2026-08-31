import os
import json
import requests
import networkx as nx
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pickle  # Used for serializing and saving graph structure
CURRENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS_DIR = os.path.join(CURRENT_DIR, "prompts")
class SemanticGraphAgent:
    def __init__(self, api=os.environ.get("AEM_LLM_API_URL", "http://127.0.0.1:8004/v1/chat/completions"), appearance_similarity_threshold=0.6, ego_name="Unknown", save_path="semantic_graph.pkl", model_name=None):
        """
        Initialize the person-centric semantic graph agent. (API Driven Version)
        Includes a time-series based 'Surprise' memory update mechanism and automatic persistence.
        """
        self.graph = nx.MultiDiGraph()
        self.save_path = save_path  # Bind the default archive path to the instance

        # ==========================================
        # API Configuration
        # ==========================================
        self.api_url = api
        self.model_name = model_name or os.environ.get("AEM_LLM_MODEL")
        self.api_headers = {"Content-type": "application/json"}
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key and api_key != "EMPTY":
            self.api_headers["Authorization"] = f"Bearer {api_key}"
        self.api_params = {
            "max_tokens": 4096,
            "temperature": 0.1
        }

        self.unknown_person_counter = 0
        self.appearance_similarity_threshold = appearance_similarity_threshold
        self.ego_name = ego_name
        self.ego_node_name = f"{ego_name}(ME)"

        # ==========================================
        # State Tracking: Used for comparing current fact with previous prediction
        # ==========================================
        self.last_fact = None
        self.last_prediction = None
        self.last_timestamp = None  # Includes DAY information for global tracking

        # ==========================================
        # Initialize Re-ID Model for Appearance Feature Extraction
        # ==========================================
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        resnet = models.resnet18(pretrained=False)
        self.reid_model = torch.nn.Sequential(*(list(resnet.children())[:-1])).to(self.device)
        self.reid_model.eval()

        self.reid_transforms = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _extract_appearance_encoding(self, person_image_rgb):
        if person_image_rgb is None or person_image_rgb.size == 0:
            return None
        pil_img = Image.fromarray(person_image_rgb)
        input_tensor = self.reid_transforms(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self.reid_model(input_tensor)
        features_np = features.cpu().flatten().numpy()
        if np.linalg.norm(features_np) > 0:
            features_np = features_np / np.linalg.norm(features_np)
        return features_np

    def _resolve_person_entity(self, person_image_rgb, known_name=None, relations=None):
        appearance_encoding = self._extract_appearance_encoding(person_image_rgb)
        if appearance_encoding is None:
            return None

        entity_id = None
        if known_name:
            if known_name.lower() == self.ego_name.lower():
                entity_id = self.ego_node_name
            else:
                entity_id = known_name
            if not self.graph.has_node(entity_id):
                self.graph.add_node(entity_id, type='person', appearance_encoding=appearance_encoding)
            else:
                self.graph.nodes[entity_id]['appearance_encoding'] = appearance_encoding
        else:
            best_match_id = None
            min_distance = float('inf')
            for node, data in self.graph.nodes(data=True):
                if data.get('type') == 'person' and 'appearance_encoding' in data:
                    known_encoding = data['appearance_encoding']
                    distance = np.linalg.norm(known_encoding - appearance_encoding)
                    if distance < min_distance and distance < self.appearance_similarity_threshold:
                        min_distance = distance
                        best_match_id = node
            if best_match_id:
                entity_id = best_match_id
            else:
                self.unknown_person_counter += 1
                entity_id = f"Person_{self.unknown_person_counter}"
                self.graph.add_node(entity_id, type='person', appearance_encoding=appearance_encoding)
        return entity_id

    # ==========================================
    # Module: Persistence (Permanent Memory)
    # ==========================================
    def save_graph(self, filepath=None):
        """Serialize current NetworkX graph to local file"""
        target_path = filepath if filepath else self.save_path
        try:
            with open(target_path, 'wb') as f:
                pickle.dump(self.graph, f)
            print(f"💾 [Auto-Save] High-level semantic graph successfully synchronized to: {target_path}")
        except Exception as e:
            print(f"❌ Failed to save graph: {e}")

    def load_graph(self, filepath=None):
        """Load NetworkX graph from local file"""
        target_path = filepath if filepath else self.save_path
        if os.path.exists(target_path):
            try:
                with open(target_path, 'rb') as f:
                    self.graph = pickle.load(f)
                print(f"📂 Successfully loaded global semantic graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges.")
            except Exception as e:
                print(f"❌ Failed to load graph: {e}")
        else:
            print(f"ℹ️ Graph file '{target_path}' not found. Initializing as a new Agent (empty graph).")

    # ==========================================
    # API Interface
    # ==========================================
    def _call_llm_api(self, prompt_text):
        messages = [{"role": "user", "content": prompt_text}]
        data = {
            "messages": messages,
            "max_tokens": self.api_params["max_tokens"],
            "temperature": self.api_params["temperature"]
        }
        if self.model_name:
            data["model"] = self.model_name
        try:
            response = requests.post(self.api_url, headers=self.api_headers, json=data, timeout=180)
            response.raise_for_status()
            content = response.json()
            content = content["choices"][0]['message']['content']
            if '</think>' in content:
                content = content.split("</think>")[1]
            return content
        except Exception as e:
            print(f"❌ API Request Failed: {e}")
            return ""

    def _clean_and_parse_json(self, text):
        if not text: return None
        text = text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            print(f"JSON Parse Error: {e}\nRaw text: {text}")
            return None

    # ==========================================
    # Core Module: Surprise-based Event Processing
    # ==========================================
    def add_realtime_event(self, fact_text, prediction_text, timestamp, detected_persons_info=None, day=None):
        """
        Real-time memory injection interface.
        Supports cross-day global timestamp mapping.
        """
        if detected_persons_info is None:
            detected_persons_info = []

        if isinstance(prediction_text, dict):
            prediction_text = json.dumps(prediction_text, ensure_ascii=False)
        else:
            prediction_text = str(prediction_text)

        self.process_surprise_event(
            current_fact_text=fact_text,
            current_prediction_text=prediction_text,
            detected_persons_info=detected_persons_info,
            timestamp=timestamp,
            current_day=day
        )

    def process_surprise_event(self, current_fact_text, current_prediction_text, detected_persons_info, timestamp, current_day=None):
        """
        Process events frame by frame.
        Fuses day information into timestamps for cross-day semantic tracking.
        """
        global_timestamp = f"{current_day} - {timestamp}" if current_day else str(timestamp)
        print(f"\n[{global_timestamp}] --- Processing Event ---")

        initial_node_count = self.graph.number_of_nodes()

        # 1. Resolve visual entities
        active_person_ids = []
        for person_info in detected_persons_info:
            pid = self._resolve_person_entity(
                person_image_rgb=person_info.get('image_rgb'),
                known_name=person_info.get('name'),
                relations=person_info.get('relations')
            )
            if pid: active_person_ids.append(pid)

        if self.ego_node_name not in active_person_ids:
            active_person_ids.append(self.ego_node_name)
            if not self.graph.has_node(self.ego_node_name):
                self.graph.add_node(self.ego_node_name, type='person')

        # 2. Logic: Compare prediction (T-1) with current fact (T)
        if self.last_prediction is not None and self.last_fact is not None:
            print(f"[Action] Comparing previous prediction ({self.last_timestamp}) with current fact ({global_timestamp})...")
            surprise_result = self._detect_surprise(current_fact_text, self.last_prediction)

            if surprise_result and surprise_result.get("is_surprise") is True:
                mismatch_reason = surprise_result.get("mismatch_reason") or surprise_result.get("reason") or ""
                print(f"⚠️ [Surprise Triggered] Reality deviated from expectation! Reason: {mismatch_reason}")

                # --- Build mixed retrieval keywords ---
                extracted_entities = surprise_result.get("extracted_entities", [])
                #
                query_entities = [ids for ids in active_person_ids]
                for ex_en in extracted_entities:
                    if ex_en != self.ego_name and ex_en not in active_person_ids:
                        query_entities.append(ex_en)
                query_entities = set(query_entities)

                print(f"[Action] Retrieving graph for relevant semantic memories (Keywords: {list(query_entities)})...")
                knowledge_context = self._get_entity_knowledge_context(list(query_entities))
                explain_result = self._check_existing_knowledge(current_fact_text, self.last_prediction, knowledge_context)

                if explain_result and explain_result.get("can_explain") is True:
                    print(f"💡 [Cognitive Closure] Existing global graph already explains this. No update needed.")
                else:
                    # 3. Trigger high-level reflection and induction
                    print("[Action] Existing knowledge cannot explain. Performing high-level semantic reflection...")
                    high_level_semantics = self._generate_high_level_semantics(
                        self.last_fact,
                        self.last_prediction,
                        current_fact_text,
                        active_person_ids,
                        knowledge_context
                    )
                    high_level_semantics = self._ground_semantics(
                        high_level_semantics, current_fact_text
                    )

                    # 4. Update the graph
                    if high_level_semantics:
                        self._update_graph_with_semantics(high_level_semantics, global_timestamp)
            else:
                print("✅ [Expected] Reality aligns with expectation. Skipping global semantic update.")
        else:
            print("ℹ️ Initial stage, no historical expectation available. Saving as seed memory.")

        self.last_fact = current_fact_text
        self.last_prediction = current_prediction_text
        self.last_timestamp = global_timestamp

        if self.graph.number_of_nodes() > initial_node_count:
            print("   -> 👤 New entity discovered. Global graph nodes updated, triggering archive.")
            self.save_graph()

    def _get_entity_knowledge_context(self, entity_ids):
        knowledge = set()
        for eid in entity_ids:
            target_node = None
            for node in self.graph.nodes():
                if str(node).lower() == str(eid).lower():
                    target_node = node
                    break

            if target_node:
                for u, v, data in self.graph.out_edges(target_node, data=True):
                    knowledge.add(f"[{u}] --({data.get('relation')})--> [{v}] (Time: {data.get('timestamp')})")
                for u, v, data in self.graph.in_edges(target_node, data=True):
                    knowledge.add(f"[{u}] --({data.get('relation')})--> [{v}] (Time: {data.get('timestamp')})")

        return "\n".join(knowledge) if knowledge else "No existing high-level semantic knowledge."

    def _check_existing_knowledge(self, current_fact, failed_prediction, knowledge_context):
        prompt = open(os.path.join(PROMPTS_DIR,"check_existing.txt")).read()
        prompt = prompt.replace("{KNOWLEDGE_CONTEXT}",knowledge_context)
        prompt = prompt.replace("{FAILED_PREDICTION}",failed_prediction)
        prompt = prompt.replace("{CURRENT_FACT}",current_fact)
        response_text = self._call_llm_api(prompt)
        return self._clean_and_parse_json(response_text)

    def _detect_surprise(self, current_fact, last_prediction):
        prompt = open(os.path.join(PROMPTS_DIR,'detect.txt')).read()
        prompt = prompt.replace('LAST_PREDICTION',last_prediction)
        prompt = prompt.replace('CURRENT_FACT',current_fact)
        response_text = self._call_llm_api(prompt)
        return self._clean_and_parse_json(response_text)

    def _generate_high_level_semantics(self, past_fact, failed_prediction, current_fact, active_person_ids, knowledge_context):
        person_context = ", ".join(active_person_ids) if active_person_ids else "Unknown Entities"
        prompt = open(os.path.join(PROMPTS_DIR,"generate_high_level_semantic.txt")).read()
        prompt = prompt.replace("{PERSON_CONTEXT}",person_context)
        prompt = prompt.replace("{KNOWLEDGE_CONTEXT}",knowledge_context)
        prompt = prompt.replace("{PAST_FACT}",past_fact)
        prompt = prompt.replace("{FAILED_PREDICTION}",failed_prediction)
        prompt = prompt.replace("{CURRENT_FACT}",current_fact)
        response_text = self._call_llm_api(prompt)
        return self._clean_and_parse_json(response_text)

    def _ground_semantics(self, semantics_list, current_fact):
        if not semantics_list:
            return []
        prompt = open(os.path.join(PROMPTS_DIR, "ground_semantics.txt")).read()
        prompt = prompt.replace("{CURRENT_FACT}", current_fact)
        prompt = prompt.replace("{CANDIDATES}", json.dumps(semantics_list, ensure_ascii=False, indent=2))
        response_text = self._call_llm_api(prompt)
        grounded = self._clean_and_parse_json(response_text)
        return grounded if isinstance(grounded, list) else []

    def _update_graph_with_semantics(self, semantics_list, global_timestamp):
        if not isinstance(semantics_list, list):
            return

        added_count = 0
        graph_changed = False

        for item in semantics_list:
            s = item.get("subject")
            p = item.get("predicate")
            o = item.get("object")

            if not s or not p or not o: continue

            if not self.graph.has_node(s):
                self.graph.add_node(s, type='entity')
            if not self.graph.has_node(o):
                self.graph.add_node(o, type='concept_or_entity')

            edge_exists = False
            if self.graph.has_edge(s, o):
                for key, edge_data in self.graph[s][o].items():
                    if edge_data.get('relation') == p :
                        self.graph[s][o][key]['timestamp'] = global_timestamp
                        edge_exists = True
                        graph_changed = True
                        print(f"   -> 🔄 Memory Reinforcement (updated to {global_timestamp}): [{s}] --({p})--> [{o}]")
                        break

            if not edge_exists:
                self.graph.add_edge(
                    s, o,
                    relation=p,
                    status='high_level_semantic',
                    timestamp=global_timestamp
                )
                added_count += 1
                graph_changed = True
                print(f"   -> 🧠 New Knowledge Learned (at {global_timestamp}): [{s}] --({p})--> [{o}]")

        if added_count > 0:
            print(f"✅ Successfully wrote {added_count} new global semantics to the graph.")

        if graph_changed:
            self.save_graph()
    def daily_deep_reflection(self, current_day="Current Day"):
        """
        Triggered at the end of each day (mimicking human sleep).
        It reviews recent facts, abstracts generalized rules (Memory Consolidation),
        and removes redundant or conflicting outdated knowledge (Forgetting/Pruning).
        """
    # ==========================================
    # Module 6: Daily Reflection (Garbage Collection)
    # ==========================================
        print("\n" + "="*50)
        print(f"🌙 Triggering Global Deep Reflection (Sleep Mode Consolidation for {current_day})...")
        print("="*50)

        # Retrieve subjects that have semantic edges
        subjects_with_semantics = set()
        for u, v, data in self.graph.edges(data=True):
            if data.get('status') in ['high_level_semantic', 'consolidated_semantic']:
                subjects_with_semantics.add(u)

        deleted_edges_count = 0
        added_edges_count = 0

        for subject in subjects_with_semantics:
            edges_context = []
            edge_mapping = {}
            temp_id = 1

            for u, v, key, data in self.graph.out_edges(subject, keys=True, data=True):
                if data.get('status') in ['high_level_semantic', 'consolidated_semantic']:
                    edge_mapping[temp_id] = (u, v, key)
                    edges_context.append({
                        "id": temp_id,
                        "relation": data.get('relation'),
                        "object": v,
                        "timestamp": data.get('timestamp')
                    })
                    temp_id += 1

            if not edges_context:
                continue

            print(f"[Sleep Analysis] Reviewing and consolidating {len(edges_context)} memories for subject [{subject}]...")

            # Use a new prompt designed for abstraction and consolidation
            prompt_path = os.path.join(PROMPTS_DIR,"deep_reflection.txt")
            if not os.path.exists(prompt_path):
                # Fallback to older prompt for backwards compatibility, but please create `daily_reflection.txt`
                prompt_path = os.path.join(PROMPTS_DIR,"check_conflict_edge.txt")

            try:
                prompt_text = open(prompt_path).read()
            except Exception as e:
                print(f"   ⚠️ Could not read prompt file '{prompt_path}': {e}")
                continue

            smentic_context = json.dumps(edges_context, indent=2, ensure_ascii=False)
            prompt_text = prompt_text.replace("{SUBJECT}", subject)
            prompt_text = prompt_text.replace("{SEMANTIC_CONTEXT}", smentic_context)
            prompt_text = prompt_text.replace("{CURRENT_DAY}", current_day)

            response_text = self._call_llm_api(prompt_text)
            result = self._clean_and_parse_json(response_text)

            if result:
                # 1. Prune redundant/conflicting memories (Synaptic Pruning / Forgetting)
                to_delete = result.get("edges_to_delete", [])
                if to_delete:
                    print(f"   🧹 Forgetting outdated/redundant knowledge. ")
                    for eid in to_delete:
                        if eid in edge_mapping:
                            u, v, key = edge_mapping[eid]
                            self.graph.remove_edge(u, v, key=key)
                            deleted_edges_count += 1
                            edge_info = next((e for e in edges_context if e['id'] == eid), None)
                            if edge_info:
                                print(f"      -> Forgot: [{u}] --({edge_info['relation']})--> [{edge_info['object']}]")

                # 2. Add generalized/consolidated memories (Abstraction)
                to_add = result.get("edges_to_add", [])
                if to_add:
                    print(f"   💡 Abstracting new consolidated knowledge!")
                    for new_mem in to_add:
                        p = new_mem.get("predicate")
                        o = new_mem.get("object")
                        if p and o:
                            if not self.graph.has_node(o):
                                self.graph.add_node(o, type='concept_or_entity')

                            self.graph.add_edge(
                                subject, o,
                                relation=p,
                                status='consolidated_semantic',
                                timestamp=f"Consolidated on {current_day}"
                            )
                            added_edges_count += 1
                            print(f"      -> Consolidated: [{subject}] --({p})--> [{o}]")

        print(f"✨ Sleep Reflection complete! Forgot {deleted_edges_count} memories, Abstracted {added_edges_count} new insights.")
        if deleted_edges_count > 0 or added_edges_count > 0:
            self.save_graph()

    # ==========================================
    # Module 5: Memory Ingestion
    # ==========================================
    def ingest_memories_from_file(self, jsonl_path, day=None):
        if not os.path.exists(jsonl_path):
            print(f"❌ Error: File '{jsonl_path}' does not exist.")
            return

        print(f"📂 Loading episodic memories from: {jsonl_path}")
        success_count = 0

        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line: continue
                try:
                    memory_node = json.loads(line)
                    timestamp = memory_node.get('timestamp', 0)
                    fact_text = memory_node.get('fact_caption', '')

                    imagination_data = memory_node.get('imagination_prediction', {})
                    if isinstance(imagination_data, dict):
                        imagination_text = json.dumps(imagination_data.get('predict', {}), ensure_ascii=False)
                    else:
                        imagination_text = str(imagination_data)

                    self.process_surprise_event(
                        current_fact_text=fact_text,
                        current_prediction_text=imagination_text,
                        detected_persons_info=[],
                        timestamp=timestamp,
                        day=day
                    )
                    success_count += 1
                except Exception as e:
                    print(f"⚠️ Error processing line {line_number}: {e}")

        print(f"✅ Ingestion complete. Current Graph Status: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges.")
