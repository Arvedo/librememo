#!/usr/bin/env python3
"""Pure-stdlib L0-L4 anti-repetition & custom-key diversity ledger for LibreMemo V2."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter, deque
from pathlib import Path
from typing import Deque, List, Optional, Sequence, Set, Tuple

# Fixed LibreChat schema keys banned under open_snake_case
FIXED_LIBRECHAT_KEYS: Set[str] = {
    "preferences",
    "work_info",
    "personal_info",
    "skills",
    "interests",
    "context",
    "user_preferences",
    "personal_information",
    "learned_facts",
    "conversation_context",
}

# L0: Hard-banned static boilerplate & over-cloned legacy tropes
BANNED_BOILERPLATE_SUBSTRINGS: Tuple[str, ...] = (
    "prefers concise, scannable answers without filler",
    "prefers 24-hour clock timestamps",
    "prefers metric si units by default",
    "likes numbered checklists for multi-step instructions",
    "prefers iso currency codes alongside prices",
    "appreciates direct, practical explanations without excessive apologies",
    "concise, direct answers rather than lengthy",
    "24-hour time formatting",
    "dates in iso 8601 format",
    "clear step-by-step instructions",
    "prefers metric units",
    "tables over prose",
    "technical accuracy over simplified summaries",
    "madras craft",
    "usp law school",
    "mabe 30-inch",
    "balmuda toaster",
    "lisinopril 10mg",
    "atorvastatin 20mg",
    "södermalm",
    "oakhill dog",
    "sawstop pcs",
    "festool domino",
    "bluegrass mandolin",
    "egerton evening",
    "straits legal",
    "kyoto university working groups",
    "2-hour weekend declutter",
    "high-protein weekday meal-prep",
    "meal-prep box",
    "kumiko woodworking",
    "linocut prints and handmade sketchbooks",
    "sl tunnelbana boat line 83",
)

# L4a: Overused sentence openings capped at <= 1.0% of rolling 1,000 memories
VALUE_OPENER_CAP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("user_works_as", re.compile(r"^\s*user\s+works\s+as\s+(?:a|an)\b", re.I)),
    ("user_lives_in", re.compile(r"^\s*user\s+lives\s+in\b", re.I)),
    ("user_is_interested", re.compile(r"^\s*user\s+is\s+interested\s+in\b", re.I)),
    ("user_prefers_metric", re.compile(r"^\s*user\s+prefers\s+(?:metric|24-hour|concise|iso)\b", re.I)),
    ("user_is_building", re.compile(r"^\s*user\s+is\s+building\s+a\b", re.I)),
    ("user_planned_to", re.compile(r"^\s*user\s+planned\s+to\s+(?:buy|pick|visit)\b", re.I)),
    ("user_is_a", re.compile(r"^\s*user\s+is\s+a\b", re.I)),
    ("user_keeps_a", re.compile(r"^\s*user\s+keeps\s+a\b", re.I)),
    ("user_has_a", re.compile(r"^\s*user\s+has\s+a\b", re.I)),
)

# L4b: Over-represented concepts capped at <= 0.25%
HOT_CONCEPT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("metric_units", re.compile(r"\b(?:metric\s+(?:si\s+)?units?|si\s+units?)\b", re.I)),
    ("clock_24h", re.compile(r"\b24-?hour\s+(?:clock|time)\b", re.I)),
    ("iso_currency", re.compile(r"\biso\s+(?:currency|8601)\b", re.I)),
    ("numbered_checklist", re.compile(r"\bnumbered\s+checklists?\b", re.I)),
    ("hardware_store", re.compile(r"\bhardware\s+store\b", re.I)),
    ("cordless_drill", re.compile(r"\bcordless\s+drill\b", re.I)),
    ("raised_bed", re.compile(r"\braised\s+(?:garden\s+)?beds?\b", re.I)),
    ("night_shift", re.compile(r"\bnight\s+shifts?\b", re.I)),
    ("sourdough", re.compile(r"\bsourdough\b", re.I)),
    ("bouldering", re.compile(r"\bbouldering\b", re.I)),
    ("lactose_intolerant", re.compile(r"\blactose\s+intolerant\b", re.I)),
    ("celiac_disease", re.compile(r"\bceliac\s+disease\b", re.I)),
    ("nut_allergy", re.compile(r"\b(?:tree[- ]?nut|peanut|nut)\s+allerg\w+\b", re.I)),
)

_KEY_SUFFIX_RE = re.compile(
    r"(?:_preferences?|_habits?|_plans?|_projects?|_notes?|_schedules?|_setups?|_info|_details?|_profile)$"
)

KEY_SYNONYM_CLUSTERS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("CLUSTER_UNITS", re.compile(r"(?:measurement|metric|unit_system|unit_pref|si_unit)")),
    ("CLUSTER_STYLE", re.compile(r"(?:response_format|step_format|tone_pref|answer_style|checklist)")),
    ("CLUSTER_CLOCK", re.compile(r"(?:time_format|clock_format|date_format|iso_currency|currency_format)")),
    ("CLUSTER_SHIFT", re.compile(r"(?:night_shift|shift_rotation|work_schedule|shift_pattern)")),
)

# Domain-specific valid key sets for custom_valid_keys & expanded alt_valid_keys
DOMAIN_CUSTOM_KEY_SETS: Tuple[Tuple[str, ...], ...] = (
    # Work verticals (25)
    ("field_site", "crop_rotation", "equipment_fleet", "soil_metrics", "compliance_log", "seasonal_schedule", "vendor_contacts"),
    ("aircraft_type", "maintenance_check", "flight_ops_rules", "hangar_location", "avionics_stack", "crew_roster", "regulatory_notes"),
    ("vehicle_platform", "diagnostic_tools", "workshop_schedule", "parts_suppliers", "calibration_specs", "fleet_policy", "safety_checklist"),
    ("portfolio_mandate", "risk_thresholds", "reporting_cadence", "compliance_rules", "client_segment", "crm_workflow", "tax_jurisdiction"),
    ("lab_protocol", "assay_equipment", "biosafety_level", "reagent_inventory", "sample_tracking", "publication_targets", "grant_deadlines"),
    ("process_unit", "polymer_specs", "safety_sds", "batch_records", "qc_tolerances", "plant_shift", "raw_materials"),
    ("dataset_pipeline", "compute_cluster", "evaluation_metrics", "annotation_guide", "model_constraints", "experiment_notes", "deployment_env"),
    ("structural_code", "site_location", "contractor_list", "permit_status", "cad_workflow", "inspection_schedule", "material_specs"),
    ("storefront_stack", "fulfillment_sla", "catalog_rules", "pricing_policy", "carrier_accounts", "returns_workflow", "promo_calendar"),
    ("course_syllabus", "grading_rubric", "department_role", "office_hours", "lms_platform", "research_focus", "advising_notes"),
    ("pcb_toolchain", "fab_vendor", "test_fixtures", "firmware_branch", "lab_instruments", "emc_compliance", "bom_constraints"),
    ("grid_zone", "substation_assets", "outage_protocol", "metering_system", "tariff_structure", "safety_clearance", "dispatch_schedule"),
    ("emissions_scope", "audit_standard", "water_metrics", "waste_streams", "site_permits", "sensor_network", "reporting_year"),
    ("menu_constraints", "prep_station", "supplier_deliveries", "food_safety_log", "seating_capacity", "pos_system", "staff_rota"),
    ("agency_division", "procurement_rules", "public_records_policy", "case_workflow", "constituent_desk", "budget_cycle", "archival_rules"),
    ("clinical_unit", "ehr_workflow", "shift_handover", "protocol_updates", "triage_notes", "continuing_ed", "credential_renewal"),
    ("practice_area", "court_jurisdiction", "docket_system", "filing_deadlines", "billing_rules", "client_intake", "conflict_checks"),
    ("warehouse_hub", "customs_broker", "freight_lanes", "wms_system", "cold_chain_limits", "carrier_slas", "inventory_cycle"),
    ("workcell_id", "plc_platform", "tooling_offsets", "cycle_time_target", "quality_gates", "maintenance_window", "shift_handover"),
    ("editorial_desk", "style_guide", "cms_workflow", "print_deadlines", "factcheck_rules", "licensing_terms", "syndication_feeds"),
    ("pit_sector", "haulage_fleet", "assay_lab", "ventilation_specs", "shift_rotation", "safety_briefing", "ore_blending"),
    ("building_portfolio", "hvac_controls", "tenant_slas", "preventive_maint", "lease_milestones", "utility_meters", "vendor_roster"),
    ("core_network", "tower_sites", "noc_escalation", "spectrum_bands", "cpe_firmware", "fiber_routes", "sla_targets"),
    ("garment_line", "mill_suppliers", "sizing_blocks", "dye_lot_rules", "sample_schedule", "sustainability_certs", "showroom_dates"),
    ("repo_architecture", "ci_runner", "oncall_rotation", "observability_stack", "release_cadence", "security_policy", "staging_cluster"),
    # DIY & Maker (12)
    ("shop_layout", "joinery_tools", "lumber_stock", "finish_schedule", "dust_collection", "current_build", "safety_gear"),
    ("bench_equipment", "mcu_families", "component_bins", "power_rails", "firmware_sdk", "enclosure_notes", "active_circuit"),
    ("server_rack", "network_topology", "backup_policy", "container_hosts", "ups_runtime", "dns_routing", "storage_pools"),
    ("house_systems", "plumbing_zones", "electrical_panel", "renovation_queue", "tool_inventory", "code_permits", "material_sources"),
    ("garden_zones", "soil_amendments", "watering_schedule", "seed_inventory", "compost_bins", "pest_control", "harvest_log"),
    ("array_specs", "battery_chemistry", "inverter_limits", "load_priority", "wiring_gauge", "monitoring_app", "backup_plan"),
    ("printer_fleet", "slicer_profiles", "filament_stock", "cnc_endmills", "enclosure_mods", "calibration_log", "part_queue"),
    ("bike_fleet", "garage_tools", "maintenance_intervals", "tire_pressures", "parts_wishlist", "diagnostic_notes", "ride_setup"),
    ("machine_setup", "fabric_stash", "leather_weights", "pattern_archive", "thread_sizes", "active_garment", "hardware_stock"),
    ("kiln_schedule", "clay_bodies", "glaze_recipes", "studio_tools", "binding_press", "paper_grain", "firing_notes"),
    ("canner_specs", "ferment_vessels", "brine_ratios", "pantry_inventory", "batch_dates", "storage_temp", "starter_cultures"),
    ("repair_bench", "appliance_models", "spare_parts", "schematic_notes", "multimeter_checks", "warranty_status", "descaling_cycle"),
    # Private & Everyday (12)
    ("tax_filing", "insurance_policies", "budget_goals", "banking_setup", "retirement_plan", "recurring_bills", "advisor_notes"),
    ("care_routine", "medication_schedule", "specialist_visits", "mobility_aids", "sleep_habits", "symptom_log", "insurance_claims"),
    ("household_members", "school_schedule", "eldercare_notes", "chore_rotation", "family_calendar", "pet_care", "emergency_contacts"),
    ("apartment_details", "utility_providers", "heating_setup", "landlord_contacts", "appliance_notes", "lease_renewal", "maintenance_log"),
    ("transit_passes", "commute_routes", "travel_documents", "relocation_tasks", "packing_list", "booking_prefs", "loyalty_programs"),
    ("hobby_schedule", "instrument_gear", "study_goals", "club_membership", "practice_log", "reading_list", "language_study"),
    ("dietary_rules", "kitchen_appliances", "weekly_groceries", "meal_routine", "spice_pantry", "allergies", "beverage_prefs"),
    ("community_roles", "volunteer_shifts", "civic_filings", "continuing_classes", "local_clubs", "legal_paperwork", "event_planning"),
    ("account_profile", "workflow_rules", "project_status", "tool_stack", "constraints", "location_notes", "schedule_prefs"),
    ("resident_info", "home_projects", "daily_logistics", "health_notes", "learning_track", "finance_reminders", "contact_rules"),
    ("workspace_setup", "client_projects", "billing_cycle", "compliance_docs", "equipment_list", "team_cadence", "travel_rules"),
    ("studio_inventory", "active_commissions", "material_vendors", "shipping_prefs", "exhibition_dates", "care_instructions", "pricing_tiers"),
)


def pick_domain_custom_key_set(seed_key: str, rng_idx: Optional[int] = None) -> List[str]:
    """Deterministically select a 7-key domain schema from `DOMAIN_CUSTOM_KEY_SETS`."""
    if rng_idx is None:
        h = int.from_bytes(hashlib.blake2b(seed_key.encode("utf-8"), digest_size=4).digest(), "little")
    else:
        h = int(rng_idx)
    return list(DOMAIN_CUSTOM_KEY_SETS[h % len(DOMAIN_CUSTOM_KEY_SETS)])


_NORM_STRIP_RE = re.compile(r"(?:\b\d{4}-\d{2}-\d{2}\b|\b\d+(?:[.,]\d+)?\b|[^\w\s])")


def normalize_memory_value_for_dedup(val: str) -> str:
    """Lowercase and strip dates, numbers, and punctuation for near-duplicate hashing."""
    s = _NORM_STRIP_RE.sub(" ", str(val or "").lower())
    return " ".join(s.split())


def value_blake2b(val: str) -> str:
    """Return a 16-hex-char BLAKE2b digest of a normalized memory value."""
    norm = normalize_memory_value_for_dedup(val)
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest()


def word_shingles(val: str) -> Set[Tuple[str, ...]]:
    """Extract 4-gram or 5-gram word shingles from a normalized memory value."""
    words = normalize_memory_value_for_dedup(val).split()
    n = 4 if len(words) < 12 else 5
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def normalize_key_cluster(key: str) -> Tuple[str, Optional[str]]:
    """Strip common key suffixes and map `key` to an optional synonym cluster."""
    k = str(key or "").strip().lower()
    stripped = k
    while True:
        nxt = _KEY_SUFFIX_RE.sub("", stripped)
        if not nxt or nxt == stripped:
            break
        stripped = nxt
    for cname, pat in KEY_SYNONYM_CLUSTERS:
        if pat.search(k) or pat.search(stripped):
            return stripped, cname
    return stripped, None


class MemoryDiversityLedger:
    """Thread-safe persistent L0-L4 anti-repetition ledger across banks & target calls."""

    def __init__(
        self,
        ledger_path: Optional[Path] = None,
        *,
        shingle_window: int = 5000,
        key_window: int = 2000,
        opener_window: int = 1000,
        max_key_per_window: int = 3,
        max_opener_per_window: int = 10,
        max_hot_concept_per_window: int = 5,
    ) -> None:
        self._lock = threading.Lock()
        self.ledger_path = ledger_path
        self.shingle_window = int(shingle_window)
        self.key_window = int(key_window)
        self.opener_window = int(opener_window)
        self.max_key_per_window = int(max_key_per_window)
        self.max_opener_per_window = int(max_opener_per_window)
        self.max_hot_concept_per_window = int(max_hot_concept_per_window)

        self.seen_val_hashes: Set[str] = set()
        self.shingle_ring: Deque[Set[Tuple[str, ...]]] = deque(maxlen=self.shingle_window)
        self.key_ring: Deque[Tuple[str, Optional[str]]] = deque(maxlen=self.key_window)
        self.key_counts: Counter[str] = Counter()
        self.cluster_counts: Counter[str] = Counter()
        self.opener_ring: Deque[Optional[str]] = deque(maxlen=self.opener_window)
        self.opener_counts: Counter[str] = Counter()
        self.hot_ring: Deque[Tuple[str, ...]] = deque(maxlen=self.key_window)
        self.hot_counts: Counter[str] = Counter()
        self.reject_stats: Counter[str] = Counter()

        if ledger_path and ledger_path.is_file():
            self._load_jsonl(ledger_path)

    def _load_jsonl(self, path: Path) -> None:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    vh = rec.get("vh")
                    if vh:
                        self.seen_val_hashes.add(str(vh))
                    val = str(rec.get("val") or "")
                    key = str(rec.get("key") or "")
                    sm = str(rec.get("sm") or "open_snake_case")
                    if val:
                        self._record_rings_unlocked(key, val, sm)
        except Exception:
            pass

    def _record_rings_unlocked(self, key: str, val: str, schema_mode: str) -> None:
        sh = word_shingles(val)
        if sh:
            self.shingle_ring.append(sh)

        if schema_mode in ("open_snake_case", "custom_valid_keys", "alt_valid_keys"):
            k_norm, clus = normalize_key_cluster(key)
            if len(self.key_ring) == self.key_ring.maxlen:
                old_k, old_c = self.key_ring.popleft()
                self.key_counts[old_k] -= 1
                if old_c:
                    self.cluster_counts[old_c] -= 1
            self.key_ring.append((k_norm, clus))
            self.key_counts[k_norm] += 1
            if clus:
                self.cluster_counts[clus] += 1

        matched_opener: Optional[str] = None
        for oname, opat in VALUE_OPENER_CAP_PATTERNS:
            if opat.search(val):
                matched_opener = oname
                break
        if len(self.opener_ring) == self.opener_ring.maxlen:
            old_o = self.opener_ring.popleft()
            if old_o:
                self.opener_counts[old_o] -= 1
        self.opener_ring.append(matched_opener)
        if matched_opener:
            self.opener_counts[matched_opener] += 1

        hots = tuple(hname for hname, hpat in HOT_CONCEPT_PATTERNS if hpat.search(val) or hpat.search(key))
        if len(self.hot_ring) == self.hot_ring.maxlen:
            old_hots = self.hot_ring.popleft()
            for oh in old_hots:
                self.hot_counts[oh] -= 1
        self.hot_ring.append(hots)
        for h in hots:
            self.hot_counts[h] += 1

    def check_and_commit_entries(
        self,
        entries: Sequence[Tuple[str, str]],
        *,
        schema_mode: str = "open_snake_case",
        dry_run: bool = False,
    ) -> Tuple[bool, str]:
        """Validate all `(key, value)` pairs for one episode/item atomically; commit if all pass."""
        with self._lock:
            staged_hashes: Set[str] = set()
            staged_shingles: List[Set[Tuple[str, ...]]] = []

            for raw_k, raw_v in entries:
                k = str(raw_k or "").strip().lower()
                v = str(raw_v or "").strip()
                if not k or len(v) < 12:
                    self.reject_stats["short_or_empty"] += 1
                    return False, "short_or_empty"

                v_low = v.lower()
                # L0: Banned static boilerplate / legacy tropes
                for banned in BANNED_BOILERPLATE_SUBSTRINGS:
                    if banned in v_low:
                        self.reject_stats["banned_boilerplate_or_trope"] += 1
                        return False, f"banned_boilerplate:{banned[:24]}"

                # L3a: Fixed LibreChat keys forbidden as open_snake_case targets
                if schema_mode == "open_snake_case" and k in FIXED_LIBRECHAT_KEYS:
                    self.reject_stats["fixed_key_in_open_schema"] += 1
                    return False, f"fixed_key_in_open:{k}"

                # L1: Global normalized value hash
                vh = value_blake2b(v)
                if vh in self.seen_val_hashes or vh in staged_hashes:
                    self.reject_stats["duplicate_value_hash"] += 1
                    return False, "duplicate_value_hash"
                staged_hashes.add(vh)

                # L2: Near-duplicate Jaccard shingle gate
                sh = word_shingles(v)
                thresh = 0.60 if len(normalize_memory_value_for_dedup(v).split()) < 12 else 0.55
                if sh:
                    for existing_sh in self.shingle_ring:
                        inter = len(sh & existing_sh)
                        if inter == 0:
                            continue
                        jacc = inter / max(1, len(sh | existing_sh))
                        if jacc >= thresh:
                            self.reject_stats["near_dup_shingle"] += 1
                            return False, "near_dup_shingle"
                    for st_sh in staged_shingles:
                        inter = len(sh & st_sh)
                        if inter and (inter / max(1, len(sh | st_sh))) >= thresh:
                            self.reject_stats["intra_item_near_dup"] += 1
                            return False, "intra_item_near_dup"
                    staged_shingles.append(sh)

                # L3b: Rolling key & concept-cluster cooldown (open/custom only)
                if schema_mode in ("open_snake_case", "custom_valid_keys", "alt_valid_keys"):
                    k_norm, clus = normalize_key_cluster(k)
                    if self.key_counts[k_norm] >= self.max_key_per_window:
                        self.reject_stats["key_cooldown_exceeded"] += 1
                        return False, f"key_cooldown:{k_norm}"
                    if clus and self.cluster_counts[clus] >= self.max_key_per_window:
                        self.reject_stats["cluster_cooldown_exceeded"] += 1
                        return False, f"cluster_cooldown:{clus}"

                # L4a: Value opener cap
                for oname, opat in VALUE_OPENER_CAP_PATTERNS:
                    if opat.search(v) and self.opener_counts[oname] >= self.max_opener_per_window:
                        self.reject_stats["value_opener_cap"] += 1
                        return False, f"opener_cap:{oname}"

                # L4b: Hot concept cap
                for hname, hpat in HOT_CONCEPT_PATTERNS:
                    if (hpat.search(v) or hpat.search(k)) and self.hot_counts[hname] >= self.max_hot_concept_per_window:
                        self.reject_stats["hot_concept_cap"] += 1
                        return False, f"hot_concept_cap:{hname}"

            if dry_run:
                return True, "ok"

            for raw_k, raw_v in entries:
                k = str(raw_k or "").strip().lower()
                v = str(raw_v or "").strip()
                vh = value_blake2b(v)
                self.seen_val_hashes.add(vh)
                self._record_rings_unlocked(k, v, schema_mode)
                if self.ledger_path:
                    self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.ledger_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"vh": vh, "key": k, "val": v[:240], "sm": schema_mode}, ensure_ascii=False) + "\n")
            return True, "ok"
