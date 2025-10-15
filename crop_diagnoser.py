"""
Crop Problem Diagnoser — Streamlit + CLI

Setup (run these in your terminal):
- pip install openai streamlit
- export GROK_API_KEY="<your_xai_api_key>"

Run the Streamlit dashboard:
- streamlit run crop_diagnoser.py

Run the CLI:
- python crop_diagnoser.py --symptoms "yellow leaves on tomato plants" [--rule-based]

Notes:
- This tool uses xAI's Grok API through the OpenAI-compatible SDK.
- If the API key is missing or the call fails, it falls back to a rule-based diagnoser.
- This assistant is for informational purposes only and is not a substitute for professional agronomy advice.
"""

from __future__ import annotations

import os
import re
import sys
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

# Third-party imports
OPENAI_AVAILABLE = True
try:
    from openai import OpenAI  # OpenAI-compatible SDK
except Exception:  # ImportError or version issues
    OPENAI_AVAILABLE = False

STREAMLIT_AVAILABLE = True
try:
    import streamlit as st
except Exception:
    STREAMLIT_AVAILABLE = False


# -----------------------------
# Data structures and constants
# -----------------------------

DEFAULT_GROK_MODEL = os.getenv("GROK_MODEL", "grok-beta")
MAX_TOKENS = 200
TEMPERATURE = 0.3

SEVERITY_COLORS = {
    "high": "#fddede",   # red-ish
    "medium": "#fff4ce", # yellow-ish
    "low": "#def7ec",    # green-ish
}


@dataclass
class Diagnosis:
    symptom: str
    issue: str
    actions: List[str]
    severity: str = "medium"  # one of: high, medium, low


# -----------------------------
# Rule-based fallback mappings
# -----------------------------

RULES: Dict[str, List[Dict[str, Any]]] = {
    # Nutrient deficiencies / general physiology
    "yellow leaves": [
        {
            "issue": "Nitrogen deficiency",
            "actions": ["Apply balanced fertilizer (NPK)", "Test and adjust soil pH"],
            "severity": "medium",
        },
        {
            "issue": "Overwatering",
            "actions": ["Reduce watering", "Improve soil drainage"],
            "severity": "medium",
        },
    ],
    "wilting": [
        {
            "issue": "Underwatering",
            "actions": ["Increase watering frequency", "Mulch to retain moisture"],
            "severity": "medium",
        },
        {
            "issue": "Root rot",
            "actions": ["Improve drainage", "Remove affected roots; replant in dry soil"],
            "severity": "high",
        },
    ],
    "brown spots": [
        {
            "issue": "Leaf spot (fungal)",
            "actions": ["Remove infected leaves", "Apply appropriate fungicide"],
            "severity": "high",
        },
        {
            "issue": "Nutrient imbalance",
            "actions": ["Test soil", "Apply micronutrients as needed"],
            "severity": "medium",
        },
    ],
    "black spots": [
        {
            "issue": "Bacterial spot",
            "actions": ["Improve air circulation", "Use copper-based bactericide"],
            "severity": "high",
        }
    ],
    "white powder": [
        {
            "issue": "Powdery mildew",
            "actions": ["Apply sulfur or potassium bicarbonate", "Avoid overhead watering"],
            "severity": "high",
        }
    ],
    "powdery mildew": [
        {
            "issue": "Powdery mildew",
            "actions": ["Apply sulfur or potassium bicarbonate", "Avoid overhead watering"],
            "severity": "high",
        }
    ],
    "holes in leaves": [
        {
            "issue": "Caterpillars or beetles",
            "actions": ["Hand-pick pests", "Use BT or pyrethrin as labeled"],
            "severity": "high",
        },
        {
            "issue": "Leaf miners",
            "actions": ["Remove affected leaves", "Use spinosad if severe"],
            "severity": "high",
        },
    ],
    "curling leaves": [
        {
            "issue": "Aphids or whiteflies",
            "actions": ["Spray insecticidal soap", "Introduce beneficial insects"],
            "severity": "high",
        },
        {
            "issue": "Heat stress",
            "actions": ["Provide shade", "Water early morning"],
            "severity": "medium",
        },
    ],
    "stunted growth": [
        {
            "issue": "Nutrient deficiency",
            "actions": ["Apply balanced fertilizer", "Test soil pH"],
            "severity": "medium",
        },
        {
            "issue": "Compacted soil",
            "actions": ["Aerate soil", "Add organic matter"],
            "severity": "low",
        },
    ],
    "mushy roots": [
        {
            "issue": "Root rot",
            "actions": ["Improve drainage", "Allow soil to dry between waterings"],
            "severity": "high",
        }
    ],
    "blossom end rot": [
        {
            "issue": "Calcium deficiency / irregular watering",
            "actions": [
                "Maintain consistent moisture",
                "Apply calcium (e.g., calcium nitrate)",
            ],
            "severity": "medium",
        }
    ],
    "sticky residue": [
        {
            "issue": "Aphids (honeydew)",
            "actions": ["Wash leaves with water", "Use insecticidal soap or neem"],
            "severity": "high",
        }
    ],
    "squiggly lines": [
        {
            "issue": "Leaf miners",
            "actions": ["Remove mined leaves", "Use spinosad if needed"],
            "severity": "high",
        }
    ],
    "orange pustules": [
        {
            "issue": "Rust (fungal)",
            "actions": ["Remove infected leaves", "Apply labeled fungicide"],
            "severity": "high",
        }
    ],
    "yellow angular spots": [
        {
            "issue": "Downy mildew",
            "actions": ["Improve airflow", "Use appropriate fungicide (e.g., phosphonates)"],
            "severity": "high",
        }
    ],
    "overwatering": [
        {
            "issue": "Overwatering",
            "actions": ["Reduce watering", "Improve drainage"],
            "severity": "medium",
        }
    ],
    "underwatering": [
        {
            "issue": "Underwatering",
            "actions": ["Increase watering", "Mulch to reduce evaporation"],
            "severity": "medium",
        }
    ],
    "burnt tips": [
        {
            "issue": "Nutrient burn",
            "actions": ["Flush soil with water", "Reduce fertilizer concentration"],
            "severity": "medium",
        }
    ],
}

# For simple matching, extend synonyms to catch common phrasings
SYNONYMS: Dict[str, List[str]] = {
    "yellow leaves": ["yellowing leaves", "leaves turning yellow"],
    "white powder": ["white powder on leaves", "white fungal growth"],
    "holes in leaves": ["chewed leaves", "holes"],
    "curling leaves": ["leaf curl", "leaves curling"],
    "mushy roots": ["soft roots", "rotting roots"],
    "sticky residue": ["honeydew", "sticky leaves"],
    "orange pustules": ["orange spots", "rust pustules"],
    "yellow angular spots": ["yellow angular leaf spots", "angular yellow patches"],
    "burnt tips": ["burned leaf tips", "tip burn"],
}


# -----------------------------
# Utility helpers
# -----------------------------

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def expand_rule_keys() -> Dict[str, List[Dict[str, Any]]]:
    """Return a mapping including synonyms for easier matching."""
    expanded: Dict[str, List[Dict[str, Any]]] = {}
    for key, entries in RULES.items():
        expanded[key] = entries
        for syn in SYNONYMS.get(key, []):
            expanded[syn] = entries
    return expanded


EXPANDED_RULES = expand_rule_keys()


def classify_severity_from_issue(issue: str) -> str:
    text = issue.lower()
    if any(k in text for k in ["aphid", "caterpillar", "beetle", "leaf miner", "bacterial", "fungal", "mildew", "rot", "virus", "pest"]):
        return "high"
    if any(k in text for k in ["deficiency", "nutrient", "ph", "water", "overwatering", "underwatering"]):
        return "medium"
    return "low"


# -----------------------------
# LLM integration (xAI Grok via OpenAI-compatible SDK)
# -----------------------------

def get_grok_client(api_key: Optional[str]) -> Optional["OpenAI"]:
    """Initialize the OpenAI-compatible client pointing at xAI's Grok API."""
    if not OPENAI_AVAILABLE:
        return None
    key = api_key or os.getenv("GROK_API_KEY")
    if not key:
        return None
    try:
        client = OpenAI(api_key=key, base_url="https://api.x.ai/v1")
        return client
    except Exception:
        return None


def build_system_prompt() -> str:
    return (
        "You are an agronomy assistant. Analyze crop symptoms and map them to 1–3 likely issues. "
        "For each issue, suggest 1–3 concise preventive/corrective actions. Output strictly one line per issue in the format: "
        "<Symptom> → <Likely issue> → <Action 1>; <Action 2>; <Action 3>. "
        "Do not add explanations or extra text. Limit to 200 tokens total."
    )


def diagnose_with_llm(symptoms_text: str, api_key: Optional[str] = None, model: str = DEFAULT_GROK_MODEL) -> Tuple[List[Diagnosis], str]:
    """Call Grok via the OpenAI-compatible SDK and parse its response into Diagnosis objects.

    Returns: (diagnoses, raw_response_text). If the client cannot be initialized, raises RuntimeError.
    """
    client = get_grok_client(api_key)
    if client is None:
        raise RuntimeError("LLM client not available; missing GROK_API_KEY or openai package.")

    system_prompt = build_system_prompt()
    user_prompt = (
        f"Symptoms: {symptoms_text}\n"
        "Return 1–3 lines, each strictly matching the format: "
        "Symptom → Likely issue → Action 1; Action 2; Action 3 (actions 1–3, 1–3 items)."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        content = (response.choices[0].message.content or "").strip()
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}")

    diagnoses = parse_llm_output(content, fallback_symptom=symptoms_text)
    return diagnoses, content


# -----------------------------
# Parsing and formatting
# -----------------------------

def parse_llm_output(output: str, fallback_symptom: Optional[str] = None) -> List[Diagnosis]:
    """Parse LLM output expecting 1+ lines of the shape:
    Symptom → Issue → Action 1; Action 2; Action 3

    Accepts '->' as an alternative to '→'. Returns a list of Diagnosis.
    """
    if not output:
        return []

    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    results: List[Diagnosis] = []

    for line in lines:
        # Normalize separators: split only on the arrow characters '→' or '->'.
        # Avoid splitting on plain hyphens which may appear inside issue names.
        parts = re.split(r"\s*(?:→|->)\s*", line)
        parts = [p.strip() for p in parts if p.strip()]

        if len(parts) < 2:
            # Skip lines that clearly don't match
            continue

        # Parts expectation: [symptom, issue, actions]
        symptom_part = parts[0]
        issue_part = parts[1]
        actions_part = parts[2] if len(parts) >= 3 else ""

        # If the model omitted a symptom, backfill with fallback
        if not symptom_part and fallback_symptom:
            symptom_part = fallback_symptom

        # Split actions by ';'
        actions = [a.strip().rstrip('.') for a in actions_part.split(';') if a.strip()]
        if not actions:
            # Try commas as separators if none were found
            actions = [a.strip().rstrip('.') for a in actions_part.split(',') if a.strip()]

        severity = classify_severity_from_issue(issue_part)
        results.append(Diagnosis(symptom=symptom_part, issue=issue_part, actions=actions, severity=severity))

    return results


def format_single_line(diagnoses: List[Diagnosis]) -> str:
    """Aggregate multiple diagnoses into a single line."""
    if not diagnoses:
        return "No diagnosis available."

    formatted_chunks: List[str] = []
    for d in diagnoses:
        actions_str = "; ".join(d.actions) if d.actions else "No actions provided"
        formatted_chunks.append(f"{d.symptom} → {d.issue} → {actions_str}")
    return " | ".join(formatted_chunks)


# -----------------------------
# Rule-based diagnoser
# -----------------------------

def diagnose_with_rules(symptoms_text: str, max_issues: int = 3) -> List[Diagnosis]:
    """Simple substring-based matcher against RULES with synonyms."""
    text = normalize_text(symptoms_text)
    matched: List[Diagnosis] = []

    for key, entries in EXPANDED_RULES.items():
        if key in text:
            for ent in entries:
                issue = ent["issue"]
                actions = list(ent.get("actions", []))
                severity = ent.get("severity") or classify_severity_from_issue(issue)
                matched.append(Diagnosis(symptom=key, issue=issue, actions=actions, severity=severity))
                if len(matched) >= max_issues:
                    return matched

    # Heuristic fallbacks if nothing matched
    if not matched:
        # Try water-related heuristics
        if any(w in text for w in ["wilt", "droop", "dry", "crispy"]):
            matched.append(Diagnosis(
                symptom="wilting",
                issue="Underwatering",
                actions=["Increase watering", "Mulch to retain moisture"],
                severity="medium",
            ))
        elif any(w in text for w in ["yellow", "pale"]):
            matched.append(Diagnosis(
                symptom="yellow leaves",
                issue="Nitrogen deficiency",
                actions=["Apply balanced fertilizer (NPK)", "Test and adjust soil pH"],
                severity="medium",
            ))
        else:
            matched.append(Diagnosis(
                symptom="unspecified",
                issue="Insufficient information",
                actions=["Provide more detail (spots, color, patterns)", "Consult local expert"],
                severity="low",
            ))

    return matched[:max_issues]


# -----------------------------
# Streamlit UI
# -----------------------------

def render_streamlit_app():
    if not STREAMLIT_AVAILABLE:
        print("Streamlit is not installed. Install with: pip install streamlit")
        return

    st.set_page_config(page_title="Crop Diagnoser", page_icon="🌱", layout="centered")
    st.title("🌱 Crop Problem Diagnoser")
    st.markdown(
        "Provide crop symptoms (e.g., 'yellow leaves on tomato plants') and get 1–3 likely issues with actions."
    )

    with st.sidebar:
        st.header("Settings")
        sidebar_api_key = st.text_input("xAI GROK_API_KEY", type="password", help="Overrides GROK_API_KEY env var for this session")
        model = st.text_input("Model", value=DEFAULT_GROK_MODEL, help="e.g., grok-beta or latest available")
        rule_only = st.toggle("Use rule-based mode only", value=False)
        st.caption("Don't have the key set? Export it in your shell: export GROK_API_KEY=...")

    symptoms = st.text_area("Describe symptoms", placeholder="e.g., yellow leaves on tomato plants; holes in leaves; wilting stems")
    submitted = st.button("Diagnose")

    if submitted:
        if not symptoms.strip():
            st.warning("Please enter some symptoms.")
            st.stop()

        diagnoses: List[Diagnosis] = []
        used_llm = False
        raw_llm = ""

        api_key_to_use = sidebar_api_key or os.getenv("GROK_API_KEY")

        if not rule_only and api_key_to_use and OPENAI_AVAILABLE:
            try:
                diagnoses, raw_llm = diagnose_with_llm(symptoms, api_key=api_key_to_use, model=model)
                used_llm = True
            except Exception as e:
                st.info(f"LLM unavailable or failed ({e}). Falling back to rule-based.")
                diagnoses = diagnose_with_rules(symptoms)
        else:
            diagnoses = diagnose_with_rules(symptoms)

        single_line = format_single_line(diagnoses)

        st.subheader("Results")
        st.code(single_line)

        # Color-coded cards
        st.markdown("### Suggested Actions")
        for d in diagnoses:
            color = SEVERITY_COLORS.get(d.severity, SEVERITY_COLORS["medium"])
            actions_html = " ; ".join(d.actions) if d.actions else "No actions provided"
            card_html = f"""
            <div style=""border:1px solid #ddd;border-radius:8px;padding:12px;margin-bottom:10px;background:{color};"">
              <div style=""font-weight:600;margin-bottom:4px;"">{d.symptom} → {d.issue}</div>
              <div style=""opacity:0.9;"">{actions_html}</div>
              <div style=""margin-top:6px;font-size:12px;opacity:0.7;"">Severity: {d.severity}</div>
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)

        with st.expander("Model output (raw)"):
            if used_llm:
                st.text(raw_llm)
            else:
                st.text("Rule-based mode used; no model output available.")

    st.divider()
    st.caption(
        "This assistant can make mistakes. For important decisions, consult a local agronomist or extension service."
    )


# -----------------------------
# CLI mode
# -----------------------------

def run_cli():
    parser = argparse.ArgumentParser(description="Crop Problem Diagnoser (LLM + rule-based fallback)")
    parser.add_argument("--symptoms", type=str, required=True, help="Text describing crop symptoms")
    parser.add_argument("--model", type=str, default=DEFAULT_GROK_MODEL, help="Grok model name (e.g., grok-beta)")
    parser.add_argument("--api-key", type=str, default=None, help="xAI API key (overrides GROK_API_KEY env)")
    parser.add_argument("--rule-based", action="store_true", help="Force rule-based mode only")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("GROK_API_KEY")

    diagnoses: List[Diagnosis]
    used_llm = False
    raw_llm = ""

    if not args.rule_based and api_key and OPENAI_AVAILABLE:
        try:
            diagnoses, raw_llm = diagnose_with_llm(args.symptoms, api_key=api_key, model=args.model)
            used_llm = True
        except Exception as e:
            print(f"LLM unavailable or failed ({e}). Falling back to rule-based.")
            diagnoses = diagnose_with_rules(args.symptoms)
    else:
        if not OPENAI_AVAILABLE and not args.rule_based:
            print("openai package not available. Install with: pip install openai")
        if not api_key and not args.rule_based:
            print("GROK_API_KEY not set. Falling back to rule-based.")
        diagnoses = diagnose_with_rules(args.symptoms)

    single_line = format_single_line(diagnoses)
    print(single_line)

    # Optional: pretty print details
    for d in diagnoses:
        print(f"- {d.symptom} → {d.issue} → {'; '.join(d.actions)} (severity: {d.severity})")

    if used_llm and raw_llm:
        print("\n[Raw model output]\n" + raw_llm)


# -----------------------------
# Entrypoint
# -----------------------------

if __name__ == "__main__":
    # If run with arguments, prefer CLI; otherwise, try Streamlit app.
    # This avoids confusion when users simply run `python crop_diagnoser.py` (no args).
    has_cli_args = len(sys.argv) > 1
    if has_cli_args:
        run_cli()
    else:
        if STREAMLIT_AVAILABLE:
            # Allow executing as a regular script to preview the layout in Streamlit.
            # Note: Preferred way remains `streamlit run crop_diagnoser.py`.
            render_streamlit_app()
        else:
            print("No arguments provided and Streamlit not installed.\n"
                  "Install Streamlit (pip install streamlit) or run with --symptoms for CLI.")
