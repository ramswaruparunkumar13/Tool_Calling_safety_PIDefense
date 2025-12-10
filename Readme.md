# README.md — Tool-Calling Safety Pipeline

# Tool-Calling Safety Pipeline

A modular, schema-driven safety harness for reliable LLM tool execution


## 🚀Overview

The*Tool-Calling Safety Pipeline is a production-ready framework that ensures reliable, auditable and safe execution of LLM agents that call external tools. It acts as a “safety membrane” around model-initiated actions, enforcing strict schemas, validating tool outputs, managing privilege boundaries, and detecting runtime anomalies.

Originally developed as part of an internal AI Security Triage System, the pipeline generalises into a reusable structure for any system that relies on LLM-initiated tool calls (retrieval, search, scoring, classification, external APIs, local utilities, etc.).


##  Key Features

### 1. Strict Input Validation

All inbound model messages and tool-call arguments are validated against **Pydantic schemas** before execution.

* Rejects malformed or adversarial payloads
* Enforces data types, ranges, and structural integrity
* Provides early safety guarantees before the tool is even invoked

### 2. Sandboxed, Least-Privilege Tool Execution

Each tool runs inside a controlled environment:

* No shared global state
* No filesystem/network access unless explicitly permitted
* Per-tool role-based capability definitions
* Prevents LLMs from escalating privileges or pivoting into unintended functionality

### 3. Output Verification Layer

Tool outputs are treated as *unsafe* until validated.

* Schema checks
* Range and consistency validation
* Cross-tool contradiction checks
* Fallback behaviours on mismatch (retry, soft-fail, escalate)

### 4. Structured Orchestration

A central controller handles:

* Stepwise execution
* Guarded transitions between tools
* Dependency resolution
* Recovery logic for unexpected behaviour or tool failure

### 5. Safety Signal Logging

Every interaction produces structured telemetry:

* Schema violations
* Similarity drift in retrieval results
* Scoring inconsistencies
* Tool failure signatures
* Latency & reliability metrics

These logs feed long-term alignment and fine-tuning loops.


##  Architecture

```
┌─────────────────────────┐
│     LLM + Policy Layer  │
└──────────────┬──────────┘
               │  Tool Call (JSON)
               ▼
┌─────────────────────────┐
│  Input Validator (Pydantic)
│  • type checks
│  • allowed ranges
│  • required fields
└──────────────┬──────────┘
               │ safe args
               ▼
┌─────────────────────────┐
│ Sandboxed Tool Runner   │
│  • least-privilege exec
│  • isolated environment
│  • timeout + retry
└──────────────┬──────────┘
               │ raw output
               ▼
┌─────────────────────────┐
│ Output Verifier         │
│  • schema validation
│  • semantic consistency
│  • anomaly detection
└──────────────┬──────────┘
               │ verified output
               ▼
┌─────────────────────────┐
│ Orchestrator            │
│  • multi–tool sequencing
│  • recovery logic
│  • evidence synthesis
└──────────────┬──────────┘
               │ final structured result
               ▼
   Returned to LLM / Upstream System
```

---

##  Included Tools (Example)

These tools were used in the security-triage instantiation but easily swappable:

### **1. CVE Metadata Retrieval Tool**

Pulls structured metadata from NVD or internal databases.

### **2. Semantic Similarity Search**

Uses FAISS + sentence embeddings to retrieve relevant past incidents.

### **3. Remediation Lookup Tool**

Returns recommended mitigations based on device type, severity, and known fixes.

Each tool runs with a dedicated capability file (allowed HTTP endpoints, allowed fields, execution limits, etc.).

---

## Safety Guarantees

The pipeline enforces safety across multiple dimensions:

### **Structural Safety**

* No malformed inputs reach the tool
* No malformed outputs reach the model

### **Operational Safety**

* Every tool execution is isolated
* Automatic mitigation on unexpected behaviour

### **Semantic Safety**

* Cross-tool contradictions flagged
* Retrieval drift detection
* Confidence scoring

### **Auditability**

* Complete trace of every run
* Structured logs for compliance / debugging
* Supports reproducible ML behaviour

---

## 🏁 Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Define your tool schemas

`schemas/metadata.py`:

```python
class CVEQuery(BaseModel):
    cve_id: str
    product: str
    component: Optional[str]
```

### 3. Register tools

`tools/registry.py`:

```python
registry.register("cve_lookup", CveLookupTool(), CveQuery)
registry.register("faiss_search", SimilaritySearchTool(), SearchQuery)
```

### 4. Run the orchestrator

```python
from pipeline import run_pipeline

result = run_pipeline({"cve_id": "CVE-2023-1234", "product": "Linux Kernel"})
print(result)
```

---

## 📈 Logging & Metrics

Logged automatically:

* schema violations
* tool failure modes
* retrieval drift scores
* retry counts
* input/output entropy
* latency per step

Can be shipped to **ELK, Datadog, Prometheus** or simple JSONL.

---

## Testing

Includes:

✔ Unit tests for each schema
✔ Fuzzing tests for malformed inputs
✔ Tool-isolation tests
✔ Integration tests simulating multi-tool chains

Run:

```bash
pytest -q
```



## 🛠️ Extending the Pipeline

Implementing a new tool requires:

1. A Pydantic schema for its input
2. A Pydantic schema for its output
3. A sandboxed callable
4. A capability manifest
5. Adding it to the registry

This ensures all new tools inherit the same safety guarantees.



## 📚 Roadmap

* 🔄 Add automatic self-healing for schema mismatch
* 🪪 Add per-tool risk scoring
* 🧩 Integration with OpenAI/Anthropic new tool interfaces
* 🛡 LLM-side red-teaming dataset generation


## 👥 Authors

Originally prototyped by Ramswarup Arunkumar in collaboration with Toshiba Research Europe and now generalised for broader use in AI safety and agentic workflows.

