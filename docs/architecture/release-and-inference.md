# Release and inference

[Architecture guide](README.md) · [Lifecycle details](../model-lifecycle.md)

A manifest can describe a coherent bundle without granting permission to serve it. The following checks describe the Flask path, including where execution must stop.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
    rankSpacing: 32
    padding: 9
---
flowchart TB
    subgraph local["Experimental candidate"]
        pair["model.pkl and<br/>vectorizer.pkl"]
        report["evaluation.json"]
        manifest["manifest.json"]
        pair --> manifest
        report --> manifest
    end
    subgraph authority["External release trust"]
        trusted["Trusted digest"]
        approved["Approval digest"]
    end
    subgraph serving["Flask startup"]
        inspect{"Intact and trusted?"}
        permit{"Approval matches?"}
        status["Approved metadata"]
        snapshot{"Versions, resources<br/>and bytes valid?"}
        load["Deserialize verified pair"]
        fitted{"Fitted pair compatible?"}
        reject["Not ready · HTTP 503"]
        inspect -->|Yes| permit
        permit -->|Yes| status --> snapshot
        snapshot -->|Yes| load --> fitted
        inspect -->|No| reject
        permit -->|No| reject
        snapshot -->|No| reject
        fitted -->|No| reject
    end
    manifest --> inspect
    trusted --> inspect
    approved --> permit
    fitted -->|Yes| active["Ready for POST /predict"]
    active --> infer["text-v2 and fitted TF-IDF"]
    infer --> response["Class and probabilities"]
    classDef guard fill:#fff3cd,stroke:#96640d,color:#472d00
    classDef healthy fill:#dcfce7,stroke:#18804a,color:#103922
    classDef blocked fill:#fee2e2,stroke:#b33939,color:#601818
    class permit,trusted,approved guard
    class active,response healthy
    class reject blocked
```

*Approval authorizes the manifest. Only the successful object checks make the worker ready. A deserialization error also leaves the worker inactive.*

The [bundle verifier](../../model_contract.py) can reject mismatched supplied digests before it reads the files. A missing approval leaves otherwise valid metadata at candidate status. The [serving layer](../../flask_app/serving.py) refuses that status before loading either pickle. A self-derived `release_id` never replaces an externally authenticated digest.

The [API](../../flask_app/app.py) validates the request first. An inactive worker returns HTTP 503 for a valid review and continues to answer liveness probes.
