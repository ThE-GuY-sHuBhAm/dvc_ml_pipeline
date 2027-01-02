# System architecture

[Architecture guide](README.md) · [Next · Training](training.md)

The dataset, a release decision and a CI result have different owners. Only the first two supply inputs to the model lifecycle. CI runs in a separate workspace.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
    rankSpacing: 32
    padding: 9
---
flowchart TB
    subgraph experiment["Local training"]
        pointer["DVC pointer<br/>and local CSV"] --> split["Grouped outer split"]
        split --> prep["text-v2 normalization"]
        prep --> fit["Grouped CV and final fit"]
        fit --> evals["Holdout evaluation"]
        evals --> pack["Experimental bundle"]
    end
    subgraph authority["Release trust"]
        pin["Trusted digest"]
        approval["Approval digest"]
    end
    subgraph runtime["Docker runtime"]
        gate{"Flask startup checks"}
        gate -->|Reject| stop["Readiness 503"]
        gate -->|Accept| active["Verified model pair"]
        http["Waitress + Flask"] --> text["text-v2"]
        text --> predict["Transform and predict"]
        active --> predict
    end
    subgraph ci["Verification only"]
        checks["GitHub Actions"] --> build["Synthetic tests<br/>and image build"]
        build --> probes["Health and<br/>refusal checks"]
    end
    pack -->|Read-only| gate
    pin --> gate
    approval --> gate
    prep -.->|Shared| text
    classDef trustNode fill:#fff3cd,stroke:#96640d,color:#472d00
    classDef healthy fill:#dcfce7,stroke:#18804a,color:#103922
    classDef blocked fill:#fee2e2,stroke:#b33939,color:#601818
    class gate,pin,approval trustNode
    class active,predict healthy
    class stop blocked
```

*The application checks the external decision at startup. CI exercises the same code with temporary fixtures. It has no path to deliver a release.*

- **Local pipeline.** [DVC](../../dvc.yaml) orchestrates five stages ending at candidate evidence. The [recorded experiment](../../run_effective_experiment.py) separately validates connected folds and creates the local four-file candidate.
- **Release boundary.** The deployment operator supplies a trusted digest and an independent approval for the exact same manifest. [Serving](../../flask_app/serving.py) enforces both.
- **Request path.** [Waitress](../../flask_app/wsgi.py) hosts [Flask](../../flask_app/app.py). With an inactive model, valid prediction requests fail before vectorization. A ready worker applies [the shared transform](../../review_text/adapters.py) and its fitted pair.
- **Verification.** [GitHub Actions](../../.github/workflows/ci.yaml) exercises the [packaged runtime](../../Dockerfile) using synthetic data. There is no promotion, publication or deployment edge.
