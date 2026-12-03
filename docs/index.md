# PathoAI Documentation

This directory holds reference material for contributors and operators working on PathoAI. For a short project summary, pipeline diagram, and local setup commands, start with [README.md](../README.md).

## Guides and references

| Document | Scope |
|---|---|
| [Quickstart Guide](quickstart.md) | Local, Docker, and Hugging Face Spaces setup, environment variables, and troubleshooting |
| [Architecture Overview](architecture.md) | Application layers, inference flow, model caching, and memory management |
| [Dependencies](dependencies.md) | Package inventory and version constraints from `requirements/` |
| [API Reference](api/README.md) | Package overview for `core/`, `ui/`, `utils/`, and `config/` |
| [Contributing Guidelines](contributing.md) | Branch workflow, code formatting, commit conventions, and issue reporting |
| [License](license.md) | AGPL-3.0 summary, citation entry, and research-only disclaimer |

## API module pages

Detailed module documentation currently exists for the `core/` subpackages:

- [Core Analysis API](api/core/analysis.md) (`ImageValidator`, `ImageProcessor`)
- [Core Inference API](api/core/inference.md) (`InferenceEngine`, classification, segmentation, Grad-CAM)
- [Core Memory API](api/core/memory.md) (`MemoryConfig`, `MemoryMonitor`, `SessionManager`, `GarbageCollectionManager`)

## Documentation layout

```text
docs/
├── index.md
├── quickstart.md
├── architecture.md
├── dependencies.md
├── contributing.md
├── license.md
└── api/
    ├── README.md
    └── core/
        ├── analysis.md
        ├── inference.md
        └── memory.md
```

## Source and training artifacts

- Application entrypoint: [`app.py`](../app.py)
- Central configuration: [`config/settings.py`](../config/settings.py)
- Environment template: [`.env.example`](../.env.example)
- Classification training notebook (LC25000, EfficientNetV2-S): [`notebook/LC25000_EfficientNetV2_S_3_class.ipynb`](../notebook/LC25000_EfficientNetV2_S_3_class.ipynb)
- Segmentation training notebook (MoNuSeg, CIA-Net): [`notebook/MoNuSeg_CIA_NET.ipynb`](../notebook/MoNuSeg_CIA_NET.ipynb)
- Full license text: [`LICENSE`](../LICENSE)

## Support

- Repository: [GitHub](https://github.com/Woffluon/PathoAI)
- Bug reports and feature requests: [GitHub Issues](https://github.com/Woffluon/PathoAI/issues)
