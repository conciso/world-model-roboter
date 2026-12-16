```bash
uv sync
source .venv/bin/activate
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
uv run world_model.py
uv run world_model.py --animate
uv run world_model.py --no-show
```

```bash
uv run start_roboterarm.py
uv run start_roboterarm.py --no-show
uv run python -m roboterarm
```
